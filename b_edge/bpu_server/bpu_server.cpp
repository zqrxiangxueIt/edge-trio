// bpu_server -- one body-keypoint model, one BPU core, one request at a time
// (design.md 4.2).  Plain libdnn C API, no OpenCV, no ROS environment.
//
// Commands, one per line on stdin; every answer is one JSON line:
//   LOAD <model path> <core 0|1> [<box output index> <kps output index>]
//       -> {"ok":true,"core":0,"outputs":[...],"input":{...}}
//          On failure: message on stderr, exit code 1.
//   INFO
//       -> {"ok":true,"core":0,"outputs":[...],"input":{...}}   (same as LOAD)
//   INFER <w> <h> <stride> <bytes> [raw]     followed by <bytes> of NV12:
//       one block, Y plane (h rows) then UV plane (h/2 rows), each row
//       <stride> bytes.
//       -> {"ms":..,"prep_ms":..,"decode_ms":..,"read_ms":..,"since_cmd_ms":..,
//           "boxes":[[l,t,r,b,score],..],"kps":[[[x,y,score],.. 19],..]}
//          ms: hbDNNInfer..hbDNNReleaseTask; read_ms: the NV12 payload arriving;
//          since_cmd_ms: everything from the command line to this reply
//          Coordinates are pixels on the model input image.  With "raw":
//          {"ms":..,"bytes":[..]} followed by the raw output tensors, each
//          compacted to its valid shape (self-test and x3_probe only).
//   QUIT
//       -> no reply; exit code 0.
//   anything else -> {"error":"..."}; the server keeps serving.
// EOF on stdin -> exit 0.
//
// Keeping the stream aligned: after a well-formed INFER line the server always
// consumes exactly <bytes> bytes of stdin before it answers, whatever happens
// (bad geometry, no model, allocation failure): the payload is dropped and the
// error replied, so the NV12 is never parsed as the next command.  A malformed
// INFER line (no usable byte count) or an oversized one cannot be skipped that
// way: the server answers the error and exits with code 1, and the supervisor
// relaunches it (design.md 4.3).
//
// The BPU core is a per-call parameter in the vendor stack, not a property of
// the model handle, so it is fixed here at LOAD and put into every
// hbDNNInferCtrlParam.  An inference rejected with HB_DNN_INVALID_ARGUMENT is
// reported, never retried with default parameters (the vendor node does, and
// silently loses the core binding: dnn_node_impl.cpp:383-396).
//
// The box and keypoint decode is a port of the vendor's parser
// (dnn_node/src/output_parser/detection/fasterrcnn_output_parser.cpp,
// hobot_dnn tros_2.5.4), done in-process so the 1.9 MB of int32 heatmaps never
// cross the pipe.  Raw mode exists so the same tensors can be decoded again in
// Python for the "解码自洽" check (design.md 4.7).
//
// Call sequence follows the vendor's easy_dnn for X3 (dnn_node/src/libdnn/):
// hbDNNInitializeFromFiles -> hbDNNGetModelNameList -> hbDNNGetModelHandle;
// input as NV12_SEPARATE in user memory (Y and UV planes, same stride,
// hbSysAllocCachedMem + hbSysFlushMem CLEAN); outputs allocated once by the
// user and reused; hbDNNInfer -> hbDNNWaitTaskDone -> hbDNNReleaseTask with a
// new task for every call.
//
// Build: b_edge/bpu_server/build.sh

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <string>
#include <vector>

#include <sys/prctl.h>
#include <unistd.h>

#include "dnn/hb_dnn.h"
#include "dnn/hb_dnn_ext.h"
#include "dnn/hb_dnn_status.h"

namespace {

constexpr int kProtoFd = 3;        // protocol channel; fd 1 becomes a copy of stderr
constexpr size_t kMaxLine = 256;
constexpr int kInferTimeoutMs = 2000;

// Vendor parser parameters (fasterrcnn_output_parser.h).
constexpr int kKpsPoints = 19;
constexpr float kKpsPosDistance = 0.1f;
constexpr float kKpsAnchorParam = -0.46875f;
constexpr int kKpsFeatW = 16;
constexpr int kKpsFeatH = 16;
// The source adds 0.46875 + kps_anchor_param_, which is 0 with the default.
constexpr float kAnchorTerm = 0.46875f + kKpsAnchorParam;

double NowMs() {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

void Log(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
void Log(const char *fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  std::fprintf(stderr, "bpu_server: ");
  std::vfprintf(stderr, fmt, ap);
  std::fputc('\n', stderr);
  va_end(ap);
}

const char *TypeName(int32_t t) {
  switch (t) {
    case HB_DNN_IMG_TYPE_NV12: return "nv12";
    case HB_DNN_IMG_TYPE_NV12_SEPARATE: return "nv12_separate";
    case HB_DNN_TENSOR_TYPE_S4: return "int4";
    case HB_DNN_TENSOR_TYPE_U4: return "uint4";
    case HB_DNN_TENSOR_TYPE_S8: return "int8";
    case HB_DNN_TENSOR_TYPE_U8: return "uint8";
    case HB_DNN_TENSOR_TYPE_F16: return "float16";
    case HB_DNN_TENSOR_TYPE_S16: return "int16";
    case HB_DNN_TENSOR_TYPE_U16: return "uint16";
    case HB_DNN_TENSOR_TYPE_F32: return "float32";
    case HB_DNN_TENSOR_TYPE_S32: return "int32";
    case HB_DNN_TENSOR_TYPE_U32: return "uint32";
    case HB_DNN_TENSOR_TYPE_F64: return "float64";
    case HB_DNN_TENSOR_TYPE_S64: return "int64";
    case HB_DNN_TENSOR_TYPE_U64: return "uint64";
    default: return "unknown";
  }
}

int ElemSize(int32_t t) {
  switch (t) {
    case HB_DNN_TENSOR_TYPE_S8:
    case HB_DNN_TENSOR_TYPE_U8: return 1;
    case HB_DNN_TENSOR_TYPE_F16:
    case HB_DNN_TENSOR_TYPE_S16:
    case HB_DNN_TENSOR_TYPE_U16: return 2;
    case HB_DNN_TENSOR_TYPE_F32:
    case HB_DNN_TENSOR_TYPE_S32:
    case HB_DNN_TENSOR_TYPE_U32: return 4;
    case HB_DNN_TENSOR_TYPE_F64:
    case HB_DNN_TENSOR_TYPE_S64:
    case HB_DNN_TENSOR_TYPE_U64: return 8;
    default: return 0;
  }
}

// Bytes to allocate for an output: the vendor's AllocateTensor uses element
// size x aligned dims; alignedByteSize can be a little larger, so take the
// maximum and round up to a page.
size_t AllocBytes(const hbDNNTensorProperties &p) {
  int64_t n = ElemSize(p.tensorType);
  for (int i = 0; i < p.alignedShape.numDimensions; ++i) {
    n *= p.alignedShape.dimensionSize[i];
  }
  size_t size = static_cast<size_t>(n);
  if (p.alignedByteSize > 0) {
    size = std::max(size, static_cast<size_t>(p.alignedByteSize));
  }
  return (size + 4095) & ~static_cast<size_t>(4095);
}

size_t ValidBytes(const hbDNNTensorProperties &p) {
  int64_t n = ElemSize(p.tensorType);
  for (int i = 0; i < p.validShape.numDimensions; ++i) {
    n *= p.validShape.dimensionSize[i];
  }
  return static_cast<size_t>(n);
}

// Copy the valid (unpadded) elements out of an aligned tensor.  The last
// dimension must be contiguous, which the stride array says it is here.
size_t CopyValid(const hbDNNTensorProperties &p, const uint8_t *src, uint8_t *dst) {
  const int nd = p.validShape.numDimensions;
  if (nd <= 0) return 0;
  const int elem = p.stride[nd - 1];
  int idx[HB_DNN_TENSOR_MAX_DIMENSIONS] = {0};
  size_t written = 0;
  const size_t run = static_cast<size_t>(p.validShape.dimensionSize[nd - 1]) * elem;
  for (;;) {
    size_t off = 0;
    for (int d = 0; d < nd - 1; ++d) off += static_cast<size_t>(idx[d]) * p.stride[d];
    std::memcpy(dst + written, src + off, run);
    written += run;
    int d = nd - 2;
    for (; d >= 0; --d) {
      if (++idx[d] < p.validShape.dimensionSize[d]) break;
      idx[d] = 0;
    }
    if (d < 0) break;
  }
  return written;
}

void Append(const char *fmt, std::string &out, ...) __attribute__((format(printf, 1, 3)));
void Append(const char *fmt, std::string &out, ...) {
  char buf[128];
  va_list ap;
  va_start(ap, out);
  int n = std::vsnprintf(buf, sizeof(buf), fmt, ap);
  va_end(ap);
  if (n > 0) out.append(buf, static_cast<size_t>(n));
}

void AppendShape(const hbDNNTensorShape &s, std::string &out) {
  out.push_back('[');
  for (int i = 0; i < s.numDimensions; ++i) {
    if (i) out.push_back(',');
    Append("%d", out, s.dimensionSize[i]);
  }
  out.push_back(']');
}

std::string TensorInfoJson(const hbDNNTensorProperties &p, const char *name, int32_t *out_bytes) {
  std::string s = "{";
  Append("\"name\":\"%s\",\"dtype\":\"%s\",\"shape\":", s, name ? name : "", TypeName(p.tensorType));
  AppendShape(p.validShape, s);
  s += ",\"aligned_shape\":";
  AppendShape(p.alignedShape, s);
  s += ",\"stride\":[";
  for (int i = 0; i < p.validShape.numDimensions; ++i) {
    if (i) s.push_back(',');
    Append("%d", s, p.stride[i]);
  }
  s += "],\"quanti_type\":";
  s += (p.quantiType == SHIFT) ? "\"shift\"" : (p.quantiType == SCALE) ? "\"scale\"" : "\"none\"";
  s += ",\"scale\":[";
  for (int i = 0; i < p.scale.scaleLen; ++i) {
    if (i) s.push_back(',');
    Append("%.9g", s, p.scale.scaleData[i]);
  }
  s += "],\"shift\":[";
  for (int i = 0; i < p.shift.shiftLen; ++i) {
    if (i) s.push_back(',');
    Append("%d", s, p.shift.shiftData[i]);
  }
  s += "],\"bytes\":";
  const size_t vb = ValidBytes(p);
  Append("%zu", s, vb);
  if (out_bytes) *out_bytes = static_cast<int32_t>(vb);
  s.push_back('}');
  return s;
}

// ---------------------------------------------------------------------------
// pipe I/O

bool ReadExact(int fd, void *buf, size_t n) {
  auto *p = static_cast<uint8_t *>(buf);
  while (n > 0) {
    ssize_t r = read(fd, p, n);
    if (r < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (r == 0) return false;
    p += r;
    n -= static_cast<size_t>(r);
  }
  return true;
}

// Read and drop n bytes.  False when fd closes early.
bool Drain(int fd, size_t n) {
  static uint8_t sink[1 << 16];
  while (n > 0) {
    ssize_t r = read(fd, sink, std::min(n, sizeof(sink)));
    if (r < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (r == 0) return false;
    n -= static_cast<size_t>(r);
  }
  return true;
}

enum class LineResult { kLine, kEof, kTooLong };

// One line without the newline.  kEof when nothing was read; kTooLong when the
// line exceeded kMaxLine (the rest of it is drained so that a following
// command can still be read).
LineResult ReadLine(int fd, std::string &line) {
  line.clear();
  char c;
  while (true) {
    ssize_t r = read(fd, &c, 1);
    if (r < 0) {
      if (errno == EINTR) continue;
      return LineResult::kEof;
    }
    if (r == 0) return line.empty() ? LineResult::kEof : LineResult::kLine;
    if (c == '\n') return LineResult::kLine;
    if (c != '\r') line.push_back(c);
    if (line.size() > kMaxLine) {
      while (read(fd, &c, 1) == 1 && c != '\n') {
      }
      return LineResult::kTooLong;
    }
  }
}

bool WriteAll(int fd, const void *buf, size_t n) {
  const auto *p = static_cast<const uint8_t *>(buf);
  while (n > 0) {
    ssize_t r = write(fd, p, n);
    if (r < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    p += r;
    n -= static_cast<size_t>(r);
  }
  return true;
}

bool Reply(const std::string &json) {
  std::string s = json;
  s.push_back('\n');
  return WriteAll(kProtoFd, s.data(), s.size());
}

bool ReplyError(const std::string &what) {
  std::string s = "{\"error\":\"";
  for (char c : what) {
    if (c == '"' || c == '\\') s.push_back('\\');
    if (static_cast<unsigned char>(c) >= 0x20) s.push_back(c);
  }
  s += "\"}";
  return Reply(s);
}

// ---------------------------------------------------------------------------
// the model

struct Box {
  float l, t, r, b, score;
  int cls;
};
struct Point {
  float x, y, score;
};

class Model {
 public:
  ~Model() { Unload(); }

  bool loaded() const { return handle_ != nullptr; }
  int core() const { return core_; }

  bool Load(const char *path, int core, int box_idx, int kps_idx, std::string &err);
  void Unload();
  std::string InfoJson() const;

  // Consumes <stride * (h + h/2)> bytes of NV12 from fd -- into the two input
  // planes when they are ready (the block is laid out exactly like the
  // planes), discarded otherwise -- then runs the model and decodes.  Fills
  // boxes/kps or (raw mode) raw_out.  Returns 0 with err set after any failure
  // once the payload is consumed (the stream stays aligned); -1 when fd
  // closed early, in which case nothing more can be read.
  int Infer(int fd, int w, int h, int stride, bool raw, double &read_ms, double &ms, double &prep_ms,
            double &decode_ms, std::vector<Box> &boxes, std::vector<std::vector<Point>> &kps,
            std::vector<std::vector<uint8_t>> &raw_out, std::string &err);

 private:
  bool PrepareInput(int w, int h, int stride, std::string &err);
  bool Run(double &ms, double &prep_ms, std::string &err);
  bool Decode(std::vector<Box> &boxes, std::vector<std::vector<Point>> &kps,
              std::string &err) const;

  hbPackedDNNHandle_t packed_ = nullptr;
  hbDNNHandle_t handle_ = nullptr;
  int core_ = 0;
  int box_idx_ = 1;
  int kps_idx_ = 2;
  std::vector<hbDNNTensor> outputs_;
  std::vector<hbSysMem> out_mem_;
  hbDNNTensor input_{};
  hbSysMem y_{}, uv_{};
  int in_w_ = 0, in_h_ = 0, in_stride_ = 0;
};

void Model::Unload() {
  for (auto &m : out_mem_) {
    if (m.virAddr) hbSysFreeMem(&m);
  }
  out_mem_.clear();
  outputs_.clear();
  if (y_.virAddr) hbSysFreeMem(&y_);
  if (uv_.virAddr) hbSysFreeMem(&uv_);
  std::memset(&y_, 0, sizeof(y_));
  std::memset(&uv_, 0, sizeof(uv_));
  in_w_ = in_h_ = in_stride_ = 0;
  handle_ = nullptr;
  if (packed_) {
    hbDNNRelease(packed_);
    packed_ = nullptr;
  }
}

bool Model::Load(const char *path, int core, int box_idx, int kps_idx, std::string &err) {
  Unload();
  if (core != 0 && core != 1) {
    err = "core must be 0 or 1";
    return false;
  }
  const char *files[] = {path};
  int32_t ret = hbDNNInitializeFromFiles(&packed_, files, 1);
  if (ret != 0) {
    err = "hbDNNInitializeFromFiles(" + std::string(path) + ") failed: " + std::to_string(ret);
    return false;
  }
  const char **names = nullptr;
  int32_t name_count = 0;
  ret = hbDNNGetModelNameList(&names, &name_count, packed_);
  if (ret != 0 || name_count < 1) {
    err = "hbDNNGetModelNameList failed: " + std::to_string(ret);
    return false;
  }
  if (name_count > 1) Log("%d models in the file, using the first: %s", name_count, names[0]);
  ret = hbDNNGetModelHandle(&handle_, packed_, names[0]);
  if (ret != 0) {
    err = "hbDNNGetModelHandle failed: " + std::to_string(ret);
    return false;
  }
  core_ = core;
  box_idx_ = box_idx;
  kps_idx_ = kps_idx;

  int32_t in_count = 0, out_count = 0;
  hbDNNGetInputCount(&in_count, handle_);
  hbDNNGetOutputCount(&out_count, handle_);
  if (in_count != 1 || out_count < 1) {
    err = "expected 1 input, got " + std::to_string(in_count);
    return false;
  }
  std::memset(&input_, 0, sizeof(input_));
  ret = hbDNNGetInputTensorProperties(&input_.properties, handle_, 0);
  if (ret != 0) {
    err = "hbDNNGetInputTensorProperties failed: " + std::to_string(ret);
    return false;
  }
  if (input_.properties.tensorType == HB_DNN_IMG_TYPE_NV12) {
    input_.properties.tensorType = HB_DNN_IMG_TYPE_NV12_SEPARATE;
  }
  if (input_.properties.tensorType != HB_DNN_IMG_TYPE_NV12_SEPARATE ||
      input_.properties.tensorLayout != HB_DNN_LAYOUT_NCHW) {
    err = "model input is not an NCHW NV12 image";
    return false;
  }
  if (box_idx_ < 0 || box_idx_ >= out_count || kps_idx_ < 0 || kps_idx_ >= out_count) {
    err = "output index out of range: box " + std::to_string(box_idx_) + ", kps " +
          std::to_string(kps_idx_) + ", outputs " + std::to_string(out_count);
    return false;
  }
  outputs_.resize(out_count);
  out_mem_.resize(out_count);
  for (int i = 0; i < out_count; ++i) {
    std::memset(&outputs_[i], 0, sizeof(hbDNNTensor));
    std::memset(&out_mem_[i], 0, sizeof(hbSysMem));
    ret = hbDNNGetOutputTensorProperties(&outputs_[i].properties, handle_, i);
    if (ret != 0) {
      err = "hbDNNGetOutputTensorProperties failed: " + std::to_string(ret);
      return false;
    }
    const size_t bytes = AllocBytes(outputs_[i].properties);
    if (bytes == 0) {
      err = "unsupported output tensor type " + std::string(TypeName(outputs_[i].properties.tensorType));
      return false;
    }
    ret = hbSysAllocCachedMem(&out_mem_[i], static_cast<uint32_t>(bytes));
    if (ret != 0) {
      err = "hbSysAllocCachedMem(output " + std::to_string(i) + ", " + std::to_string(bytes) +
            " bytes) failed: " + std::to_string(ret);
      return false;
    }
    outputs_[i].sysMem[0] = out_mem_[i];
  }
  // Sanity checks on the two outputs the decoder reads.
  const auto &bp = outputs_[box_idx_].properties;
  const auto &kp = outputs_[kps_idx_].properties;
  const bool box_ok = bp.tensorType == HB_DNN_TENSOR_TYPE_F32 && bp.validShape.numDimensions == 4 &&
                      bp.validShape.dimensionSize[3] == 6;
  const bool kps_ok = kp.tensorType == HB_DNN_TENSOR_TYPE_S32 && kp.validShape.numDimensions == 4 &&
                      kp.validShape.dimensionSize[1] == kKpsFeatH &&
                      kp.validShape.dimensionSize[2] == kKpsFeatW &&
                      kp.validShape.dimensionSize[3] == 3 * kKpsPoints &&
                      kp.shift.shiftLen == 3 * kKpsPoints;
  if (!box_ok) {
    err = "output " + std::to_string(box_idx_) + " is not a float32 [1,1,N,6] box tensor";
    return false;
  }
  if (!kps_ok) {
    err = "output " + std::to_string(kps_idx_) + " is not an int32 [30,16,16,57] keypoint tensor";
    return false;
  }
  return true;
}

std::string Model::InfoJson() const {
  std::string s = "{\"ok\":true,\"core\":";
  Append("%d", s, core_);
  s += ",\"box_output\":";
  Append("%d", s, box_idx_);
  s += ",\"kps_output\":";
  Append("%d", s, kps_idx_);
  s += ",\"outputs\":[";
  for (size_t i = 0; i < outputs_.size(); ++i) {
    if (i) s.push_back(',');
    const char *name = nullptr;
    hbDNNGetOutputName(&name, handle_, static_cast<int32_t>(i));
    s += TensorInfoJson(outputs_[i].properties, name, nullptr);
  }
  s += "],\"input\":";
  const char *name = nullptr;
  hbDNNGetInputName(&name, handle_, 0);
  s += TensorInfoJson(input_.properties, name, nullptr);
  s.push_back('}');
  return s;
}

bool Model::PrepareInput(int w, int h, int stride, std::string &err) {
  if (w <= 0 || h <= 0 || (w % 2) || (h % 2) || stride < w || (stride % 16)) {
    err = "bad geometry: need even w, h; stride >= w and a multiple of 16";
    return false;
  }
  if (w != in_w_ || h != in_h_ || stride != in_stride_) {
    // Same edits as easy_dnn's CropProcessor: NCHW, h at index 2, w at index 3.
    const int32_t model_h = input_.properties.validShape.dimensionSize[2];
    const int32_t model_w = input_.properties.validShape.dimensionSize[3];
    const int32_t aligned_h = input_.properties.alignedShape.dimensionSize[2];
    const int32_t aligned_w = input_.properties.alignedShape.dimensionSize[3];
    if (w > model_w || h > model_h || stride > aligned_w || h > aligned_h) {
      err = "geometry exceeds the model input";
      return false;
    }
    if (y_.virAddr) hbSysFreeMem(&y_);
    if (uv_.virAddr) hbSysFreeMem(&uv_);
    std::memset(&y_, 0, sizeof(y_));
    std::memset(&uv_, 0, sizeof(uv_));
    int32_t ret = hbSysAllocCachedMem(&y_, static_cast<uint32_t>(h) * stride);
    if (ret == 0) ret = hbSysAllocCachedMem(&uv_, static_cast<uint32_t>(h / 2) * stride);
    if (ret != 0) {
      err = "hbSysAllocCachedMem(input) failed: " + std::to_string(ret);
      return false;
    }
    in_w_ = w;
    in_h_ = h;
    in_stride_ = stride;
    input_.properties.validShape.dimensionSize[0] = 1;
    input_.properties.alignedShape.dimensionSize[0] = 1;
    input_.properties.validShape.dimensionSize[2] = h;
    input_.properties.validShape.dimensionSize[3] = w;
    input_.properties.alignedShape.dimensionSize[2] = h;
    input_.properties.alignedShape.dimensionSize[3] = stride;
    input_.sysMem[0] = y_;
    input_.sysMem[1] = uv_;
  }
  return true;
}

bool Model::Run(double &ms, double &prep_ms, std::string &err) {
  const double p0 = NowMs();
  if (hbSysFlushMem(&y_, HB_SYS_MEM_CACHE_CLEAN) != 0 || hbSysFlushMem(&uv_, HB_SYS_MEM_CACHE_CLEAN) != 0) {
    err = "hbSysFlushMem(input) failed";
    return false;
  }
  prep_ms = NowMs() - p0;

  hbDNNInferCtrlParam ctrl;
  HB_DNN_INITIALIZE_INFER_CTRL_PARAM(&ctrl);
  ctrl.bpuCoreId = (core_ == 0) ? HB_BPU_CORE_0 : HB_BPU_CORE_1;
  hbDNNTaskHandle_t task = nullptr;
  hbDNNTensor *out_ptr = outputs_.data();
  const double t0 = NowMs();
  int32_t ret = hbDNNInfer(&task, &out_ptr, &input_, handle_, &ctrl);
  if (ret != 0) {
    // Not retried with default parameters: that would drop the core binding.
    err = "hbDNNInfer(core " + std::to_string(core_) + ") failed: " + std::to_string(ret) +
          (ret == HB_DNN_INVALID_ARGUMENT ? " (HB_DNN_INVALID_ARGUMENT)" : "");
    return false;
  }
  ret = hbDNNWaitTaskDone(task, kInferTimeoutMs);
  const int32_t rel = hbDNNReleaseTask(task);
  ms = NowMs() - t0;
  if (ret != 0) {
    err = "hbDNNWaitTaskDone failed: " + std::to_string(ret) +
          (ret == HB_DNN_TIMEOUT ? " (timeout)" : "");
    return false;
  }
  if (rel != 0) {
    err = "hbDNNReleaseTask failed: " + std::to_string(rel);
    return false;
  }
  for (auto &o : outputs_) {
    if (hbSysFlushMem(&o.sysMem[0], HB_SYS_MEM_CACHE_INVALIDATE) != 0) {
      err = "hbSysFlushMem(output, invalidate) failed";
      return false;
    }
  }
  return true;
}

bool Model::Decode(std::vector<Box> &boxes, std::vector<std::vector<Point>> &kps,
                   std::string &err) const {
  // ---- boxes: the float branch of ParseTensorRect -------------------------
  // 24-byte header whose first float is the byte size of the records that
  // follow; each record is {left, top, right, bottom, score, class}.
  const auto &bp = outputs_[box_idx_].properties;
  const auto *base = static_cast<const uint8_t *>(outputs_[box_idx_].sysMem[0].virAddr);
  float byte_size = 0.0f;
  std::memcpy(&byte_size, base, sizeof(float));
  const int slots = bp.validShape.dimensionSize[2] * bp.validShape.dimensionSize[3] / 6;
  const int n = static_cast<int>(byte_size / 24.0f);
  const auto &kp = outputs_[kps_idx_].properties;
  const int max_boxes = kp.validShape.dimensionSize[0];
  if (!(byte_size >= 0.0f) || n + 1 > slots || n > max_boxes) {
    err = "corrupt box header: byte size " + std::to_string(byte_size) + ", " + std::to_string(n) +
          " boxes";
    return false;
  }
  const float *rec = reinterpret_cast<const float *>(base + 24);
  boxes.clear();
  for (int i = 0; i < n; ++i) {
    Box bx{};
    bx.l = rec[i * 6];
    bx.t = rec[i * 6 + 1];
    bx.r = rec[i * 6 + 2];
    bx.b = rec[i * 6 + 3];
    bx.score = rec[i * 6 + 4];
    bx.cls = static_cast<int>(rec[i * 6 + 5]);
    boxes.push_back(bx);
  }

  // ---- keypoints: ParseTensorKps --------------------------------------------
  // Indexed with the aligned dims, as the vendor does (channel padding of 64).
  const int feature_size = kp.alignedShape.dimensionSize[1] * kp.alignedShape.dimensionSize[2] *
                           kp.alignedShape.dimensionSize[3];
  const int h_stride = kp.alignedShape.dimensionSize[2] * kp.alignedShape.dimensionSize[3];
  const int w_stride = kp.alignedShape.dimensionSize[3];
  const auto *feat = static_cast<const int32_t *>(outputs_[kps_idx_].sysMem[0].virAddr);
  const uint8_t *shift = kp.shift.shiftData;
  const float pos_distance = kKpsPosDistance * kKpsFeatW;

  kps.clear();
  kps.reserve(boxes.size());
  for (size_t box_id = 0; box_id < boxes.size(); ++box_id) {
    const float x1 = boxes[box_id].l, y1 = boxes[box_id].t;
    const float w = boxes[box_id].r - x1 + 1.0f;
    const float h = boxes[box_id].b - y1 + 1.0f;
    const float scale_x = kKpsFeatW / w;
    const float scale_y = kKpsFeatH / h;
    const int32_t *begin = feat + static_cast<size_t>(feature_size) * box_id;
    std::vector<Point> skeleton(kKpsPoints);
    for (int k = 0; k < kKpsPoints; ++k) {
      int max_w = 0, max_h = 0;
      int32_t best = begin[k];
      for (int hh = 0; hh < kKpsFeatH; ++hh) {
        const int32_t *row = begin + hh * h_stride;
        for (int ww = 0; ww < kKpsFeatW; ++ww) {
          const int32_t v = row[ww * w_stride + k];
          if (v > best) {
            best = v;
            max_w = ww;
            max_h = hh;
          }
        }
      }
      const float max_score = static_cast<float>(best) / static_cast<float>(1 << shift[k]);
      const int32_t *p = begin + max_h * h_stride + max_w * w_stride;
      const float fp_delta_x =
          static_cast<float>(p[2 * k + kKpsPoints]) / static_cast<float>(1 << shift[2 * k + kKpsPoints]) *
          pos_distance;
      const float fp_delta_y = static_cast<float>(p[2 * k + kKpsPoints + 1]) /
                               static_cast<float>(1 << shift[2 * k + kKpsPoints + 1]) * pos_distance;
      Point pt{};
      pt.x = (max_w + fp_delta_x + kAnchorTerm) / scale_x + x1;
      pt.y = (max_h + fp_delta_y + kAnchorTerm) / scale_y + y1;
      pt.score = 1.0f / (1.0f + std::exp(-max_score));
      skeleton[k] = pt;
    }
    kps.push_back(std::move(skeleton));
  }
  return true;
}

int Model::Infer(int fd, int w, int h, int stride, bool raw, double &read_ms, double &ms,
                 double &prep_ms, double &decode_ms, std::vector<Box> &boxes,
                 std::vector<std::vector<Point>> &kps, std::vector<std::vector<uint8_t>> &raw_out,
                 std::string &err) {
  const size_t y_bytes = static_cast<size_t>(h) * stride;
  const bool input_ok = PrepareInput(w, h, stride, err);
  const double r0 = NowMs();
  const bool got_all =
      input_ok ? ReadExact(fd, y_.virAddr, y_bytes) && ReadExact(fd, uv_.virAddr, y_bytes / 2)
               : Drain(fd, y_bytes + y_bytes / 2);
  if (!got_all) {
    Log("stdin closed in the middle of an INFER payload");
    return -1;
  }
  read_ms = NowMs() - r0;
  if (!input_ok) return 0;      // payload dropped, err says why; stream aligned
  if (!Run(ms, prep_ms, err)) return 0;
  const double d0 = NowMs();
  if (raw) {
    raw_out.resize(outputs_.size());
    for (size_t i = 0; i < outputs_.size(); ++i) {
      const auto &p = outputs_[i].properties;
      raw_out[i].resize(ValidBytes(p));
      const size_t got = CopyValid(p, static_cast<const uint8_t *>(outputs_[i].sysMem[0].virAddr),
                                   raw_out[i].data());
      if (got != raw_out[i].size()) {
        err = "output " + std::to_string(i) + ": copied " + std::to_string(got) + " bytes, expected " +
              std::to_string(raw_out[i].size());
        return 0;
      }
    }
  } else {
    if (!Decode(boxes, kps, err)) return 0;
  }
  decode_ms = NowMs() - d0;
  return 1;
}

// ---------------------------------------------------------------------------

std::vector<std::string> Split(const std::string &line) {
  std::vector<std::string> out;
  size_t i = 0;
  while (i < line.size()) {
    while (i < line.size() && line[i] == ' ') ++i;
    size_t j = i;
    while (j < line.size() && line[j] != ' ') ++j;
    if (j > i) out.push_back(line.substr(i, j - i));
    i = j;
  }
  return out;
}

bool ParseInt(const std::string &s, long &v) {
  if (s.empty()) return false;
  char *end = nullptr;
  v = std::strtol(s.c_str(), &end, 10);
  return end && *end == '\0';
}

// Returns 0 to keep serving, 1 to stop (exit 0), 2 to stop with exit code 1.
int HandleLine(const std::string &line, Model &model) {
  const std::vector<std::string> a = Split(line);
  if (a.empty()) return 0;
  std::string err;

  if (a[0] == "LOAD") {
    long core = 0, box_idx = 1, kps_idx = 2;
    if (a.size() < 3 || a.size() > 5 || !ParseInt(a[2], core)) {
      Log("LOAD: usage: LOAD <model path> <core 0|1> [<box output index> <kps output index>]");
      return 2;
    }
    if (a.size() == 5 && (!ParseInt(a[3], box_idx) || !ParseInt(a[4], kps_idx))) {
      Log("LOAD: bad output indices");
      return 2;
    }
    const double t0 = NowMs();
    if (!model.Load(a[1].c_str(), static_cast<int>(core), static_cast<int>(box_idx),
                    static_cast<int>(kps_idx), err)) {
      Log("LOAD %s failed: %s", a[1].c_str(), err.c_str());
      return 2;
    }
    Log("loaded %s on core %d in %.0f ms", a[1].c_str(), model.core(), NowMs() - t0);
    return Reply(model.InfoJson()) ? 0 : 1;
  }

  if (a[0] == "INFO") {
    if (!model.loaded()) return ReplyError("no model loaded") ? 0 : 1;
    return Reply(model.InfoJson()) ? 0 : 1;
  }

  if (a[0] == "INFER") {
    long w = 0, h = 0, stride = 0, bytes = 0;
    bool raw = false;
    if ((a.size() != 5 && a.size() != 6) || !ParseInt(a[1], w) || !ParseInt(a[2], h) ||
        !ParseInt(a[3], stride) || !ParseInt(a[4], bytes)) {
      // No usable byte count: a payload may follow and could not be skipped.
      ReplyError("usage: INFER <w> <h> <stride> <bytes> [raw]");
      Log("malformed INFER line; exiting so the stream cannot desynchronise");
      return 2;
    }
    if (a.size() == 6 && a[5] != "raw") {
      ReplyError("unknown INFER option: " + a[5]);
      Log("malformed INFER line; exiting so the stream cannot desynchronise");
      return 2;
    }
    raw = (a.size() == 6);
    if (bytes < 0 || bytes > 64 << 20) {
      ReplyError("INFER: payload too large");
      Log("cannot skip a %ld byte payload; exiting", bytes);
      return 2;
    }
    // From here on the payload size is known: consume it before saying anything,
    // so that the NV12 is never taken for the next command.
    const bool geometry_ok = w > 0 && h > 0 && (h % 2) == 0 && stride >= w && (stride % 16) == 0 &&
                             bytes == stride * (h + h / 2);
    if (!geometry_ok || !model.loaded()) {
      if (!Drain(0, static_cast<size_t>(bytes))) return 1;
      if (!geometry_ok) {
        Log("INFER rejected: bytes must equal stride * (h + h/2), h even, stride >= w, "
            "stride a multiple of 16");
        return ReplyError("INFER: bytes must equal stride * (h + h/2), h even, stride >= w, "
                          "stride a multiple of 16") ? 0 : 1;
      }
      return ReplyError("no model loaded") ? 0 : 1;
    }
    double read_ms = 0, ms = 0, prep_ms = 0, decode_ms = 0;
    std::vector<Box> boxes;
    std::vector<std::vector<Point>> kps;
    std::vector<std::vector<uint8_t>> raw_out;
    const double c0 = NowMs();      // the command line arrived
    const int rc = model.Infer(0, static_cast<int>(w), static_cast<int>(h), static_cast<int>(stride),
                               raw, read_ms, ms, prep_ms, decode_ms, boxes, kps, raw_out, err);
    if (rc < 0) return 1;      // stdin closed mid-payload
    if (rc == 0) {
      Log("INFER failed: %s", err.c_str());
      return ReplyError(err) ? 0 : 1;
    }
    std::string s = "{\"ms\":";
    Append("%.3f", s, ms);
    Append(",\"prep_ms\":%.3f,\"decode_ms\":%.3f,\"read_ms\":%.3f,\"since_cmd_ms\":%.3f", s,
           prep_ms, decode_ms, read_ms, NowMs() - c0);
    if (raw) {
      s += ",\"bytes\":[";
      for (size_t i = 0; i < raw_out.size(); ++i) {
        if (i) s.push_back(',');
        Append("%zu", s, raw_out[i].size());
      }
      s += "]}";
    } else {
      s += ",\"boxes\":[";
      for (size_t i = 0; i < boxes.size(); ++i) {
        if (i) s.push_back(',');
        Append("[%.2f,%.2f,%.2f,%.2f,%.4f]", s, boxes[i].l, boxes[i].t, boxes[i].r, boxes[i].b,
               boxes[i].score);
      }
      s += "],\"kps\":[";
      for (size_t i = 0; i < kps.size(); ++i) {
        if (i) s.push_back(',');
        s.push_back('[');
        for (size_t k = 0; k < kps[i].size(); ++k) {
          if (k) s.push_back(',');
          Append("[%.2f,%.2f,%.4f]", s, kps[i][k].x, kps[i][k].y, kps[i][k].score);
        }
        s.push_back(']');
      }
      s += "]}";
    }
    s.push_back('\n');
    if (!WriteAll(kProtoFd, s.data(), s.size())) return 1;
    if (raw) {
      for (auto &v : raw_out) {
        if (!WriteAll(kProtoFd, v.data(), v.size())) return 1;
      }
    }
    return 0;
  }

  if (a[0] == "QUIT") return 1;
  return ReplyError("unknown command: " + a[0]) ? 0 : 1;
}

}  // namespace

int main() {
  // Die with the bridge: the kernel sends SIGTERM when the thread that forked
  // this process exits (PR_SET_PDEATHSIG binds to a thread, design.md 4.3).
  prctl(PR_SET_PDEATHSIG, SIGTERM);
  if (getppid() == 1) {
    Log("parent is gone at start-up, exiting");
    return 1;
  }
  // Protocol on fd 3; fd 1 becomes stderr so that anything the vendor library
  // prints to stdout can never get into the protocol stream.
  if (dup2(1, kProtoFd) < 0) {
    Log("dup2(1, %d) failed: %s", kProtoFd, std::strerror(errno));
    return 1;
  }
  if (dup2(2, 1) < 0) {
    Log("dup2(2, 1) failed: %s", std::strerror(errno));
    return 1;
  }
  std::setvbuf(stderr, nullptr, _IOLBF, 0);

  Model model;
  std::string line;
  while (true) {
    const LineResult lr = ReadLine(0, line);
    if (lr == LineResult::kEof) return 0;
    int rc;
    if (lr == LineResult::kTooLong) {
      // Whatever follows may be a payload that cannot be sized: do not go on.
      ReplyError("command line too long");
      Log("command line over %zu bytes; exiting", kMaxLine);
      rc = 2;
    } else {
      rc = HandleLine(line, model);
    }
    if (rc == 0) continue;
    return (rc == 2) ? 1 : 0;
  }
}
