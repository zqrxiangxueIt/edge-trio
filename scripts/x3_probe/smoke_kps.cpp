// First contact with the body-keypoint model through the libdnn C API
// (design.md 4.5, step 1).  Loads multitask_body_kps_960x544.hbm, prints the
// input/output tensor properties, runs one inference on a raw NV12 file and
// prints the first values of every output, then repeats the inference and
// reports the latency.  Read-only: writes nothing, needs no OpenCV.
//
// Build on the board (from the project root):
//   g++ -O2 -std=c++17 -Wall -o /tmp/smoke_kps scripts/x3_probe/smoke_kps.cpp
//       -L/usr/lib/hbbpu -ldnn -lpthread -ldl -lrt
// Run:
//   /tmp/smoke_kps <model.hbm> <file.nv12> <w> <h> <stride> <core 0|1> <repeat>
//
// The NV12 file is one block: Y plane (h rows), then UV plane (h/2 rows), each
// row w bytes, no padding.  Make one from a JPEG on the board with
// b_edge/nv12.py:  frame, *_ = nv12.to_nv12(cv2.imread(x), 960, 544);
// frame[:, :w].tofile("out.nv12")   (for w = stride that is the whole frame).
// The call sequence is the one the vendor's easy_dnn uses on X3
// (hobot_dnn tros_2.5.4, dnn_node/src/libdnn/easy_dnn/*.cpp):
//   hbDNNInitializeFromFiles -> hbDNNGetModelNameList -> hbDNNGetModelHandle
//   -> input as NV12_SEPARATE (Y and UV as two planes, user memory)
//   -> outputs pre-allocated by the user (hbSysAllocCachedMem)
//   -> hbDNNInfer -> hbDNNWaitTaskDone -> hbDNNReleaseTask, a new task per call.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "dnn/hb_dnn.h"
#include "dnn/hb_dnn_ext.h"
#include "dnn/hb_dnn_status.h"

namespace {

void Fail(const char *what, int32_t ret, int line) {
  std::fprintf(stderr, "FAIL %s: ret=%d (line %d)\n", what, ret, line);
  std::exit(2);
}

#define CHECK(expr)                          \
  do {                                       \
    int32_t ret_ = (expr);                   \
    if (ret_ != 0) Fail(#expr, ret_, __LINE__); \
  } while (0)

double NowMs() {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

const char *TypeName(int32_t t) {
  switch (t) {
    case HB_DNN_IMG_TYPE_NV12: return "NV12";
    case HB_DNN_IMG_TYPE_NV12_SEPARATE: return "NV12_SEPARATE";
    case HB_DNN_TENSOR_TYPE_S16: return "S16";
    case HB_DNN_TENSOR_TYPE_S32: return "S32";
    case HB_DNN_TENSOR_TYPE_F32: return "F32";
    default: return "other";
  }
}

void PrintShape(const hbDNNTensorShape &s) {
  std::printf("(");
  for (int i = 0; i < s.numDimensions; ++i) {
    std::printf("%s%d", i ? "," : "", s.dimensionSize[i]);
  }
  std::printf(")");
}

void PrintProps(const char *tag, int index, const hbDNNTensorProperties &p) {
  std::printf("%s[%d] %s layout=%d valid=", tag, index, TypeName(p.tensorType),
              p.tensorLayout);
  PrintShape(p.validShape);
  std::printf(" aligned=");
  PrintShape(p.alignedShape);
  std::printf(" aligned_bytes=%d quanti=%d shift_len=%d shift=", p.alignedByteSize,
              p.quantiType, p.shift.shiftLen);
  for (int i = 0; i < p.shift.shiftLen; ++i) {
    std::printf("%s%d", i ? "," : "", p.shift.shiftData[i]);
  }
  std::printf("\n");
}

// Bytes to allocate for an output tensor: the vendor's AllocateTensor uses
// element size x aligned dims; alignedByteSize can be slightly larger, so take
// the maximum and round up to a page.
size_t OutputBytes(const hbDNNTensorProperties &p) {
  int32_t elem = 4;
  switch (p.tensorType) {
    case HB_DNN_TENSOR_TYPE_S8:
    case HB_DNN_TENSOR_TYPE_U8: elem = 1; break;
    case HB_DNN_TENSOR_TYPE_S16:
    case HB_DNN_TENSOR_TYPE_U16:
    case HB_DNN_TENSOR_TYPE_F16: elem = 2; break;
    case HB_DNN_TENSOR_TYPE_F32:
    case HB_DNN_TENSOR_TYPE_S32:
    case HB_DNN_TENSOR_TYPE_U32: elem = 4; break;
    default: break;
  }
  int64_t n = elem;
  for (int i = 0; i < p.alignedShape.numDimensions; ++i) {
    n *= p.alignedShape.dimensionSize[i];
  }
  size_t size = static_cast<size_t>(n);
  if (p.alignedByteSize > 0) {
    size = std::max(size, static_cast<size_t>(p.alignedByteSize));
  }
  return (size + 4095) & ~static_cast<size_t>(4095);
}

}  // namespace

int main(int argc, char **argv) {
  if (argc != 8) {
    std::fprintf(stderr,
                 "usage: %s <model.hbm> <file.nv12> <w> <h> <stride> <core 0|1> "
                 "<repeat>\n",
                 argv[0]);
    return 1;
  }
  const char *model_file = argv[1];
  const char *nv12_file = argv[2];
  const int w = std::atoi(argv[3]);
  const int h = std::atoi(argv[4]);
  const int stride = std::atoi(argv[5]);
  const int core = std::atoi(argv[6]);
  const int repeat = std::atoi(argv[7]);
  if (w <= 0 || h <= 0 || stride < w || (h % 2) || (w % 2) || (core != 0 && core != 1) ||
      repeat < 1) {
    std::fprintf(stderr, "bad arguments\n");
    return 1;
  }

  std::printf("libdnn version: %s\n", hbDNNGetVersion());

  // ---- load -------------------------------------------------------------
  hbPackedDNNHandle_t packed = nullptr;
  const char *files[] = {model_file};
  CHECK(hbDNNInitializeFromFiles(&packed, files, 1));
  const char **names = nullptr;
  int32_t name_count = 0;
  CHECK(hbDNNGetModelNameList(&names, &name_count, packed));
  std::printf("models in file: %d", name_count);
  for (int i = 0; i < name_count; ++i) {
    std::printf(" [%d] %s", i, names[i]);
  }
  std::printf("\n");
  if (name_count < 1) {
    std::fprintf(stderr, "no model in file\n");
    return 2;
  }
  hbDNNHandle_t handle = nullptr;
  CHECK(hbDNNGetModelHandle(&handle, packed, names[0]));

  int32_t in_count = 0, out_count = 0;
  CHECK(hbDNNGetInputCount(&in_count, handle));
  CHECK(hbDNNGetOutputCount(&out_count, handle));
  std::printf("inputs: %d, outputs: %d\n", in_count, out_count);

  // ---- input tensor: NV12 as two user-allocated planes ---------------------
  hbDNNTensor input;
  std::memset(&input, 0, sizeof(input));
  CHECK(hbDNNGetInputTensorProperties(&input.properties, handle, 0));
  PrintProps("input", 0, input.properties);
  if (input.properties.tensorType == HB_DNN_IMG_TYPE_NV12) {
    input.properties.tensorType = HB_DNN_IMG_TYPE_NV12_SEPARATE;
  }
  if (input.properties.tensorType != HB_DNN_IMG_TYPE_NV12_SEPARATE) {
    std::fprintf(stderr, "unexpected input type %d\n", input.properties.tensorType);
    return 2;
  }
  // Same edits as easy_dnn's CropProcessor: NCHW, h at index 2, w at index 3.
  input.properties.validShape.dimensionSize[0] = 1;
  input.properties.alignedShape.dimensionSize[0] = 1;
  input.properties.validShape.dimensionSize[2] = h;
  input.properties.validShape.dimensionSize[3] = w;
  input.properties.alignedShape.dimensionSize[2] = h;
  input.properties.alignedShape.dimensionSize[3] = stride;

  hbSysMem y, uv;
  std::memset(&y, 0, sizeof(y));
  std::memset(&uv, 0, sizeof(uv));
  CHECK(hbSysAllocCachedMem(&y, h * stride));
  CHECK(hbSysAllocCachedMem(&uv, (h / 2) * stride));
  std::memset(y.virAddr, 0, y.memSize);
  std::memset(uv.virAddr, 0, uv.memSize);
  {
    FILE *f = std::fopen(nv12_file, "rb");
    if (!f) {
      std::fprintf(stderr, "cannot open %s\n", nv12_file);
      return 2;
    }
    for (int r = 0; r < h; ++r) {
      if (std::fread(static_cast<uint8_t *>(y.virAddr) + r * stride, 1, w, f) !=
          static_cast<size_t>(w)) {
        std::fprintf(stderr, "short read in Y plane\n");
        return 2;
      }
    }
    for (int r = 0; r < h / 2; ++r) {
      if (std::fread(static_cast<uint8_t *>(uv.virAddr) + r * stride, 1, w, f) !=
          static_cast<size_t>(w)) {
        std::fprintf(stderr, "short read in UV plane\n");
        return 2;
      }
    }
    std::fclose(f);
  }
  CHECK(hbSysFlushMem(&y, HB_SYS_MEM_CACHE_CLEAN));
  CHECK(hbSysFlushMem(&uv, HB_SYS_MEM_CACHE_CLEAN));
  input.sysMem[0] = y;
  input.sysMem[1] = uv;

  // ---- outputs: pre-allocated once, reused for every inference -------------
  std::vector<hbDNNTensor> outputs(out_count);
  std::vector<hbSysMem> out_mem(out_count);
  for (int i = 0; i < out_count; ++i) {
    std::memset(&outputs[i], 0, sizeof(hbDNNTensor));
    std::memset(&out_mem[i], 0, sizeof(hbSysMem));
    CHECK(hbDNNGetOutputTensorProperties(&outputs[i].properties, handle, i));
    PrintProps("output", i, outputs[i].properties);
    CHECK(hbSysAllocCachedMem(&out_mem[i], OutputBytes(outputs[i].properties)));
    outputs[i].sysMem[0] = out_mem[i];
  }

  // ---- infer -------------------------------------------------------------
  hbDNNInferCtrlParam ctrl;
  HB_DNN_INITIALIZE_INFER_CTRL_PARAM(&ctrl);
  ctrl.bpuCoreId = (core == 0) ? HB_BPU_CORE_0 : HB_BPU_CORE_1;
  std::vector<double> t_infer, t_wait, t_rel;
  for (int it = 0; it < repeat; ++it) {
    hbDNNTaskHandle_t task = nullptr;
    hbDNNTensor *out_ptr = outputs.data();
    const double a = NowMs();
    CHECK(hbDNNInfer(&task, &out_ptr, &input, handle, &ctrl));
    const double b = NowMs();
    CHECK(hbDNNWaitTaskDone(task, 5000));
    const double c = NowMs();
    CHECK(hbDNNReleaseTask(task));
    const double d = NowMs();
    t_infer.push_back(b - a);
    t_wait.push_back(c - b);
    t_rel.push_back(d - c);
  }
  for (int i = 0; i < out_count; ++i) {
    CHECK(hbSysFlushMem(&outputs[i].sysMem[0], HB_SYS_MEM_CACHE_INVALIDATE));
  }
  std::vector<double> total;
  for (int i = 0; i < repeat; ++i) {
    total.push_back(t_infer[i] + t_wait[i] + t_rel[i]);
  }
  std::sort(total.begin(), total.end());
  auto mean = [](const std::vector<double> &v) {
    double s = 0;
    for (double x : v) s += x;
    return s / v.size();
  };
  std::printf("core %d, %d runs: submit %.2f ms, wait %.2f ms, release %.2f ms (mean); "
              "total min %.2f p50 %.2f p95 %.2f max %.2f ms\n",
              core, repeat, mean(t_infer), mean(t_wait), mean(t_rel), total.front(),
              total[total.size() / 2], total[static_cast<size_t>(0.95 * (total.size() - 1))],
              total.back());

  // ---- dump --------------------------------------------------------------
  for (int i = 0; i < out_count; ++i) {
    const auto &p = outputs[i].properties;
    const auto *base = static_cast<const uint8_t *>(outputs[i].sysMem[0].virAddr);
    std::printf("output[%d] %s:", i, TypeName(p.tensorType));
    if (p.tensorType == HB_DNN_TENSOR_TYPE_F32) {
      const float *f0 = reinterpret_cast<const float *>(base);
      std::printf(" head floats:");
      for (int k = 0; k < 8; ++k) std::printf(" %.3f", f0[k]);
      const float bytes = f0[0];
      const int n = static_cast<int>(bytes / 24);
      std::printf("\n  records: %d (byte size %.0f)\n", n, bytes);
      const auto *rec = reinterpret_cast<const float *>(base + 24);
      for (int k = 0; k < n && k < 30; ++k) {
        std::printf("  box %d: %.1f %.1f %.1f %.1f score %.3f class %.0f\n", k, rec[k * 6],
                    rec[k * 6 + 1], rec[k * 6 + 2], rec[k * 6 + 3], rec[k * 6 + 4],
                    rec[k * 6 + 5]);
      }
    } else if (p.tensorType == HB_DNN_TENSOR_TYPE_S32) {
      const int32_t *i0 = reinterpret_cast<const int32_t *>(base);
      std::printf(" head int32:");
      for (int k = 0; k < 16; ++k) std::printf(" %d", i0[k]);
      std::printf("\n");
    } else if (p.tensorType == HB_DNN_TENSOR_TYPE_S16) {
      std::printf(" head int16 (row stride %d bytes):", p.stride[2]);
      for (int r = 0; r < 3; ++r) {
        const int16_t *row = reinterpret_cast<const int16_t *>(base + r * p.stride[2]);
        std::printf(" [");
        for (int k = 0; k < 8; ++k) std::printf("%s%d", k ? "," : "", row[k]);
        std::printf("]");
      }
      std::printf("\n");
    }
  }

  // ---- teardown ----------------------------------------------------------
  for (int i = 0; i < out_count; ++i) CHECK(hbSysFreeMem(&out_mem[i]));
  CHECK(hbSysFreeMem(&y));
  CHECK(hbSysFreeMem(&uv));
  CHECK(hbDNNRelease(packed));
  std::printf("done\n");
  return 0;
}
