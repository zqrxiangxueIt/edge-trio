# 设备笔记：RDK X3 与树莓派 5

这份文件记录在真机上确认过的事实。每条都标了“实测”或“查阅”（来自公开文档，未在本机复核）。
改动了板子上的状态（装了东西、改了配置）就在文末的“板子现状”里更新一行。

## 1. RDK X3（边缘侧 B，房间 2）

| 项目 | 事实 | 来源 |
|---|---|---|
| 板型 | Hobot X3 PI V2.1（设备树 `/proc/device-tree/model`），系统镜像 3.0.3（`/etc/version`） | 实测 |
| 系统 | Ubuntu 22.04.5 用户态，内核 4.14.87，aarch64，glibc 2.35，Python 3.10.12，pip 22（已配清华镜像） | 实测 |
| CPU / 内存 / 存储 | 4×Cortex-A53 @1.5 GHz，4 GB，无 swap，根分区剩约 21 GB | 实测 |
| BPU | 双核：`/dev/bpu_core0`、`/dev/bpu_core1`；利用率在 `/sys/devices/system/bpu/bpu{0,1}/`（`ratio`、`users`） | 实测 |
| 摄像头 | 通用 USB UVC 相机（`10bb:2b08`），节点 `/dev/video8`，MJPG 最高 1920×1080@60，960×540@60/30、1280×720@60/30；720p MJPG@30 实测 30.5 fps，帧间隔标准差 2.1 ms。`/dev/video0-7` 是 SoC 的 ISP 节点，没有接 MIPI 传感器 | 实测 |
| 网络 | 只有 Wi-Fi（wlan0，802.11ac）；`eth0` 未接 | 实测 |
| 温度 | 空闲 39–40 °C，连续跑 BPU 基准后 40 °C | 实测 |
| 工具链 | gcc 11.2、cmake 3.22、gdb、v4l2-ctl；没有 docker、没有 `python3-venv`/`ensurepip` | 实测 |
| ROS | TROS humble 2.3.1 在 `/opt/tros/humble`，ROS 2 humble 在 `/opt/ros/humble`；`rclpy` 要先 `source /opt/tros/humble/setup.bash` 才能导入 | 实测 |

### 1.1 BPU 推理：Python 里能做什么、不能做什么

- 导入方式是 `from hobot_dnn import pyeasy_dnn as dnn`（hobot_dnn 2.3.0）。旧文档里的 `pyeasydl` 在这个镜像上不存在。
- 对象式接口：`m = dnn.load(path)[0]`；`m.forward(nv12_array)` 返回输出张量列表，每个张量有 `.buffer`（numpy）和 `.properties`（`.dtype` `.layout` `.shape` `.tensor_type` `.scale_data`）。`.buffer` 和 `.properties.shape` 只读；`m.estimate_latency` 是个常数 100，没有参考价值。
- **能用**：`/opt/hobot/model/x3/basic/` 下的 `.bin` 模型。
- **不能用**：TROS 包里的 `.hbm` 模型（`multitask_body_kps_960x544.hbm`、`handLMKs.hbm`、`faceLandmark106pts.hbm`）在 `Model_forward` 里段错误（gdb 回溯停在 libc 的拷贝函数里，被 `pyeasy_dnn.so` 的 `Model_forward` 调用）。这类模型只能走 libdnn 的 C 接口或厂商的 C++ 节点。
- **NV12 的行跨度必须补齐到 16 字节的倍数**（宽 300 → 304）。不补齐时推理不报错，但输出是乱的：有人画面被整幅判成“显示器 0.93”。补齐后同一张图检出“人 1.00 / 0.99”。传入的缓冲区最好补到 `3·h·w` 字节，避免绑定层读越界。
- 实测延迟（单核，一次 `forward`）：

| 模型 | 输入 | 延迟 |
|---|---|---|
| mobilenetv1_224x224_nv12.bin | 224×224 | 3.3 ms |
| ssd_mobilenetv1_300x300_nv12.bin | 300×300（跨度 304） | 7.3 ms |
| mobilenet_unet_1024x2048_nv12.bin | 2048×1024 | 43.5 ms |
| yolov8n_640x640_nv12.bin | 640×640 | 114 ms |
| yolov10n_640x640_nv12.bin | 640×640 | 未单独计时，与 yolov8n 同量级 |
| yolov5s_v7_640x640_nv12.bin | 640×640 | 200 ms |

- 两个进程同时跑 SSD，各自 7.7–7.9 ms（单进程 7.4 ms）：两个核确实可以并行服务两路。
- 官方给出的 X3 数字（查阅，OpenExplorer v2.6.6 文档）：MobileNetv1@224 3.2 ms，SSD_MobileNetv1@300 6.9 ms，YOLOv5s@672 65 ms，UNet@1024×2048 27.7 ms。本机实测与前三项一致，UNet 偏慢。

### 1.2 人体关键点模型（只能走 C++ 栈）

- 板上有两份：`/opt/tros/humble/lib/dnn_benchmark_example/config/X3/multitask_body_kps_960x544.hbm`（3 个输出）和 `/opt/tros/humble/lib/mono2d_body_detection/config/multitask_body_head_face_hand_kps_960x544.hbm`（9 个输出）。输入 1×3×544×960 NV12，输出人体框和关键点，最多 30 人。关键点是 19 个；厂商文档说其中 17 个是 COCO 关键点，但哪 17 个、什么顺序，上游代码和文档都没有写明（查阅），要在板上用带序号的叠图确认。
- 3 输出版本的张量（实测读取形状，按下标顺序）：输出 0 `(1,1,31,5)` int16、输出 1 `(1,1,31,6)` float32，是同一批已解码人体框的两种数据类型；输出 2 `(30,16,16,57)` int32，每个人体框一张 16×16 的热图，57 = 19 个得分通道 + 19 个 (x 偏移, y 偏移)。厂商基准程序的注释写明框取输出 1、关键点取输出 2（`dnn_benchmark_example/include/workflow.h:99–102`，查阅）。
- 输出 1 的布局（2026-12-22 在板上核对，实测）：开头 24 字节是一个头，头里第一个 float 是后面有效记录的总字节数，记录数 = 总字节数 / 24；每条记录 6 个 float：{left, top, right, bottom, score, class}，坐标是 960×544 输入图上的像素，class 恒为 1。输出 0 是同一批框的 int16 版本：对齐后的形状 `(1,1,4096,8)`，行跨度 16 字节，第一行是头（第一个 int16 是字节数，例如 5 个人时是 80 = 5 × 16），之后每行一个人：{left, top, right, bottom} 是 float 值的 4 倍，第五个是分数的定点（未换算），后面是 −1 填充。本项目只用输出 1。
- 解码算法的官方实现在 `dnn_node/src/output_parser/detection/fasterrcnn_output_parser.cpp`（GitHub `D-Robotics/hobot_dnn`，标签 `tros_2.5.4`，就是板子上这版：`dpkg -l` 里 `tros-humble-dnn-node` 是 2.5.4）。头文件在板上：`/opt/tros/humble/include/dnn_node/util/output_parser/detection/fasterrcnn_output_parser.h`。按该标签的源码移植到 `b_edge/bpu_server/bpu_server.cpp`，2026-12-22 在板上跑通（实测），但**没有和厂商节点自己发布的 `body_kps` 比过**（4.7 的“解码对厂商”没做）：
  - 通道：下标 c < 19 是第 c 个关键点的得分；c ≥ 19 时偶数位是第 (c−19)/2 个关键点的 x 偏移，奇数位是它的 y 偏移（.cpp 228–242 行）。
  - 对每个框的每个关键点：在 16×16 上取得分最大的格子 (max_w, max_h)（并列时取先遇到的）。整数按 `int / 2^shift` 还原成浮点，shift 是输出 2 张量属性里的 `shift` 数组，每个通道一个（厂商节点加载后用 `GetOutputTensorProperties` 读出来：`mono2d_body_detection` 标签 `tros_2.3.0`，`src/mono2d_body_det_node.cpp:240–252`）。
  - `x = (max_w + fp_delta_x) / scale_x + x1`，`y = (max_h + fp_delta_y) / scale_y + y1`。其中 `fp_delta = 还原后的偏移 × 0.1 × 16`，`scale_x = 16 / w`，`scale_y = 16 / h`，`w = x2 − x1 + 1`，`h = y2 − y1 + 1`（.cpp 190–197、246–250 行，.h 32–35 行）。源码里写的是 `+ 0.46875 + kps_anchor_param_`，而 `kps_anchor_param_` 默认 −0.46875，合起来是 0。之前这则笔记里的 `+0.5` 和“框宽不加 1”是错的。
  - 得分 = sigmoid(还原后的最大值)（.cpp 253 行）。解析器输出 19 个点（.h 31 行），不做筛选。
- 厂商基准程序 `dnn_benchmark_example`（C++，继承厂商的 `DnnNode`）跑这个模型正常：`task_num = 2`（`dnn_benchmark_example/src/workflow.cpp:182`），两个任务交替用两个核，按日志时间戳一轮约 30 ms（含前后处理，实测）。这是两任务流水的吞吐，不是单次同步推理的延迟。它只打印帧率和延迟，不输出解析后的关键点（`workflow.cpp:186–248`）。官方文档（查阅）给 9 输出版本的纯推理是约 75 fps。
- 用 C 接口自己调用（2026-12-22 起全部在板上跑通，实测；程序是 `b_edge/bpu_server/bpu_server.cpp`，第一次冒烟是 `scripts/x3_probe/smoke_kps.cpp`）：头文件 `/usr/include/dnn/hb_dnn.h`、`/usr/include/hb_mem_mgr.h`；库 `/usr/lib/hbbpu/libdnn.so`；链接 `-L/usr/lib/hbbpu -ldnn -lpthread -ldl -lrt`，`libdnn.so` 自带 RPATH，运行时不用设 `LD_LIBRARY_PATH`。厂商节点的做法（`dnn_node_impl.cpp`，同行号），本项目照做：
  - 加载：`hbDNNInitializeFromFiles` → `hbDNNGetModelNameList` 取名字 → `hbDNNGetModelHandle`（160–177 行）。不能跳过取名直接给路径。
  - 输入：NV12 模型按 Y、UV 两个独立平面传（`easy_dnn/input_process.cpp:38–40` 把 NV12 当作 NV12_SEPARATE），要求 `y_stride == uv_stride`（45–47 行），物理地址 16 字节对齐（115–118 行）。内存用 `hbSysAllocCachedMem` 分配，读结果前 `hbSysFlushMem(HB_SYS_MEM_CACHE_INVALIDATE)`。
  - 推理：每次推理都新建任务，一个任务不能重复用（209–212 行）：`hbDNNInfer` → `hbDNNWaitTaskDone` → `hbDNNReleaseTask`。核号放在每次调用的 `hbDNNInferCtrlParam.bpuCoreId` 里（525–527 行），不是模型句柄的属性；不指定时厂商节点让各任务在两个核之间交替（246–264 行）。
  - 一个坑：推理因参数不合法失败（`HB_DNN_INVALID_ARGUMENT`）时，厂商节点会换默认参数重试，并从此不再应用参数设置（383–396 行），指定的核就这样悄悄失效。自己调用时要显式报错。
  - 另一条路：照 `dnn_benchmark_example` 直接继承 `DnnNode`（`workflow.cpp:152–156`），推理、双任务流水、核交替和官方解析器都是板上已验证的现成代码，不必移植解码器；代价是编译和运行都要先 `source /opt/tros/humble/setup.bash`。C 接口这条路已经通了，这条路没有试。

**本项目在板上的实测（2026-12-22，`b_edge/selftest_bpu.py`，25 张 960 宽的静帧——两段弯举各 12 帧，加 Ultralytics 的 `bus.jpg`（两个正面全身的人）——`bash scripts/deploy_x3.sh --selftest` 可复现）：**

自检的退出码只有三种含义：0 = 它负责的 7 条门槛（解码自洽、解码对厂商、19→17 顺序、基本可用、关键点对 GPU、检出对 GPU、姿态一致）这一次全都评了且全过；1 = 有门槛不过；3 = 没有不过的，但有门槛评不了（测试集或参照不全）；2 = 跑不起来。没评的门槛不算通过。两房间同跑和两条保底路线不归它评，每次运行都单独列出来。**2026-12-22 这组数据下退出码是 3**：过了的 3 条是解码自洽、解码对厂商、关键点对 GPU；评不了的 4 条及原因见下面的表和板卡笔记 1.2 末尾。

书桌样本那组（`--data data/room_scale/pi_desk_20261222/frames --out b_edge/selftest_out_desk`：6 帧，人侧坐在三米外的课桌前、逆光，GPU 参照每帧 1 人）2026-12-22 在板上跑过，**退出码同样是 3**，记录 `b_edge/selftest_out_desk/gates.json`（板上拷回，sha256 核对过；叠图没有拷）：解码自洽通过（114 个点，最大差 0.005 px），关键点对 GPU 通过（肩髋膝 66/72 = 91.7 %，17 点合计 161/168 = 95.8 %，12 张图含镜像，1 个点被置为不可见）；检出对 GPU 总体 12/12，但没有躺的帧，没评；解码对厂商没有这组帧的厂商参照，没评；19→17 顺序没有人眼复核记录，没评；基本可用没评——GPU 参照在这组帧上每帧只有 15/17 个点 ≥ 0.5（镜像帧 13/17），全身样本 0 个，要 20 个，BPU 的 17 个点 6/6 帧全部可见只是参考指标；姿态一致没评（只有坐的帧）。之前汇报里说的“退出码 0、基本可用通过”不对，以这份记录为准。

| 项目 | 数字 | 备注 |
|---|---|---|
| 模型加载（`hbDNNInitializeFromFiles` 到句柄就绪） | 126–137 ms | 每个 `bpu_server` 进程一次 |
| 单次同步推理，核 0 独占 | p50 15.6 ms，p95 16.7，最大 17.2（200 次） | 1–4 人；`test0.jpg` 5 人时 17.6 ms |
| 单次同步推理，核 1 独占 | p50 15.6 ms，p95 16.7，最大 17.8 | 两个核一样 |
| 两路同时（核 0、核 1 各一个进程，两个线程喂） | 各 p50 16.8–16.9 ms，p95 17.9–18.0 | 比独占慢约 1.3 ms；两路合计约 100 次/秒 |
| BPU 侧执行时间（`/sys/devices/system/bpu/bpu0/queue` 日志里每次推理的 `r_time`） | 约 12.4 ms（11.3 + 0.43 + 0.19 + 0.42） | 主机测到的 15.6 ms 里约 3 ms 是任务创建、缓存维护等开销（推断） |
| 连续推理不崩 | 8000 次连续同步推理（冒烟程序），自检 200 次 × 4 路 | |
| 解码自洽 | C++ 进程内解码对 Python 独立解码（`scripts/x3_probe/decode_check.py`），1178 个点最大差 0.005 px | 0.005 是应答里两位小数的舍入；少于 57 个点（3 个人）不算过 |
| 解码对厂商 | 厂商 `mono2d_body_detection` 节点（9 输出模型、厂商自己的解析器）对同一帧的 `body_kps`：肩、髋 4 个点落在 0.1 倍框高内的比例 131/140 = 93.6 %（25 帧） | 参照由 `scripts/x3_probe/vendor_body_kps.py` 在板上录成 `b_edge/selftest_data/vendor_ref.jsonl`，做法和坑见 1.6 |
| 输出解码（在 `bpu_server` 里） | 0.15 ms | |
| 绑核是否生效 | 生效：只跑核 0 时 `bpu0/ratio` 升到 89–90、`bpu1/ratio` 保持 0；只跑核 1 时反过来；两路同时两边都到 89–92，峰值 99 | 见下面关于 `ratio` 的说明 |
| 19 个点的顺序 | 0–16 落在 YOLO11n-pose 同序号 COCO 点的位置上（肩、髋、膝 97 %、17 点合计 92 % 在 0.1 倍框高内，50 张图含镜像）；镜像配对：把图左右翻转再跑，每个点和它左右孪生点（下标 ±1）在翻转图上的位置对得上，346/354 = 97.7 %（不交换下标的对照 38.7 %）；17、18 是多出来的两个点，落在腕部附近 | **左右到底是“人的左右”还是“画面的左右”没有证实**：手头所有素材（两段弯举的侧视、`bus.jpg` 的正面）里人的左侧都在画面右侧，两种假设给出完全一样的叠图和一样的 YOLO 对照，把图左右翻转也区分不了；要背面视角的帧（manifest 的 `view: back`）。自检里“19→17 顺序”这条因此不会过，除非有记录在案的人眼复核（`kps19_review.json`，要覆盖本次渲染的全部叠图且至少 5 张背面视角） |

- `/sys/devices/system/bpu/bpu{0,1}/ratio`（实测）：是一个百分比，带几秒的滑动平均，负载开始后要 4–5 秒才升到稳态（6 → 31 → 44 → 77 → 85 → 89），空闲后几秒内归零。单核背靠背同步推理时稳态 89–90，不是 100（每次 15.6 ms 里 BPU 只忙 12.4 ms 左右）。按 0–100 换算即可（design.md 3.4 留的“满量程”问题）。`users` 文件是整张任务表，一读几百 KB，别在循环里读。
- 厂商库初始化时会往 **stdout** 打日志（`[HBRT] …`、`[BPU_PLAT] …`、`[DNN] …`），所以 `bpu_server` 把协议应答放到 fd 3，fd 1 改成 stderr 的副本，库的日志不会混进协议流。
- 板上两份 libdnn 版本不同：`/usr/lib/hbbpu/libdnn.so`（`bpu_server` 链接的，`hbDNNGetVersion` 报 1.18.6 / HBRT 3.15.25）和 `hrt_model_exec` 自己报的 1.23.5 / HBRT 3.15.46。前者加载模型时会警告“库版本 3.15.46 与模型编译版本 3.12.7 不一致”，结果正常。`hrt_model_exec model_info --model_file <hbm>` 可以离线打印输入输出张量属性，不用写代码。
- `hbDNNWaitTaskDone` 的超时按毫秒传，`bpu_server` 传 2000，超时按出错处理并继续服务。
- 自检里对 GPU 参照（`scripts/selftest_gpu_ref.py` 在 PC 上用 YOLO11n-pose 生成，原图和镜像各一份，共 50 张）的门槛（板上评，实测）：检出对 GPU 105/114 = 92.1 %（门槛 90 %），但没有躺的帧，躺姿那半条没评；关键点对 GPU：GPU 可见的点（c ≥ 0.5）里 BPU 的点落在 0.1 倍框高内，肩髋膝 519/535 = 97.0 %（门槛 85 %），17 点合计 1224/1334 = 91.8 %（门槛 75 %），被置为不可见（c ≤ 0.25）的 11 个点都算未命中；最弱的是两只腕（左 55/83、右 46/86，拿哑铃的那只手）。`kps_conf_min` 用的暂定值 0.25，没有扫。
- 姿态一致（`pc/activity/posture.py` 在板上也能跑，部署脚本会同步 `pc/activity/`）：GPU 关键点和 BPU 关键点分别喂给分类器，站 37/53 = 70 %，坐 2/9，躺 0/0——样本不够也不全，这条没评；站的 70 % 低是因为这些帧脚在画面外，少一两个点分类结果就在站和未知之间跳（推断，没逐帧核）。这是 18:22 那次板上运行的数字，对应当时的分类器。这条的数字取决于分类器的版本，改了 `posture.py` 之后用 `selftest_bpu.py --results <bpu_results.jsonl>` 在 PC 上从同一份录下的结果复算（不用占板子；2026-12-22 实测：书桌那组离线复算和板上记录逐个数字相同，25 张静帧那组只在四舍五入上差 1 个点，17 点合计 1223/1334 对板上的 1224/1334，是 3 个记录值恰好压在 0.25 上的点造成的，离线记录里会数出来）。去掉“膝角 ≤ 75° 且髋在坐姿高度就算蹲”这条规则之后（书桌坐姿的膝角实测 46–86°，见 `posture.py` 的说明）离线复算：25 张静帧站 55/60、坐 1/2、躺 0/0；书桌那组坐 12/12（板上记录是 7/10）、站和躺 0/0。两组都还是没评：躺的帧 0 个。离线记录是 `gates_offline.json`，退出码永远记 3。
- 基本可用（字面标准：至少 20 张全身都在画面里的图，八成给出 17 个点全可见的人）：GPU 参照里全身 17 个点都可见的只有 `bus.jpg` 里的 2 个人，不够 20，这条没评。这 2 个人 BPU 都给出 17 个可见点。弯举的帧人只到髋或膝，脚不在画面里，不可见的膝、踝得分在 0.21–0.52 的噪声底上，所以“≥ 12 个点可见”只能当参考指标打印，不是门槛。
- 模型会把镜子里的人影（`curl_a`）和人形假人（`curl_b`）都检成人，分数 0.8–0.99，骨架也完整；`curl_b_05` 里右手在口袋里，右腕的点（c = 0.51）落在背景假人头上，离右肘 365 px。厂商节点在这帧只检出主人一个人。

### 1.3 SSD（可以用 Python 绑定）

- `ssd_mobilenetv1_300x300_nv12.bin` 是 VOC 20 类（加背景共 21 类）： aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor。室内能用上的是 person、chair、sofa、pottedplant、tvmonitor、bottle。
- 输出是 6 对 float32 张量，特征图依次 19×19、10×10、5×5、3×3、2×2、1×1。每对里第一个是框（每像素 `A×4` 个值，是先验框上的编码偏移，方差 0.1/0.1/0.2/0.2），第二个是得分（每像素 `A×21` 个值，**是 softmax 之前的 logit**，第 0 通道是背景）。19×19 上每像素 3 个先验框，其余 6 个，共 1917 个。
- 先验框：步长 {15, 30, 60, 100, 150, 300}，最小边 {60, 105, 150, 195, 240, 285}，最大边 {−, 150, 195, 240, 285, 300}，宽高比 {1, 2, 1/2}（第一个特征图）和 {1, 2, 1/2, 3, 1/3}（其余）。解码后是 300×300 输入图上的像素坐标。
- 一个格子里先验框的顺序（2026-12-22 在板上试出来的，实测）：最小框，然后是 √(min·max) 的框（有最大边的特征图上），再是宽高比 2、1/2、3、1/3 各一对。把 √(min·max) 放到宽高比之后去解码，`curl_b` 的人会解成一个横贯整幅的错框。完整的解码在 `b_edge/decoders.py` 的 `decode_ssd`。
- 实测（2026-12-22，`b_edge/bpu.py` 的 `SsdModel.detect`）：`forward` 7.65 ms（p50，p95 7.7）；letterbox 加 NV12 转换 4.1 ms；解码 5.6 ms。24 张自检帧里 SSD 的“人”框都和 BPU 人体框有 IoU ≥ 0.5；`curl_b` 里的人形假人也被判成人（0.95、0.77）。两个数要注意：`np.exp` 在 1917×21 的 float32 上要 1.8 ms，`cv2.exp` 0.4 ms（结果差 1e-5）；先验框用纯 Python 循环生成要 10 ms，`decode_ssd` 按特征图形状缓存了。
- 可运行的解码在 `scripts/x3_probe/ssd_stride.py`。

### 1.4 CPU 开销（A53，OpenCV 单线程，实测）

| 操作 | 640 宽 | 960 宽 | 1280×720 |
|---|---|---|---|
| JPEG 解码 | 4.2 ms | 9.0 ms | 19.9 ms |
| JPEG 编码（质量 75） | 5.0 ms | 10.8 ms | 19.0 ms |

板子上有硬件编解码的 Python 接口 `hobot_vio.libsrcampy`（`Encoder`、`Decoder`），但只验证了按文件解码这一次调用能返回 NV12 数据；按帧喂入的用法没试通（对同一个文件重复 `decode()` 会阻塞）。官方数字（查阅）：1080p JPEG 硬件解码约 4.4 ms、编码约 4.7 ms。

BPU 通路每帧各段的耗时（2026-12-22，`b_edge/selftest_bpu.py`，p50，实测）：

| 段 | 960×540 的帧 | 960×1706 的竖帧 | 备注 |
|---|---|---|---|
| JPEG 解码（`cv2.imread`） | 9.7 ms | 28.6 ms | |
| letterbox + BGR→NV12（`nv12.to_nv12`，到 960×544） | 3.3 ms | 6.6 ms | 960×540 不缩放；竖帧缩到 306×544，两边各补 326 列 |
| 管道：Python 写入 + 等应答 | 0.6 ms 写 783 KB | | 管道扩到 1 MB（`F_SETPIPE_SZ`）后一次 `write` 就完 |
| 管道：`bpu_server` 读入两个平面 | 0.8 ms | | 直接读进 `hbSysAllocCachedMem` 的内存，不再拷贝 |
| 管道往返减去推理（纯开销） | 3.3 ms | | 含 `json.loads`、读应答线程的唤醒（应答改由后台线程读、调用方带超时等，多花约 0.3 ms） |
| 映射回源图 + 19→17 + 裁剪 | 1.3 ms | | 一次处理一帧里的所有人 |

踩过的坑（都是实测）：

- `canvas[:] = (0, 0, 0)`（用元组给三通道赋值）在板子上要 23 ms，`canvas[:] = 0` 或 `np.zeros` 只要 0.2 ms。
- `cv2.resize` 的 `INTER_AREA` 只在整数倍缩小时走快路径（1920×1080 → 960×540 用 3.5 ms）；非整数倍时落到通用路径，960×540 → 300×168 要 18 ms、1080p 要 56 ms、960×1706 → 96×170 要 36 ms，而 `INTER_LINEAR` 只要 1–4 ms。`nv12.resize_interpolation` 按这个规则选。
- `subprocess.Popen(bufsize=0)` 拿到的 `FileIO.readline()` 是一个字节一次 `read()` 系统调用，4 KB 的应答要 3–4 ms；套一层 `io.BufferedReader` 后管道往返从 22.3 ms 降到 18.5 ms。
- OpenCV 的 `BGR2YUV_I420` 输出的是演播室范围（黑的 Y 是 16，不是 0）。
- 子进程活着却不应答时（厂商库卡住、被 SIGSTOP），纯 `read()` 会永远阻塞；`bpu.py` 现在由一个后台线程读应答，调用方带超时等（LOAD 10 s，INFER 5 s），超时就杀掉子进程并交给看护重拉。板上的替身实验（`scripts/x3_probe/supervisor_check.py`）：LOAD 不应答 2.0 s 报错、子进程被杀且不留僵尸；INFER 不应答 2.0 s 报错，0.5 s 后重拉成功。

### 1.5 链路（实测）

- PC → X3 TCP 吞吐 9.1 MB/s；树莓派 → X3 10.5 MB/s（两边都在 Wi-Fi 上）。
- 树莓派 ↔ X3 ping：最小 1.4 ms，平均 13 ms，最大 90 ms，20 个包无丢失。
- 板子能直连 pypi.org 和 pkgs.tailscale.com。

### 1.6 操作要点

- 登录用专用密钥：`ssh -i <x3_key> -o IdentitiesOnly=yes root@<x3_host>`。`x3_key` 等取自 `config.local.json`。
- 通过管道把脚本喂给板子上的 `python3 -`（`ssh ... 'python3 -u -' < script.py`）。命令行里塞很长的 heredoc 会被截断。
- `pkill -f` 的模式会匹配到发起命令的 shell 自己（命令行里含有同样的字符串），要用方括号写法，例如 `pkill -f 'bridge[.]py'`；先 kill 再启动要分成两次 ssh。同理，`pkill -f "sshd: root@notty"` 会把当前这条 ssh 自己也杀掉（2026-12-22 试过），清理残留会话要按 pid 杀。
- ssh 一律加 `-o ServerAliveInterval=5 -o ServerAliveCountMax=3`（`scripts/deploy_x3.sh` 已经带了）：板子走 Wi-Fi，连接掉了以后不加这两个选项的 ssh 会永远挂着，2026-12-22 一次部署里连挂了两条。
- 板上的项目目录是 `x3_dir`（现在是 `/root/edge_trio`），同步、编译、自检都走 `scripts/deploy_x3.sh`：不带参数是同步加编译，`--selftest` 再跑自检并把 `b_edge/selftest_out*/` 拉回 PC（退出码就是自检的：0/1/3/2），`--run <命令>` 在目录里执行任意命令。只同步 `common/`、`b_edge/`、`pc/activity/`、`scripts/x3_probe/` 和它自己。
- 自检用 `--out` 指定输出目录时，要放在 `b_edge/` 下、名字以 `selftest_out` 开头，脚本才会把它拷回 PC。2026-12-22 之前脚本只拷 `selftest_out/`，书桌那次（`--out b_edge/selftest_out_desk`）的 `gates.json` 因此留在了板上，PC 上只有结果文件。
- 2026-12-22 20:03 实测：`--pull` 拷回整目录（约 15 MB）在当时的 Wi-Fi 上卡住，约 1 MB 之后 7 分钟没有数据，`ServerAliveInterval` 不报错（连接还在，只是不走数据）；停掉后单独 `cat` 一个 71 KB 的文件几秒就回来。大件走这条链路之前先看 `ping` 的丢包；只要门禁记录的话，`gates.json`、`kps19_overlays.json`、`bpu_results.jsonl` 三个都是小文件，可以单独取。
- 板子上跑得久的命令用 `setsid nohup sh -c "… > /tmp/x.log 2>&1; echo \$? > /tmp/x.rc" &` 脱离 ssh 再轮询结果：Wi-Fi 一掉，直接挂在 ssh 上的命令就跟着断了。
- `/etc/default` 是目录，不是文件；`tailscaled` 的端口配置在文件 `/etc/default/tailscaled`。
- `hrut_ina226` 在这块板上读不到（没有这颗芯片），测不了整板功耗。
- 摄像头、BPU、ZMQ 端口 5555–5558 是共享资源，同一时间只能有一个程序在用。用完把自己的进程清理干净。`bpu.py` 发现板上已有 `bpu_server` 时拒绝启动并提示 `pkill -x bpu_server`（按可执行文件名精确匹配，和它自己的检查一致；`pkill -f` 会连 `build.sh`、编辑器一起杀）。
- 跑厂商节点做参照（`scripts/x3_probe/vendor_body_kps.py`，它会自己 `source /opt/tros/humble/setup.bash` 再起 ROS 节点，25 帧约 4 分钟），踩过的坑（都实测）：
  - `hobot_image_pub` 的 `image_source` 给一个 .jpg 路径的 list 文件不行（“image with format jpg cannot be found”），给一个只放图片的目录才行；`image_format` 要写 `jpg`，不是 `jpeg`。
  - 它要用 `ros2 launch hobot_image_publisher hobot_image_publisher.launch.py` 起（会连带起 `hobot_shm` 的零拷贝环境节点）；用 `ros2 run` 裸起，报完参数就以 “the given context is not valid” 退出。不要走 `is_compressed_img_pub:=False` 加 `pub_encoding:=bgr` 的裸图模式：960×540 的图段错误（exit −11）。
  - 走厂商自己的链路：发布 JPEG（`CompressedImage`，`/image`）→ `ros2 launch hobot_codec hobot_codec_decode.launch.py codec_in_mode:=ros codec_out_mode:=shared_mem codec_sub_topic:=/image codec_pub_topic:=/hbmem_img` → `mono2d_body_detection`（默认 `is_shared_mem_sub`）。这个节点的模型和 tracker 配置是相对路径 `config/…`，必须在 `/opt/tros/humble/lib/mono2d_body_detection/` 下启动，否则 `Load model … fail, ret: -6000006`。它的参数 `is_shared_mem_sub` 是整型，传 `False` 会报 “Wrong parameter type”。
  - 编解码节点会把 `frame_id` 改成流水号，`pub_name_mode:=1` 的文件名传不过去，所以一次只发一帧、等 4 条应答取最后一条、再换下一帧；发布节点要先等 codec 和检测节点起来约 10 秒（DDS 发现慢），一次性发完的发布节点对方根本没看到。结果在 `ai_msgs/msg/PerceptionTargets` 里：每个 `type: person` 的 target 带 `rois[0].type: body` 和 `points[0].type: body_kps`（19 个点），头、脸、手各是 `type: person` 的 target，靠 `rois[0].type` 区分；坐标是源图像素，框的 confidence 字段是 0，分数要看点。竖屏 960×1706 的帧它也能出结果。

## 2. 树莓派 5（端侧 A，房间 1）

| 项目 | 事实 | 来源 |
|---|---|---|
| 板型 | Pi 5 Model B（4 GB），Ubuntu 24.04，Python 3.12，内核 6.8 | 实测 |
| 网络 | 只有 Wi-Fi（wlan0）；和 PC、X3 同一网段；三台都在同一个 Tailscale 网络里，局域网内直连。地址见 `config.local.json` | 实测 |
| 摄像头 | USB 全局快门相机（`32e4:0234`），`/dev/video0`，MJPG，720p@30 稳定；必须显式设 FOURCC=MJPG | 实测 |
| Python 环境 | 上一版项目留下的虚拟环境（路径见 `config.local.json` 的 `pi_python`）里已有 opencv 5.1、pyzmq 27.3、numpy 2.5、ai-edge-litert，本项目的端侧代码可以直接用这个解释器跑 | 实测 |
| 时钟 | 系统显示已同步，但和 PC 相差约 0.8 秒；偏移永远现测，不要假设 | 实测 |
| 端侧每帧耗时 | raw 5.9 ms，event 12.2 ms，cascade 23.6 ms（检测 19 ms），privacy 29.4 ms | 上一版实测 |

## 3. PC（输出端）

- Windows 11，Python 3.12（`D:\pythonanzhuang\python`），项目环境 `E:\edge_trio\.venv`。
- CPU Intel Core Ultra 5 125H，GPU AMD Radeon RX 9070 GRE；没有 CUDA，推理走 ONNX Runtime 的 DirectML（YOLO11n-pose 纯推理 5.6 ms，含前后处理约 12 ms，上一版实测）。
- 本机走 Clash 代理 `http://127.0.0.1:7890`：pip 可用；`raw.githubusercontent.com` 和 jsdelivr 不稳定，读 GitHub 文件用网页地址。2026-12-22 补充：`curl -x http://127.0.0.1:7890 https://raw.githubusercontent.com/<org>/<repo>/<tag>/<path>` 这次是通的，`https://api.github.com/repos/<org>/<repo>/git/trees/<tag>?recursive=1` 能列出整棵树，先查树再取文件，比猜路径省事。
- Git Bash 的坑：`~/.ssh/id_rsa` 解析到错的密钥，ssh 一律显式带 `-i`；`origin/main:path` 这类参数会被路径转换改写，要设 `MSYS_NO_PATHCONV=1`；命令里出现反引号会整条失败；`timeout -s INT` 送不到 Windows 的 Python。
- 这个 Git Bash 里 `grep` 其实是 ugrep（ZCode 自带的）：`bash scripts/deploy_x3.sh | grep -v ... | tee log` 这种管道会把输出吞掉、还让 `tee` 等不到 EOF。部署脚本的输出直接重定向到文件（`> log 2>&1`）再读文件。
- pytest 的 `tmp_path` 在本机不可写（默认基目录在 `C:\temp`），测试里用 `tempfile.TemporaryDirectory()`。

## 4. 板子现状（有改动就追加）

| 日期 | 改动 |
|---|---|
| 2026-12-21 | X3：为 PC 生成的专用密钥写入 `/root/.ssh/authorized_keys`；`pip3 install pyzmq`（27.3.0）；安装 Tailscale 1.106.6 静态版到 `/usr/sbin`，`tailscaled.service` 已启用并运行，`/etc/default/tailscaled` 设了端口 41641；发起 `tailscale up --hostname=rdk-x3 --accept-dns=false`。 |
| 2026-12-22 | X3：用户完成授权，设备以 `rdk-x3` 加入 Tailscale 网络，与 PC 在局域网内直连。root 密码按用户的决定保持出厂默认，暂不修改。 |
| 2026-12-22 | X3：新建 `/root/edge_trio/`（`x3_dir`），由 `scripts/deploy_x3.sh` 同步了 `common/`、`b_edge/`、`pc/activity/`、`scripts/x3_probe/`；用板上的 g++ 编出 `b_edge/bpu_server/bpu_server` 和 `bpu_server/smoke_kps`（`build.sh`）；自检的叠图在 `b_edge/selftest_out/`。没有装包，没有改系统配置，没有常驻进程。 |
| 2026-12-22 | X3：跑过厂商的 ROS 节点做参照（`hobot_image_publisher`、`hobot_codec`、`mono2d_body_detection`，都是板上已有的包，用完已停），产物 `b_edge/selftest_data/vendor_ref.jsonl`。同一天板子在 14:09–14:18 之间重启过一次（`uptime` 归零，journal 里前一次启动的最后一条是 13:52:49，没有正常关机的记录，`/sys/fs/pstore` 为空）：不是我们这边触发的，重启前最后一条板端命令是 13:51 的一次单帧探测、已正常结束，原因不明，可能是供电或人为断电。重启后板子的时钟先是回到 2025-06-04（14:24 查时 `System clock synchronized: no`），18:25 再看已经同步（期间 `tar` 同步报几百条 “time stamp … in the future”，不影响文件内容）；重启前它是准的。重启后 Wi-Fi 明显变差（ping 丢包三成、ssh 连接超时），`config.local.json` 的 `x3_host` 已由机主改成 Tailscale 地址。 |
