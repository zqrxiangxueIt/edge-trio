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
| 摄像头 | 通用 USB UVC 相机（`10bb:2b08`），节点 `/dev/video8`，MJPG 最高 1920×1080@60，960×540@60/30、1280×720@60/30；720p MJPG@30 实测 30.5 fps，帧间隔标准差 2.1 ms。`/dev/video0-7` 是 SoC 的 ISP 节点，没有接 MIPI 传感器。**`CAP_PROP_BUFFERSIZE` 不能设 1**：只给驱动一个缓冲时相机在取走一帧到还回缓冲之间没有地方放下一帧，960×540 MJPG 实测只有 18.3 帧/秒（原始）/15.1（转换后），驱动默认（4 个）或 2 个时两种模式都是 30.1（2026-12-22，`scripts/x3_probe/camera_bufsize.py`）。树莓派上的相机同样：设 1 时 15.0 帧/秒，设 2 或不设时 30.0（同一天另测）。用 `CAP_PROP_CONVERT_RGB=0` 可以直接读出 MJPEG 字节（`(1, N)` uint8，FFD8 开头 FFD9 结尾，960×540 平均 24.3 KB/帧），`scripts/x3_probe/camera_raw.py`。桥接程序的 room2 读原始字节、在线程里连续取帧 | 实测 |
| 网络 | 只有 Wi-Fi（wlan0，802.11ac）；`eth0` 未接。信号随位置变化很大：−42 dBm 的位置收发 390–433 Mbit/s；−81 dBm 的位置只有 6–58 Mbit/s，ping 丢包 25% | 实测 |
| 时钟 | 没有断电续航的时钟芯片，每次上电系统时间都回到镜像日期（2025-06），Tailscale 会因为“证书尚未生效”连不上；`boot-time-sync.service` 负责开机对时（见第 4 节） | 实测 |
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
- 从 PC 的 Python 里经 ssh 执行脚本（`pc/power.py`，2026-12-22 实测）：`ssh <选项> -i <key> user@host "bash -s"`，脚本放在 ssh 的标准输入上，本地和远端都不经过引号处理。在 Python 里按名字启动 `bash` 会先命中 `C:\Windows\System32\bash.exe`（WSL 的，5.2.21，看不到 `/c/...`），要用 `shutil.which` 给全路径；`ssh` 按名字启动在这台机器上拿到的是 Git 的那份（`ssh -V`：OpenSSH_9.9p1 / OpenSSL 3.2.3），`pc/power.py` 仍用 `shutil.which` 把它钉死在 PATH 顺序上。
- 板上后台进程的启动写法（两块板子上用 `sleep 31` 替身验证过：pid 文件就是替身的 pid，ppid 1、独立会话）：`setsid nohup sh -c 'd=$1; shift; cd "$d" || exit 1; echo $$ > "$d/<pidfile>"; exec "$@"' sh <目录> <程序> <参数…> > <日志> 2>&1 < /dev/null &`。pid 由即将被 exec 的那个 sh 写，不依赖 setsid 有没有 fork；目录和参数都是内层 sh 的位置参数，带空格也不会散。停：先按模式 `pkill -f '…[.]…'` 发 SIGTERM，等最多 5 秒，再 SIGKILL，最后按名字 `pkill -x bpu_server`。
- ssh 建连失败（`ssh: connect to host <x3_host> port 22: Connection timed out`，`ConnectTimeout=8`）2026-12-22 23:2x–23:4x 之间隔几秒就遇到一次，隔 1–2 秒重试一般就通。`pc/power.py` 对这种没建立会话的失败最多试 3 次；已经执行过的脚本（有任何输出）不重跑。
- `scripts/deploy_x3.sh` 的一次运行（2026-12-22 23:40）在打印 `built b_edge/bpu_server/bpu_server` 之后 ssh 会话没有结束，15 秒后报 `Timeout, server <x3_host> not responding.`、退出码 255；同步和编译其实都完成了（三个文件的 md5 和可执行文件的时间核对过）。
- **X3 的 Wi-Fi 在 5 GHz 小区上会坏**（2026-12-22 23:11–00:07，实测）：当时关联在 bssid `…:ec`（信道 44 / 80 MHz），signal −49 dBm、Link Quality 72/100，扫描 5 GHz 上没有别的 AP；PC→X3 的 ping 丢 25–66%，TCP 连 22 端口 p50 0.1–1.3 秒、p90 0.3–2.1 秒（SYN 重传），同一时刻 PC→树莓派、PC→网关都是 0% 丢包。板上的 wpa_supplicant 日志里，这 56 分钟里被路由器断开 8 次（`CTRL-EVENT-DISCONNECTED … reason=2`），其中一次去关联 2.4 GHz 小区被拒（`CTRL-EVENT-ASSOC-REJECT status_code=17`）。关掉省电（`iw dev wlan0 set power_save off`，量完恢复）没有变化。00:07:03 起路由器把它放到了 2.4 GHz 小区（bssid `…:ea`，信道 11，−41 dBm、Link Quality 97/100），之后 PC→X3 的 20 次 ping 丢 0–10%、p50 5.5–27.5 毫秒，但最大 280–483 毫秒。链路坏的时候 B 对 A 的 ping（超时 0.15 秒）全失败，`pc/power.py` 的开机等不到“A 可达”。

### 1.7 桥接链路（2026-12-22 实测，`b_edge/bridge_main.py`：树莓派 raw 推流 → X3 → PC 上的 `scripts/record_obs.py`）

- 启动：`BpuSupervisor` 两个核各 121–127 ms 加载完，桥接 1 秒内订阅、开相机、测到 `off_ab`。查过 `status` 的三次运行里 `dropped` 和 `bpu.restarts` 都是 0；按 pid 发 SIGTERM（两次）和 `--duration` 到时（一次）都干净退出，板上不留 `bpu_server`。
- room2 的相机：回读 960×540 MJPG 30 fps，原始 MJPG 字节，`rx_kb_per_s` 401–405 KB/s。
- A → B 码率（`status` 的 `rooms.room1.rx_kb_per_s`，10 秒窗口）：树莓派 30 帧/秒 raw 时 1341–1358 KB/s（A 自己的统计是 1337 KB/s）；去掉 `BUFFERSIZE=1` 之前 A 只有 15 帧/秒，609–669 KB/s。帧在 X3 上的到达间隔 p50 67.1 ms（61.8–72.3），15.00 帧/秒、`a_seq` 无缺口。X3 的 Wi-Fi 省电是开着的，关掉再量没有变化（已恢复成开）。
- A 帧头 `ts_capture` 的间隔：30 帧/秒时不是均匀的 33.3 ms，而是 32 / 32 / 36 ms 的三相节拍（最低 31.0，最高 36.9，均值 33.33）；15 帧/秒时 67.1–68.9 ms。
- **节流抽稀。** design.md 4.1 的节流规则（采集时刻比上一帧处理过的晚不到 `1/target_fps − 2 ms` 就跳过）在 30 帧/秒的源、15 帧/秒的目标下，第二帧落在 +64 ms，比门限 64.7 ms 少，被跳过，第三帧才处理：两个房间都稳定每三帧取一帧，`status` 里 10.0–11.9 帧/秒。拿真实时间戳离线重放同一条规则得 10.24 帧/秒。容差做成了 `--throttle-tol`：0.007 秒时两个房间都是 15.00 帧/秒。`tests/test_b_edge_bridge.py::test_throttle_with_the_measured_capture_beat` 复现了这两个数。默认值当时仍是设计里的 0.002；2026-12-23 按这两处实测把默认值和 design.md 4.1 都改成 0.007。
- 每帧各段（`obs` 的 `b_ms`，毫秒，p50 / p95，四次 20–30 秒录制的范围）：

| 段 | room1（树莓派的 960×540 JPEG） | room2（相机原始 MJPG，画面里没有人） |
|---|---|---|
| `dec` | 8.7–10.4 / 9.8–11.7 | 8.3–10.0 / 9.1–14.0 |
| `pipe`（NV12 转换 + 管道往返 − `body`） | 6.1–7.5 / 8.2–9.4 | 6.6–7.7 / 9.4–14.5 |
| `body`（bpu_server 自报） | 15.1–16.2 / 16.7–19.0 | 12.4–13.1 / 14.0–14.1 |
| `post` | 2.7–3.8 / 3.4–5.4 | 0.1–1.3 / 0.2–1.6 |
| `total` | 33.3–37.7 / 36.6–40.2 | 28.6–30.4 / 31.7–37.2 |

- 端到端延迟 `t_proc − t_cap`：room1 p50 50–53 ms、p95 54–57 ms（raw 模式；cascade 时 p50 71.6 ms，含 A 的 a_proc 24 ms）；room2 p50 29–31 ms、p95 32–36 ms。
- 整板 CPU 24–36%（两个工作线程各 10–15 帧/秒时），`bpu.core_ratio` 0.11–0.20。
- 检出情况：room1 的画面里一个人侧坐在三米外的课桌前、逆光。录制 `smoke_raw_02`（每三帧取一）303 条里 289 条有 1 人，17 个点基本都可见；录制 `smoke_raw_03_tol7ms`（每两帧取一）的 30 秒里是成段检出（0–6、16–18、26–29 秒）和成段空，178 条里 139 条有人，空的时候每秒 1 条空记录（`empty_fps`）。是人在动还是模型漏检，隔着网络判断不了。room2 的画面几乎全黑（只有几个 LED 的光点），没有人，所以每秒 1 条空记录。
- 控制信道（PC 上 `scripts/b_ctl.py`，真机上逐条试过）：ping、status、set_config（`target_fps`、`thumbs`、`max_persons`、`kps_conf_min`，应答回完整配置）、set_a_mode（转发到树莓派，cascade 和 raw 都切成功）、set_rate_limit（500 和 0，数值原样进 A 的 `kbps`）、capture（两个房间各一张 960×540、质量 85，B 不落盘）。`producer: gpu` 回 `{"ok":false,"error":"producer gpu is not available in this build (bpu only)"}`，不认识的命令回 `unknown cmd`，`v: 2` 回 `unsupported v: 2`。`thumbs` 打开 8 秒收到 87 条 obs 和 14 条 thumb。
- 分区检测在树莓派上（人坐在课桌前，40 帧，`models/detect.tflite`）：整帧 23/40 检出，分数中位 0.50，18.4 ms；只看 `[480, 220, 800, 640]` 时 40/40，分数中位 0.73，17.3 ms，框在 1280×720 的 `[541, 353, 648, 500]` 附近。用 cascade 加这个区域推流时，B 收到的 167 条里 `a_gate` 为真的 156 条，门控没看到人而 B 看到的 3 条。
- 录下来的真实记录在 PC 的 `data/obs_smoke/`（不入库），每行 `{"topic", "t_rx", "parts"}`，`parts` 是包括主题在内的各段的 base64。
- 板上能跑 pytest：系统 Python 里有 pytest 6.2.5。把 `tests/test_tracker.py`、`tests/test_b_edge_bridge.py` 拷到 `/tmp` 下一个目录，`cd /root/edge_trio && python3 -m pytest -p no:cacheprovider -o pythonpath=/root/edge_trio --rootdir=/root/edge_trio <目录>`，Python 3.10.12 下 83 条全过（相机和 BPU 是替身）。
- 操作上踩的坑（都是实测）：`cd … && cmd &` 和 `cd … && { cmd & …; }` 里 `$!` 是子 shell 的 pid，不是程序的；写成 `setsid nohup sh -c 'cd … && exec python3 …' > log 2>&1 < /dev/null &`。树莓派上 `scripts/deploy_pi.sh --start` 的 ssh 会话有两次在程序已经起来之后还不关，要按 pid 杀那条 `sshd: <用户>@notty`（别杀当前这一条）。bash 脚本里 `"${VAR:?…}"` 的提示文字不能带撇号（`Pi's` 会让整条脚本报找不到匹配的引号）。`ping -c` 对不通的地址会一直等，加 `-W`。`timeout` 只杀直接子进程：`timeout … ssh … | tail` 里 ssh 超时后管道还等得到它的孙进程，要连 `timeout` 后面那一层一起包。

### 1.8 电源管理与端到端冒烟（2026-12-22/23，`pc/power.py`、`scripts/smoke_e2e.py`）

- `PowerManager.on()` 在两块板子干净时 6.9–37.1 秒开机（20 次，其中 19 次在 20 秒以内）：先清理两个板子各一次 ssh，起 A，起 B，再等 B 的 status（运行中、A 可达、A 的帧 1 秒内到过、room2 处理过帧；最多等 60 秒，每 10 秒记一条进度）。`off()` 之后两块板子上没有本项目的进程，端口 5555–5558 空闲，pid 文件已删（每次都核对）。
- **没人的房间按设计每秒只有 1 条记录**（`empty_fps` 1.0，design.md 3.2），所以冒烟测试早先的判据“两个房间每秒不低于 5 条记录”在没人（或人只出现一会儿）的房间里过不了：默认配置下两个房间各 0.92–0.96 条记录/秒，而 B 的工作线程 room1 9.8–9.9 帧/秒、room2 11.7–11.8 帧/秒——链路是通的。2026-12-23 上报后 design.md 0 的验收改成：两个房间 B 的处理帧率都不低于每秒 5 帧；没人的记录按 `empty_fps` 的节奏到（每秒 0.5–1.5 条）；有人的记录不被节流；按 seq 没有丢帧。`scripts/smoke_e2e.py` 照此判，默认配置下退出码 0（见下面的表）。下面这张表是改判据之前用 `--empty-fps 30` 等参数量的链路本身，留作数据：

| 运行（都是 20 秒） | B 的节流容差 | A 的帧率 / A→B 码率 | room1 记录/秒（B 处理帧率） | room2 记录/秒（B 处理帧率） | room1 端到端 p50 / p95 | room2 端到端 p50 / p95 | 旧判据（两个房间 ≥5 条/秒）下的退出码 |
|---|---|---|---|---|---|---|---|
| 默认配置，2 次 | 0.002 | 30 / 507–526 KB/s | 0.92–0.95（9.8–9.9） | 0.94–0.96（11.7–11.8） | 43.4–43.5 / 124–306 ms | 27.8–28.3 / 32 ms | 1（只因为没人的记录被节流） |
| `--empty-fps 30` | 0.002 | 30 / 553 KB/s | 9.42（9.9） | 11.85（12.0） | 42.7 / 160 ms | 27.6 / 32 ms | 0 |
| `--empty-fps 30` | 0.007 | 30 / 556 KB/s | 13.15（13.8） | 15.08（15.0） | 43.3 / 95 ms | 29.5 / 35 ms | 0 |
| `--empty-fps 30 --sample-every 2` | 0.002 | 15 / 292 KB/s | 8.56（9.9） | 11.76（11.8） | 43.7 / 229 ms | 29.1 / 33 ms | 0 |
| `--empty-fps 30 --sample-every 2` | 0.007 | 15 / 272 KB/s | 12.91（14.0） | 15.03（15.0） | 45.0 / 138 ms | 30.6 / 34 ms | 0 |
| `--empty-fps 15`，3 次 | 0.002 | 30 / 453–556 KB/s | 8.55–9.04（9.5–10.0） | 10.02–10.25（11.8） | 42.2–45.2 / 94–184 ms | 29.0–29.3 / 34 ms | 0 |

- 所有运行里按 seq 统计的丢帧都是 0，解码错误和处理错误都是 0；B 的 `dropped` 0、`bpu.restarts` 0；整板 CPU 17.3–26.6%，`bpu.core_ratio` 0.08–0.18。
- room1 比 room2 慢，不是 A→B 这一跳的带宽问题：A 降到 15 帧/秒（码率 553 → 292 KB/s）之后 room1 的记录帧率和端到端延迟都没有变好；把 B 的节流容差从 0.002 放到 0.007，room1 就到 13.15 条/秒（1.7 节在 5 GHz 好链路上量到的是 15.00）。当时默认值没有改；2026-12-23 改成 0.007（design.md 4.1）。
- 端到端 `t_proc − t_cap`：room1 p50 42–45 毫秒，room2 p50 28–31 毫秒。到 PC 的 `t_rx − t_cap`（用流水线测得的 `off_bp`，−1.268 到 −1.274 秒，往返 29–34 毫秒）p50 47–72 毫秒、p95 311–514 毫秒：两个房间的 p95 都由 X3→PC 这一跳的抖动决定（同时段 PC→X3 的 ping 最大 280–483 毫秒）。
- B 对 A 的 ping 偶尔失败：11 次里 2 次在查 status 的那一刻 `a_reachable` 是假（帧仍在到，`a_last_frame_age_s` 0.01–0.02 秒；`off_ab` 开机 1 秒后就测到了，−0.019 到 −0.021 秒）。
- `--empty-fps 15` 有个量测上的坑：它和 A 的 64 毫秒采集节拍（32/32/36）相等，相邻两帧间隔 64 毫秒时后一条空记录被吞掉，所以同样条件下记录帧率比 `--empty-fps 30` 低（上表最后两行和第一、二行比；另有 2 次带 `--sample-every 2` 或 `--throttle-tol 0.007` 的运行也受它影响，没有列表）。量链路用 `--empty-fps 30`。
- 这次 A→B 码率是 453–556 KB/s，1.7 节那次是 1341–1358 KB/s，同样是 raw 模式 30 帧/秒；两次的画面不同（这次是深夜的暗画面，推断 JPEG 更小），没有单独量。
- 录下的记录在 PC 的 `data/obs_smoke/smoke_e2e_*.jsonl`（`record_obs.py` 的格式，不入库）。
- **默认配置下按新判据的三次运行**（2026-12-23 01:10–01:11，X3 的 Wi-Fi 看门狗装好之后；三次都是退出码 0，按 seq 丢帧 0、解码/处理错误 0、关机后两块板子干净）。这几次 room1 里有人（第三个人一直在），room2 没有：

| 开机 | B 处理帧率 room1 / room2 | room1 记录/秒（有人的 / 没人的） | room2 记录/秒（没人的） | room1 端到端 p50 / p95 | room2 端到端 p50 / p95 | 有人的记录占比 room1 | PC→X3、PC→树莓派 各 20 次 ping |
|---|---|---|---|---|---|---|---|
| 8.2 s | 10.0 / 11.8 | 1.18（0.20 / 1.02；有人的相邻两条最近 0.099 秒；没人的间隔 1.00–1.10 秒） | 0.95（间隔 1.00–1.10 秒） | 45.6 / 51.4 ms | 28.3 / 34.8 ms | 4/24 = 16.7% | 丢包 0%、p50 4.5 ms；丢包 0%、p50 7.0 ms |
| 6.9 s | 10.3 / 12.0 | 3.53（2.07 / 1.51；最近 0.061 秒；间隔 1.00–1.10 秒） | 0.96（间隔 1.00–1.10 秒） | 50.4 / 59.2 ms | 28.4 / 31.0 ms | 41/71 = 57.7% | 丢包 0%、p50 7.0 ms；丢包 0%、p50 8.5 ms |
| 6.9 s | 10.2 / 11.9 | 9.48（7.82 / 1.71；最近 0.055 秒） | 0.95（间隔 1.00–1.10 秒） | 50.4 / 56.6 ms | 29.9 / 35.3 ms | 155/189 = 82.0% | 丢包 0%、p50 4.5 ms；丢包 0%、p50 4.0 ms |

  到 PC 的 `t_rx − t_cap` 这三次 p50 46–73 毫秒、p95 59–92 毫秒（X3 在 2.4 GHz 小区上，PC→X3 的 ping 最大 27–56 毫秒）。第三次的仪表盘状态：room1 `present`，#1 坐着、已坐 18.7 秒；room2 `empty`。A→B 码率 565–783 KB/s。
- 同一夜里默认配置下的另外几次：00:50–00:53 三次退出码 1，是真实的链路退化（X3 当时又被路由器放回 5 GHz 小区：room1 的 B 处理帧率 1.8–5.2 帧/秒、A→B 91–302 KB/s、没人的记录最大间隔 4.6–8.8 秒、room1 端到端 p95 3.6–9.3 秒，PC→X3 丢包 15–25%）；01:03、01:04 两次退出码 0；01:04:37 一次链路中断——看门狗在 01:04:20–01:04:31 重新关联（journal 里 `reason=3 locally_generated=1`），记录在窗口结束前 4.5 秒就停了、B 的 status 查询 3 秒超时，退出码 1，等 2 分钟后重跑通过。
- 判据里“有人的记录不被节流”是这样判的：相邻两条有人的记录在 B 的时钟上最近的间隔——B 在相邻两帧上都看到人时这个间隔就是一个处理间隔（上面三次是 0.055–0.099 秒）；如果至少有 3 条有人的记录而相邻两条最少也隔 1 秒（`1 / empty_fps`），就判为被节流。只有 1–2 条有人的记录时判不了（和漏检分不开），只报告。窗口开头到第一条记录、最后一条记录到窗口结尾的空当也按没人的记录的间隔算（超过 2 秒判为链路断了）。
- **交叉审核后的修正（2026-12-23 02:15–02:18，同步后都在板上实测过）：**
  - 5557 或 5558 被别的进程占着时，桥接程序原来要么永远卡在 `ctx.term()`、两个 `bpu_server` 停不掉，要么控制线程悄悄死掉而程序照常“up”。现在两个端口都在启动线程之前、在调用方线程里绑定：在板上用替身 PUB 占住端口再启动 `b_edge.bridge_main`，两种情况都是 1 秒内以退出码 1 结束（`cannot start: Address already in use`），板上没有残留的 `bpu_server` 或桥接进程。
  - `status` 的 `rooms.<room>.dropped` 原来只计 BPU 掉线时的帧，槽位里被新帧覆盖的数（`LatestSlot.dropped`）没有读；现在两者相加（design.md 3.4）。02:17 那次 20 秒运行（room1 里有人，133 条有人的记录，A→B 870 KB/s）room1 的 `dropped` 是 4、room2 是 0——之前这样的覆盖显示为 0。之前所有“B 的 dropped 0”都不说明有没有过载。
  - 板上的 `pc/activity/`（Python 3.10.12）随这次同步也更新了（`events.py` 多了 `sit.rooms`，`room.py`、`posture.py`、`motion.py` 的 `reconfigure`），`import pc.activity.events` 在板上通过。
  - `python -m pc.power on` 现在开机后留在前台守着（流水线在它自己的进程里），直到 Ctrl+C、SIGTERM 或 `--duration N` 秒，然后关机再退出；`status` 一律问两块板子（一个新进程自己没有流水线，只看本进程标志永远是 off）。

### 1.9 X3 的 Wi-Fi 为什么会被路由器断开（2026-12-23，取证）

- **当时的处理**：从 01:13 起把 X3 的 Wi-Fi 配置钉在 2.4 GHz 小区（`802-11-wireless.band bg`、`802-11-wireless.bssid` 设成该小区、`connection.autoconnect-retries 0`、省电关闭），并装了每分钟一次的看门狗 `scripts/x3_setup/wifi-guard.sh`（`scripts/x3_setup/README.md`）。看门狗每次运行往 `/var/log/wifi-link.log` 记一行（小区、信号、链路质量、收发速率、丢信标、驱动自己的省电计数），事件写 `/var/log/wifi-guard.log`。
- **钉住之后仍然被断开**：01:13–08:16 共 41 次，全部是 `CTRL-EVENT-DISCONNECTED bssid=…:ea reason=1`（不带 `locally_generated=1`），01–07 点每小时 6–9 次，相邻两次多在 620–640 秒。08:15:06 之后停了 75 分钟，09:30:16 起恢复，到 12:48 又 21 次，间隔 607–655 秒（约 10.4 分钟一次）。
- **每次断开的过程**（08:15:06 那次，wpa_supplicant 开着调试级别）：断开前 26 秒里 wpa_supplicant 和 NetworkManager 没有任何动作（没有扫描、漫游、密钥更新）。驱动上报的是 `NL80211_CMD_DISCONNECT`（`Drv Event 48`），这是全功能网卡驱动统一的上报方式，**单凭它分不清是 AP 发来了解除认证帧，还是网卡固件自己断的**；内核日志里驱动一个字都没有（这份驱动没有日志级别开关：`/proc/net/rtl8821cs/wlan0/` 下有 140 个调试项，`roam_flags`、`roam_param`、`skip_band`、`country_code`、`en_fwps`、`ps_info`、`monitor` 等，没有日志）。重新关联只要 0.2 秒（08:15:17.40 发起，17.60 连上），但 wpa_supplicant 把刚断开的小区排除 10 秒（日志 `Added BSSID … into ignore list, ignoring for 10 seconds`；因为同一个 SSID 的 5 GHz 小区它也见过，想下一步试那一个，而钉住之后去不了），所以**每次实际离线 10.7 秒**。有时重新关联会卡住（11:56:22 那次：4 秒后关联上了，但握手一直没完成），看门狗在第 15 秒重新激活配置后才连上。
- **对照**：树莓派连的是 5 GHz 小区（`…:ec`，信道 44），它的 journal 里 12 月 13 日以来没有一次被 AP 断开（仅有的几次是 `reason=3 locally_generated=1`，是它自己重启 wpa_supplicant）。两台设备在路由器上的设置相同。
- **插上 USB 网卡之后**：08:03:19–08:03:30 插入（Realtek `0bda:c832`，当时板上没有它的驱动，它不发射），X3 的板载网卡收到的 2.4 GHz 信号从 −44…−48 降到 −53…−57 dBm 并一直保持；链路质量 81–99，丢信标 0，重传 0。用户确认板子和路由器都没有挪动。
- **断开和 X3 这边做了什么无关**：调试级别下看了 08:15:06、12:38:08、12:48:20 三次，断开前 100–240 秒里 wpa_supplicant 和 NetworkManager 对 wlan0 没有一行日志（没有扫描、漫游、密钥更新）；节奏约 10.4 分钟一次，信号 −44 和 −54 dBm 时一样。08:15–09:30 的 75 分钟空档原因不明。
- **推断（没有证实）**：是路由器针对这台设备的周期性行为，最可能是频段引导——它要把双频设备赶到 5 GHz；树莓派本来就在 5 GHz 上，所以不被赶，而 X3 被钉在 2.4 GHz，赶走又回来。网卡固件自己的定时逻辑没有排除（这份驱动看不到它的日志）。**验证办法**：在路由器上关掉“双频合一 / Smart Connect / 频段引导”（或把两个频段拆成两个 SSID），看是否不再断开。空口抓包（另一块无线网卡在信道 11 上监听）能直接看到 AP 有没有发解除认证帧；树莓派在 5 GHz 上，不能用它来做这件事。
- **信号下降 10 dB 的原因也还没有证实**：推断是 USB 网卡挨着板载天线（遮挡或失谐）。验证：拔掉网卡，看信号是否回到 −44。板载网卡现在是后备（见 1.10），影响不大。

### 1.10 USB 无线网卡（2026-12-23，Realtek `0bda:c832`）

- **网卡**：Realtek `0bda:c832`（“802.11ax WLAN Adapter”，RTL8852CU 一系），接在板子的 USB 2.0 集线器上，和摄像头（UVC）是同一个集线器（480 Mbps）。
- **驱动**：内核 4.14.87 不带。用 lwfinger 维护的 [`rtw8852cu`](https://github.com/lwfinger/rtw8852cu)（2024-04-28 的 `d256c2ae`），在板上编（`make -j1 ARCH=arm64 KSRC=/lib/modules/4.14.87/build CONFIG_RTW_COUNTRY_CODE=CN modules`，最低优先级下约 20 分钟），只依赖内核自带的 cfg80211。要改两处才编得过，补丁在 `scripts/x3_setup/usb-wifi-driver.patch`（6 GHz 开关写死成开启、一条用了 `__DATE__` 的调试打印）。踩的坑：源码在 Windows 上检出后是 CRLF，拷到板上要先转回 LF，否则 `Makefile` 的变量带回车；驱动的 `make install` 在通用构建下没有定义安装路径，要手动 `install` 加 `depmod`；编译期间基线测量员在用板子，所以编译脚本在板上一出现 python 进程就把自己暂停（`SIGSTOP`），空下来再继续。
- **加载与开机**：`insmod` 后接口名是 `wlx<MAC>`（udev 的可预测命名），NetworkManager 认作 Wi-Fi 设备。模块已装进 `/lib/modules/4.14.87/kernel/drivers/net/wireless/8852cu.ko` 并 `depmod -a 4.14.87`（2 秒；原来的索引文件备份在 `/root/edge_trio_data/wifi_driver/modules.bak/`），设备的标识能解析到它，开机由 udev 自动加载。驱动没有可调的日志级别，`dmesg` 里只有关联和断开时几条 `[WARNING][BB]`。
- **这块板的 nmcli（1.36.6）的两个坑**：没有 `--wait`，也没有 `--passwd-file`；紧凑输出（`-t`）把 BSSID 里的冒号转义成 `\:`，按冒号切字段会全错位。安装脚本“自动挑小区”原来就是因此从没真正跑通过（上次是手工用 `--good-bssid` 传的），这次重写了。
- **两块网卡各自听到的路由器**（同一时刻各自扫描，dBm）：

| | 2.4 GHz 小区（信道 11） | 5 GHz 小区（信道 44） | 搜到的 AP 数 |
|---|---|---|---|
| 板载 RTL8821CS（插着 USB 网卡时） | −54 | −42 | 10 |
| USB RTL8852CU | −35 | −35 | 56（2.4 GHz 52 个、5 GHz 4 个） |

- **关联后的丢包和延迟**（两块网卡同时关联，ping 绑定到各自的接口，每处 30 发）：丢包全部为 0。

| 从 X3 发出 | 到网关 平均 / 最大 | 到树莓派 平均 / 最大 |
|---|---|---|
| USB，5 GHz | 1.4 / 3.5 ms | 7.6 / 89 ms |
| USB，2.4 GHz | 2.0 / 7.3 ms | 8.0 / 58 ms |
| 板载，2.4 GHz（同时测的两次） | 4.3–7.6 / 47–64 ms | 5.2–5.4 / 15–18 ms |

  到 PC 的 ping 两块网卡都是 100% 不通：PC 的防火墙不回 ping，不是链路问题。
- **吞吐**（PC 与 X3 之间走局域网，用 ssh 传 40 MB，各 3 轮，Mbit/s）：

| X3 用的网卡 | PC → X3 | X3 → PC |
|---|---|---|
| USB，5 GHz | 61–78 | 39–41 |
| USB，2.4 GHz | 56–67 | 34–38 |
| 板载，2.4 GHz | 41–44 | 37–39 |

  到 X3 的下行（也是树莓派视频流进 X3 的方向）快 1.5–1.8 倍。上行三者都卡在 38 左右，和网卡无关，原因没有查（推断是板上 ssh 的加密开销，或者路由器无线到有线方向的上限）。
- **稳定性**：USB 网卡在 5 GHz 上保持关联 20 分钟（09:08–09:28），每秒一次 ping 共 1191 次，丢失 0，信号一直 −34 dBm。13:00 起它一直是主链路。
- **配置**（`bash scripts/x3_setup/install.sh --usb-wifi`，说明在 `scripts/x3_setup/README.md`）：两个连接同时保持关联。`usb-wifi`（钉在 5 GHz 小区，开机自动连接，路由度量 50）跑流量；板载网卡原来的配置（`CON`，2.4 GHz，度量 600）做后备。内核自动用度量小的那条默认路由，所以 USB 网卡一掉线流量立刻改走板载，不靠脚本。看门狗改成对两块网卡各自检查（ping 绑定各自的接口），**所有**网卡都没关联满 7 分钟才重启；USB 网卡“关联着但不通”到第 15 分钟就把它的度量改成 700，让板载接管。每个 nmcli 调用限时 30 秒。`tests/test_wifi_guard.py` 用替身命令把脚本的各条分支跑了一遍（17 项）；写的过程中它抓到三个真 bug：降级逻辑挂在一个不在重连时刻表上的分钟数上、函数里的全局变量覆盖了主流程的配置名、以及“连续 5 分钟丢包”的计数被 2 分钟限流挡住。
- **切换之后**：Tailscale 在两三分钟内自己把两个方向都挪到了新地址（路由器按新 MAC 另分配的一个）。仓库里所有流量都走 Tailscale 地址，`x3_host_lan` 没有任何代码使用，它仍是板载网卡的地址。X3 到 PC 的方向 Tailscale 用的是 PC 在另一个网段上的地址，经上一级路由转发，一直如此，不影响。
- **演练**（13:02–13:07，真机）：
  - 手动停掉 `usb-wifi`：默认路由同一秒改走板载，网关一直可达；看门狗 32 秒后重新激活它，约 1 分钟后流量回到 USB 网卡。
  - 断开板载网卡：流量没有动；看门狗 47 秒后把它拉回来。
  - 期间从 PC 每秒 ping 一次 X3 的 Tailscale 地址：280 发 280 收，最慢一次 1147 毫秒（路由切换的那一下）。
- **重启实测**（13:17）：重启后 48 秒能经 Tailscale 连上；时钟正常，驱动由 udev 自动加载，两块网卡各自自动关联，默认路由走 USB 网卡，看门狗开机 90 秒后第一次运行正常。wpa_supplicant 的日志级别也随重启回到了默认值。
- **发进板子的流量走哪块网卡，由发送方的 Tailscale 自己挑**，板子管不着。实测：重启后 PC 和树莓派都又选了板载网卡的地址；各自持续 ping X3 16 分钟（PC 960 发、树莓派 200 发）都是 0 丢失，中间板载网卡 13:28:17 被踢了一次——每次被踢，发送方都会重新挑地址，所以有没有中断取决于当时挑的是哪个。为此看门狗在 USB 网卡连续健康 3 分钟后，用防火墙规则挡掉板载网卡上的 Tailscale 端口（UDP 41641，IPv4、IPv6 各一条），发送方探测不通就改用 USB 网卡的地址；USB 网卡一不健康就撤掉规则。规则不跨重启保存。装上之后 PC 和树莓派到 X3 的路径都变成了 USB 网卡的地址；随后两边各持续 ping 13 分钟（PC 780 发、树莓派 390 发），跨过板载网卡 14:01:11 的一次被踢，都是 0 丢失。USB 网卡自 13:17 重启到 14:07 没有断开过。
- **这块板子的防火墙规则在旧式 iptables 表里**：默认的 `iptables`（nf_tables 后端）插不进规则，报 `RULE_INSERT failed (No such file or directory): rule in chain INPUT`，退出码 4，同时提示 “iptables-legacy tables present”。`iptables-legacy`、`ip6tables-legacy` 才是生效的那套，看门狗据此自动选用。第一版规则就是因为这个“每分钟都记已建、实际一条没有”，是核对规则表时发现的。
- **看门狗停用**（2026-12-24 08:32，用户的要求：Wi-Fi 已经稳定，看门狗看着没用了）：`systemctl disable --now wifi-guard.timer`。停之前把日志和系统日志对了一遍（12-23 21:00 到 12-24 08:40，11.6 小时）：板载网卡被路由器断开 72 次（平均 9.8 分钟一次，每小时 4 到 7 次），wpa_supplicant 自己连回来的时间中位数 5 秒、最长 24 秒；其中 12 次连回来之后 NetworkManager 没有把配置重新激活，是看门狗拉回来的。“USB 网卡不健康”判了 19 次，每一次都在板载网卡被断开之后 45 到 160 秒（中位数 74 秒），约 3 分半后自己恢复；USB 网卡一次也没有断开。所以这一夜里看门狗日志上的每一行都是板载网卡引起的，USB 网卡本身没有问题。停用后没动的：两个连接和它们的路由度量（USB 50、板载 600，出站流量的回退不依赖看门狗），以及它最后建的两条入站规则（IPv4、IPv6 各一条，重启即消失）。停用后没了的：开机后没有人再建那两条规则（上一次重启后发进板子的流量就又选了板载网卡的地址，见上一条）；板载网卡被断开、配置没有被重新激活的时候没有人再拉；全部掉线时没有人再重启。收尾的办法见下一条和 `scripts/x3_setup/README.md`“只用 USB 网卡”。
- **只用 USB 网卡**（2026-12-24 09:00，用户选的）：板载网卡的配置改成不自动连接并断开（`nmcli connection modify <板载连接名> connection.autoconnect no`、`nmcli connection down <板载连接名>`，配置留着），看门狗留下的两条入站规则删掉。之后板子上只剩 `usb-wifi` 一条连接：开机自动连接、重试不限次数。**重启实测**（09:02:22）：开机第 9 秒驱动加载，第 13.8 秒 NetworkManager 自动激活 `usb-wifi`，第 15.4 秒关联并拿到地址，第 17.6 秒时钟拨准，第 21.8 秒 Tailscale 登录，第 23 秒和 PC 建立直连（第 86 秒落到 PC 的局域网地址上）；板载网卡保持断开，看门狗没有启动，规则没有回来。PC 这边第一次 ssh 进去是第 219 秒，那是等待脚本的问题（这个环境里的 `grep` 在循环里判断 ping 的回复时一直返回没匹配），不是板子慢。**网线兜底**：这块板子网口上厂商的配置 `netplan-eth0` 是固定地址（192.168.127 网段的 .10，厂商镜像的默认值，电脑直连用的），插到路由器上拿不到局域网地址；所以另加了 `eth0-dhcp`（自动获取地址，自动连接，优先级 10 高于厂商那个，重试不限次数，路由度量 20；厂商那个保留着）。USB 网卡出问题时：网线接到路由器上，一两分钟后经 Tailscale（地址不变）或局域网地址 ssh 进去，`nmcli connection up <板载连接名>` 就能把板载网卡连回来。这一条只核对到了配置，没有真的插过网线。

## 2. 树莓派 5（端侧 A，房间 1）

| 项目 | 事实 | 来源 |
|---|---|---|
| 板型 | Pi 5 Model B（4 GB），Ubuntu 24.04，Python 3.12，内核 6.8 | 实测 |
| 网络 | 只有 Wi-Fi（wlan0）；和 PC、X3 同一网段；三台都在同一个 Tailscale 网络里，局域网内直连。地址见 `config.local.json` | 实测 |
| 摄像头 | USB 全局快门相机（`32e4:0234`），`/dev/video0`，MJPG，720p@30 稳定；必须显式设 FOURCC=MJPG。和 X3 的相机一样，`CAP_PROP_BUFFERSIZE=1` 会把帧率砍半：1280×720 MJPG 实测 15.6 帧/秒（原始）/15.0（转换后），驱动默认或 2 个缓冲时 30.0（2026-12-22 实测；`a_edge/sources.py` 沿用上一版的这一行已在当天去掉）。MJPG 1280×720 原始帧约 113 KB | 实测 |
| Python 环境 | 上一版项目留下的虚拟环境（路径见 `config.local.json` 的 `pi_python`）里已有 opencv 5.1、pyzmq 27.3、numpy 2.5、ai-edge-litert，本项目的端侧代码可以直接用这个解释器跑 | 实测 |
| 时钟 | 系统显示已同步，但和 PC 相差约 0.8 秒；偏移永远现测，不要假设。2026-12-22 21:23–21:50 桥接程序测得树莓派 − X3 是 +0.008 到 +0.013 秒（三次启动各一个值，一次启动内每 60 秒重测不变），同一次 PC 上 `scripts/b_ctl.py ping` 测得 X3 − PC 是 −1.16 秒（往返 46 毫秒） | 实测 |
| 端侧每帧耗时 | raw 5.9 ms，event 12.2 ms，cascade 23.6 ms（检测 19 ms），privacy 29.4 ms。2026-12-22：raw 模式 1280×720 → 960 宽 q75，30.0 帧/秒、1337 KB/s，a_proc 5.5–6.2 ms；cascade 加一个 `--zone`、人在座时每帧都发，a_proc 24.4 ms | 上一版实测 / 实测 |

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
| 2026-12-22 | X3：跑过厂商的 ROS 节点做参照（`hobot_image_publisher`、`hobot_codec`、`mono2d_body_detection`，都是板上已有的包，用完已停），产物 `b_edge/selftest_data/vendor_ref.jsonl`。同一天用户给板子断电、把它挪到另一个房间（14:09–14:18 之间重启），之后又挪了一次，现在的位置信号很好（−42 dBm）。重启后板子的时钟先回到 2025-06-04：这块板子没有断电续航的时钟，每次上电都这样，已经用开机对时服务解决（见下一行）。第一次挪到的位置 Wi-Fi 很差（−81 dBm，ping 丢包 25%，ssh 频繁超时），期间 `config.local.json` 的 `x3_host` 改成了 Tailscale 地址。 |
| 2026-12-22 | X3：加了开机对时服务 `boot-time-sync.service`（`/usr/local/sbin/boot_time_sync.py`：向 ntp.aliyun.com、ntp.tencent.com、ntp.ubuntu.com 做一次 SNTP，这三个是从板上测过能应答的服务器，然后拨动时钟；拨不准每 3 秒重试，约两分钟）。`tailscaled.service` 加了 drop-in（`/etc/systemd/system/tailscaled.service.d/10-wait-for-clock.conf`）：排在对时之后启动，启动前先等时钟合理（最多 150 秒）。`/etc/ntp.conf` 加了阿里云和腾讯两个 server（备份在 `ntp.conf.bak-20261222`）。实测一次真实的断电重启：上电后第 17 秒时钟拨准，第 25 秒 Tailscale 进入运行状态。另外 `/root/edge_trio/data/room_scale/` 下放了一组不入库的书桌样本（6 帧和 GPU 参照）。 |
| 2026-12-22 | X3：`scripts/deploy_x3.sh --no-build` 同步了第二批的 `common/`、`b_edge/`、`scripts/x3_probe/`；21:23–21:50 跑了四次 `b_edge/bridge_main.py`（带两个 `bpu_server` 子进程）和几个相机、到达间隔的探测脚本，用完都停了，端口 5555–5558 空闲。为了量帧到达间隔，`iw dev wlan0 set power_save off` 关过两次各约 12 秒，量完立即 `set power_save on` 恢复。`/tmp` 下的日志和探测脚本已删。没有装包，没有改系统配置。 |
| 2026-12-22 | 树莓派：`scripts/deploy_pi.sh` 新建了 `~/edge_trio`（`pi_dir`），同步了 `a_edge/`、`common/`、`models/detect.tflite`；推流用 `pi_python` 指向的现成解释器，没有装包。跑过 raw 推流、cascade 加区域的推流和两个探测脚本（相机缓冲数、分区检测），用完都停了，端口 5555–5556 空闲；两条没关掉的 ssh 会话按 pid 杀了；`edge.pid`、`edge.log` 和 `/tmp` 下的探测脚本已删。`/tmp` 里原有的 `stop_pi_memoryarena.sh`、`verify_pi_stopped.sh` 不是这个项目的，没动。 |
| 2026-12-22–23 | 两块板子（集成批次）：`deploy_pi.sh` 同步了 `a_edge/`、`common/`；`deploy_x3.sh` 同步并重新编译了 `bpu_server`（23:40，脚本最后一次 ssh 超时，文件已核对）。用替身进程 `sleep 31` 在两块板子的 `/tmp/edge_trio_launch_test` 下验证了后台启动的写法（目录已删）。`scripts/smoke_e2e.py` 跑了 22 次（1.8 节），每次 A 的推流和 B 的桥接各起、停一次；结束时两块板子上没有本项目的进程，端口 5555–5558 空闲，`edge.log`、`bridge.log`、两个 pid 文件已删（最后一次 02:18 核对）。02:15 用 `deploy_x3.sh --no-build` 同步了交叉审核修正后的 `b_edge/bridge_main.py` 和 `pc/activity/`，之后在板上各启动了一次 5557、5558 被占的桥接程序（各 1 秒退出，无残留）和一次冒烟测试。X3 上为量丢包把 Wi-Fi 省电关过两次各约 1 分钟（量完都恢复成开），做了一次 `iw dev wlan0 scan`。没有装包，没有改系统配置；X3 的 Wi-Fi 小区切换是路由器自己做的，没有动它。 |
| 2026-12-23 | X3：`bash scripts/x3_setup/install.sh`（从仓库运行）重装并整理了开机自恢复的一整套：`boot-time-sync.service`（把 `StartLimitIntervalSec=0` 从 `[Service]` 挪到了它该在的 `[Unit]`，系统此前一直在忽略这一行）、tailscaled 的 drop-in、`/etc/ntp.conf` 的两个 server；新增 Wi-Fi 看门狗 `wifi-guard.sh`、`wifi-guard.service`、`wifi-guard.timer`（每分钟一次）和它的站点配置 `/etc/default/wifi-guard`（连接名、优先小区的 BSSID、网关，安装脚本在板上探测出来）。板载网卡的连接配置被改成：`802-11-wireless.band bg`、`802-11-wireless.bssid` 指向 2.4 GHz 小区、`connection.autoconnect-retries 0`、`802-11-wireless.powersave disable`。起因：00:42 路由器把板子从 2.4 GHz 小区踢回 5 GHz 小区（信号 −52 dBm，链路质量 74），对 PC 丢包 20%、对树莓派 50%，冒烟测试过不了。看门狗第一次运行（00:57）8 秒内把板子带回 2.4 GHz 小区；之后 PC 到 X3 的 ping 60 发 60 收，X3 到网关 50 发 50 收，树莓派到 X3 的 TCP 吞吐 5.84 MB/s。两块板子互相 ping 仍有 5–10% 的小包丢包，桥接程序在跑、链路有负载时 PC 到 X3 还会到 35%，原因没有查清。看门狗的日志在 `/var/log/wifi-guard.log`。 |
| 2026-12-23 | X3（基线测量）：`deploy_x3.sh --no-build` 同步了 `common/`、`b_edge/`、`pc/activity/`、`scripts/x3_probe/`。`data/selftest_clips/`（`room1_full`、`room2_full`、`room1_zone` 三组静帧，各 1800 帧和 `manifest.json`、`gpu_ref.jsonl`、`set.json`，共约 400 MB）和 `data/selftest_clips/run_all.sh` 留在板上，不入库，下次自检不用再传；`b_edge/selftest_out_room1_full/`、`selftest_out_room1_zone/`、`selftest_out_room2_full/` 各留 `gates.json`、`bpu_results.jsonl`、`kps19_overlays.json`（渲染图约 1.2 GB 已删）。自检跑了三遍（`--repeats 30 --no-ssd`，258、481、528 秒），回放 `desk_walk` 时桥接程序起、停一次（`--no-room2`，A 的位置是 PC）。08:45 核对：板上没有本项目的进程，端口 5557、5558 空闲，`/tmp` 下本次的日志已删；`bridge.log` 被这次运行覆盖。没有装包，没有改系统配置，没有动 Wi-Fi。树莓派没有碰。 |
| 2026-12-23 | X3：为取证把 wpa_supplicant 的日志级别临时调到 DEBUG（`wpa_cli -i wlan0 log_level DEBUG`），13:17 重启后回到默认的 INFO |
| 2026-12-23 | X3：装了 USB 无线网卡的驱动（Realtek `0bda:c832`，RTL8852CU）。lwfinger 的 `rtw8852cu`（`d256c2ae`）在板上编出 `8852cu.ko`，装进 `/lib/modules/4.14.87/kernel/drivers/net/wireless/` 并 `depmod -a`（原索引文件备份在 `/root/edge_trio_data/wifi_driver/modules.bak/`；源码在 `/root/edge_trio_data/wifi_driver/rtw8852cu`；两处改动的补丁在仓库 `scripts/x3_setup/usb-wifi-driver.patch`）。接口名是 `wlx…`，开机由 udev 自动加载（13:17 重启实测） |
| 2026-12-23 | X3：`bash scripts/x3_setup/install.sh --usb-wifi` 重装了看门狗（两块网卡各自检查，全部掉线才重启，每个 nmcli 调用限时 30 秒），新建连接 `usb-wifi`（USB 网卡，钉在 5 GHz 小区，路由度量 50，开机自动连接），板载网卡原来的配置改成度量 600、关省电，作后备；`/etc/default/wifi-guard` 多了 `IF2`、`CON2`、`GOOD2`、`BAND2`。旧版脚本和配置备份在 `/root/edge_trio_data/wifi-guard.bak/`，测试用的临时连接已删。见 1.10 |
| 2026-12-23 | X3：看门狗加了入站规则——USB 网卡连续健康 3 分钟后，用 `iptables-legacy` 挡掉板载网卡上的 Tailscale 端口（UDP 41641，IPv4 和 IPv6），让发进板子的流量改走 USB 网卡；不跨重启保存。板子重启实测 48 秒回到网络 |
| 2026-12-24 | X3：按用户的要求停用并取消开机启动 Wi-Fi 看门狗（`systemctl disable --now wifi-guard.timer`）；两个连接和它留下的入站规则没动（规则不跨重启）。停用前核对了它一夜的日志：板载网卡被断开 72 次，“USB 网卡不健康”19 次且每一次都在板载网卡被断开之后 45 到 160 秒，USB 网卡没有断开过。同一天清掉了驱动源码目录里的编译中间文件（200 MB 降到 37 MB），编好的模块另存为 `/root/edge_trio_data/wifi_driver/8852cu.ko`。见 1.10 |
| 2026-12-24 | X3：板载网卡的连接改成不自动连接并断开，只用 USB 网卡（配置留着）；删掉看门狗留下的入站规则；网口加了自动获取地址的配置 `eth0-dhcp`（厂商默认的 `netplan-eth0` 是一个固定地址（192.168.127 网段），插到路由器上不通）。重启实测：第 15 秒 USB 网卡拿到地址，第 23 秒 Tailscale 上线，板载网卡保持断开。见 1.10 |
