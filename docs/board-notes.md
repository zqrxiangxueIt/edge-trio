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

- 板上有两份：`/opt/tros/humble/lib/dnn_benchmark_example/config/X3/multitask_body_kps_960x544.hbm`（3 个输出）和 `/opt/tros/humble/lib/mono2d_body_detection/config/multitask_body_head_face_hand_kps_960x544.hbm`（9 个输出）。输入 1×3×544×960 NV12，输出人体框 + 17 个 COCO 关键点，最多 30 人。
- 3 输出版本的张量（实测读取形状）：
  - `(1,1,31,5)` int16 和 `(1,1,31,6)` float32：已解码的人体框列表。前 4 字节是总字节数，后面最多 30 条记录，每条是 {left, top, right, bottom, score, class}，坐标是 960×544 输入图上的像素值。
  - `(30,16,16,57)` int32：每个人体框一张 16×16 的热图，57 = 19 个（关键点得分、x 偏移、y 偏移）。关键点的量化参数在张量属性的 `shift` 数据里。
- 解码算法的官方实现在 `dnn_node/src/output_parser/detection/fasterrcnn_output_parser.cpp`（GitHub `D-Robotics/hobot_dnn`，标签 `tros_2.5.4`，就是板子上这版）。头文件在板上：`/opt/tros/humble/include/dnn_node/util/output_parser/detection/fasterrcnn_output_parser.h`。要点：对每个关键点在 16×16 上取得分最大的格子；得分和偏移按 shift 还原成浮点（`int / 2^shift`）；`x = (col + dx·0.1·16 + 0.5) / (16 / 框宽) + 框左边界`，y 同理；得分过 sigmoid。细节以源码为准。
- 厂商基准程序 `dnn_benchmark_example`（C++）跑这个模型正常，按日志时间戳一轮约 30 ms（含前后处理），在两个核之间交替调度。官方文档（查阅）给 9 输出版本的纯推理是约 75 fps。
- 用 C 接口自己调用的最小范例和链接参数（查阅，D-Robotics 文档）：头文件 `/usr/include/dnn/hb_dnn.h`、`/usr/include/hb_mem_mgr.h`；库 `/usr/lib/hbbpu/libdnn.so`；链接 `-L/usr/lib/hbbpu -ldnn -lpthread -ldl -lrt`。流程是 `hbDNNInitializeFromFiles` → `hbDNNGetModelHandle` → `hbDNNGetInputTensorProperties` → `hbSysAllocCachedMem` 分配输入输出 → `hbDNNInfer` → `hbDNNWaitTaskDone` → `hbSysFlushMem(HB_SYS_MEM_CACHE_INVALIDATE)` 读结果 → `hbDNNReleaseTask` / `hbDNNRelease`。`hbDNNInferCtrlParam` 里可以指定 `bpu_core`，这是把两个房间分到两个核的途径（Python 绑定没有这个选项）。

### 1.3 SSD（可以用 Python 绑定）

- `ssd_mobilenetv1_300x300_nv12.bin` 是 VOC 20 类（加背景共 21 类）： aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor。室内能用上的是 person、chair、sofa、pottedplant、tvmonitor、bottle。
- 输出是 6 对 float32 张量，特征图依次 19×19、10×10、5×5、3×3、2×2、1×1。每对里第一个是框（每像素 `A×4` 个值，是先验框上的编码偏移，方差 0.1/0.1/0.2/0.2），第二个是得分（每像素 `A×21` 个值，**是 softmax 之前的 logit**，第 0 通道是背景）。19×19 上每像素 3 个先验框，其余 6 个，共 1917 个。
- 先验框：步长 {15, 30, 60, 100, 150, 300}，最小边 {60, 105, 150, 195, 240, 285}，最大边 {−, 150, 195, 240, 285, 300}，宽高比 {1, 2, 1/2}（第一个特征图）和 {1, 2, 1/2, 3, 1/3}（其余）。解码后是 300×300 输入图上的像素坐标。
- 可运行的解码在 `scripts/x3_probe/ssd_stride.py`。

### 1.4 CPU 开销（A53，OpenCV 单线程，实测）

| 操作 | 640 宽 | 960 宽 | 1280×720 |
|---|---|---|---|
| JPEG 解码 | 4.2 ms | 9.0 ms | 19.9 ms |
| JPEG 编码（质量 75） | 5.0 ms | 10.8 ms | 19.0 ms |

板子上有硬件编解码的 Python 接口 `hobot_vio.libsrcampy`（`Encoder`、`Decoder`），但只验证了按文件解码这一次调用能返回 NV12 数据；按帧喂入的用法没试通（对同一个文件重复 `decode()` 会阻塞）。官方数字（查阅）：1080p JPEG 硬件解码约 4.4 ms、编码约 4.7 ms。

### 1.5 链路（实测）

- PC → X3 TCP 吞吐 9.1 MB/s；树莓派 → X3 10.5 MB/s（两边都在 Wi-Fi 上）。
- 树莓派 ↔ X3 ping：最小 1.4 ms，平均 13 ms，最大 90 ms，20 个包无丢失。
- 板子能直连 pypi.org 和 pkgs.tailscale.com。

### 1.6 操作要点

- 登录用专用密钥：`ssh -i <x3_key> -o IdentitiesOnly=yes root@<x3_host>`。`x3_key` 等取自 `config.local.json`。
- 通过管道把脚本喂给板子上的 `python3 -`（`ssh ... 'python3 -u -' < script.py`）。命令行里塞很长的 heredoc 会被截断。
- `pkill -f` 的模式会匹配到发起命令的 shell 自己（命令行里含有同样的字符串），要用方括号写法，例如 `pkill -f 'bridge[.]py'`；先 kill 再启动要分成两次 ssh。
- `/etc/default` 是目录，不是文件；`tailscaled` 的端口配置在文件 `/etc/default/tailscaled`。
- `hrut_ina226` 在这块板上读不到（没有这颗芯片），测不了整板功耗。
- 摄像头、BPU、ZMQ 端口 5555–5558 是共享资源，同一时间只能有一个程序在用。用完把自己的进程清理干净。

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
- 本机走 Clash 代理 `http://127.0.0.1:7890`：pip 可用；`raw.githubusercontent.com` 和 jsdelivr 不稳定，读 GitHub 文件用网页地址。
- Git Bash 的坑：`~/.ssh/id_rsa` 解析到错的密钥，ssh 一律显式带 `-i`；`origin/main:path` 这类参数会被路径转换改写，要设 `MSYS_NO_PATHCONV=1`；命令里出现反引号会整条失败；`timeout -s INT` 送不到 Windows 的 Python。
- pytest 的 `tmp_path` 在本机不可写（默认基目录在 `C:\temp`），测试里用 `tempfile.TemporaryDirectory()`。

## 4. 板子现状（有改动就追加）

| 日期 | 改动 |
|---|---|
| 2026-12-21 | X3：为 PC 生成的专用密钥写入 `/root/.ssh/authorized_keys`；`pip3 install pyzmq`（27.3.0）；安装 Tailscale 1.106.6 静态版到 `/usr/sbin`，`tailscaled.service` 已启用并运行，`/etc/default/tailscaled` 设了端口 41641；发起 `tailscale up --hostname=rdk-x3 --accept-dns=false`。 |
| 2026-12-22 | X3：用户完成授权，设备以 `rdk-x3` 加入 Tailscale 网络，与 PC 在局域网内直连。root 密码按用户的决定保持出厂默认，暂不修改。 |
