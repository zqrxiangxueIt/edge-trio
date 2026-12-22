# X3 探测脚本

2026-12-21 在 RDK X3 上用来摸清硬件和推理接口的脚本。都只读，不改板子上的任何东西。
通过管道喂给板子：`ssh -i <key> root@<x3> 'python3 -u -' < 脚本.py`。结论见 `../../docs/board-notes.md`。

| 脚本 | 做什么 |
|---|---|
| `bpu_one.py` | 对一个板载模型跑 10 次 `forward`，报告延迟；`MODEL` 环境变量给模型路径 |
| `bpu_bench3.py` | 对一批板载模型测加载时间、预处理和推理延迟，打印输出张量 |
| `bpu_variant.py` | 四种输入缓冲区形状的对比（`VARIANT` 1–4，`MODEL` 为 `ssd`、`y8`、`kps`） |
| `ssd_stride.py` | NV12 行跨度 300 / 304 / 320 对 SSD 结果的影响；**304 是对的**，这里有可用的 SSD 解码 |
| `ssd_layout.py` | SSD 输出布局的逐种假设检验 |
| `hwjpeg.py` | 硬件 JPEG 解码接口的尝试 |
| `smoke_kps.cpp` | 人体关键点模型走 libdnn C 接口的第一步冒烟（design.md 4.5，2026-12-22）：打印张量属性、对一份 NV12 文件连跑 N 次、打印输出的头几个数值。`b_edge/bpu_server/build.sh` 会把它编到 `b_edge/bpu_server/smoke_kps`；要单独编也可以：`g++ -O2 -std=c++17 -o /tmp/smoke_kps scripts/x3_probe/smoke_kps.cpp -L/usr/lib/hbbpu -ldnn -lpthread -ldl -lrt` |
| `decode_check.py` | 4.7 的“解码自洽”单独跑一帧：`bpu_server` 进程内解码对 Python 解码。有人且差 ≤ 0.5 px 退出码 0；没检出人就 nothing 比较，退出码 1 |
| `supervisor_check.py` | `bpu.py` 的进程管理和 `bpu_server` 的协议在板上过一遍（36 项）：拒绝的 INFER 也吃掉 payload、流不错位，畸形的 INFER 行回错并退出 1；拉起、崩了重拉、重拉失败一直重试、`start()` 失败后还能再起、LOAD/INFER 不应答时按超时杀掉、残留进程检查、收尾、桥接进程硬退出时子进程跟着退出。用一个 Python 替身程序模拟不该出问题的子进程 |
| `vendor_body_kps.py` | 跑厂商的 `mono2d_body_detection` 节点（9 输出模型、厂商的解析器）把自检的每一帧过一遍，录成 `b_edge/selftest_data/vendor_ref.jsonl`，给自检的“解码对厂商”用。自己 source TROS 环境、起 ROS 节点、收尾；25 帧约 4 分钟，占 BPU，不要和 `bpu_server` 同时跑。坑见 `board-notes.md` 1.6 |

2026-12-21 的几个 `.py` 都只读；中间四个会在板上起进程（用 BPU），跑完自己收尾；最后两个要占相机。

2026-12-22 补的两个相机探测脚本：

| 脚本 | 做什么 |
|---|---|
| `camera_raw.py` | 本机相机能不能用 `CAP_PROP_CONVERT_RGB=0` 直接读出 MJPEG 字节，以及原始读和转换读各自的帧率。结论：能，字节以 FFD8 开头 FFD9 结尾，960×540 平均 24.3 KB/帧；只占相机，不改板子 |
| `camera_bufsize.py` | 帧率对 `CAP_PROP_BUFFERSIZE` 的对比：设 1 时 18.3 帧/秒（原始）、15.1（转换），驱动默认或 2 时 30.1。结论写在 `board-notes.md` 1 的摄像头一行；只占相机 |

BPU 自检是 `b_edge/selftest_bpu.py`（不在本目录）：退出码 0 = 它负责的 7 条门槛全评了且全过，1 = 有不过的，3 = 没有不过的，但有评不了的（不算通过），2 = 跑不起来。2026-12-22 在现有素材上是 3：25 张静帧那组 3 条过、4 条评不了，书桌 6 帧那组 2 条过、5 条评不了，原因写在各自的门禁记录 `gates.json` 里（2026-12-22 起写的记录第一项是退出码；之前的两份没有这一项，按“有 NOT RUN 就是 3”读）。`--results <bpu_results.jsonl>` 在 PC 上从录下的结果复算不需要 BPU 的门禁，写成 `gates_offline.json`，退出码永远记 3。
