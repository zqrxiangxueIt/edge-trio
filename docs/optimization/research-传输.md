# 调研原始结果：传输

> 2026-12-23 调研（方向：传输）交回的原始结果，由汇总员转成 Markdown 存档，供以后查。
> 文字照录，没有改动，只把 JSON 的字段名换成小标题。汇总、排序和调研员之间的分歧见 [`docs/optimization-plan.md`](../optimization-plan.md)。
>
> 依据等级照抄调研员的标注：`measured` 写作“本项目实测”，`literature` 写作“公开资料”，`estimate` 写作“估算”。
> 标“本项目实测”的数字里，哪些是在板子上量的、哪些是 PC 上对已录数据的离线复算或模拟，以每条的“预期收益”“出处”里写的为准；调研员自己标成“估算”“推断”“没测”的地方也照录。

## 结论

A→B 现在发的 30 帧/秒里有一半是 B 按设计不处理的：A 端抽到 15 帧/秒就把约 1340 KB/s 减半而不动精度，这是性价比最高的一项；回放里 13.6 对 15.0 帧/秒的差，本次用已有数据查明是 A 的采集时间戳抖动（标准差 4.55 ms）撞上 7 ms 的节流容差，不是链路，容差放到 15 ms 就回到约 15.0。B→PC 只有关键点，实测每条 660 B、任意 10 秒窗口最高 9 KB/s，不需要优化，只需更正 design.md 的量级，并用“任务导向的语义通信 / 边缘推理只上传结果”来表述。逐帧 JPEG 加 TCP 目前比 H.264 或 UDP/QUIC 更适合这套硬件（树莓派 5 没有硬件编码器、X3 的按帧解码没通、码率不是瓶颈），排队上界和闭环码率控制放在丢包注入实验和 Wi-Fi 改动落地之后。本次没有访问设备、没有跑测试套件、没有改任何文件；新数字都来自对 data/e2e_replay/desk_walk_20261223_083244 已有数据的只读统计、在 PC 上用项目自己的 due() 离线重放，以及对公开资料的核对；回放里 A 是 PC 不是树莓派，凡是涉及树莓派线上行为的结论都标成推断。

## 建议（7 条，按调研员给的顺序）

### 建议 1：A 端抽帧：raw 推流加 --sample-every 2，A→B 只发 B 会处理的 15 帧/秒

**预期收益**：实测数字上的算术：A→B 码率减半。白天画面从约 1340 KB/s 降到约 670 KB/s——1340 是回放里 B 的 status 实测（rx 1334–1359 KB/s、30 帧/秒，docs/benchmarks.md 第 7 节，和 docs/board-notes.md 1.7 的 1341–1358 一致）；每帧 44.6 KB 是本次在 PC 上对 desk_walk 每 10 帧取 1（900 帧）按 A 的预处理（960 宽、q75）编码量出的中位数，×15 = 670 KB/s；深夜画面 453–556 KB/s（board-notes 1.8）对应 227–278 KB/s。B 处理的帧数不变：status 的处理帧率只有 13.2–14.2，另外一半本来就按节流跳过。附带两点是推断：B 的 dropped（300 秒累计 205，status 序列里稳定的每秒约 0.7 次）按机制只能来自“工作线程忙着时先后落进槽位的两帧”，被覆盖的是刚处理那帧的下一帧（离上一帧 32–36 ms，不到 59.67 ms 的门槛，本来就不处理），所以这个计数现在不代表丢了有用的帧，抽帧后才会成为干净的过载信号；A 每秒少编 15 张 JPEG（board-notes 1.7：raw 每帧 5.5–6.2 ms，估算省约 9% 一个核）。对丢包率和时延尾的改善是估算，没有测。

**依据等级**：本项目实测（调研员标注：measured）

**出处**：b_edge/bridge_main.py:190–205（due）、:637–644（工作线程按 target_fps 跳帧）；a_edge/preprocess.py:36–63（RawPreprocessor，sample_every 已有）；pc/power.py:99（A_START_ARGS，现在不带 --sample-every）；docs/board-notes.md 1.7（1341–1358 KB/s）、1.8 的表（--sample-every 2 时 272–292 KB/s，room1 处理帧率 14.0）；docs/benchmarks.md 第 7 节（status 13.2–14.2 帧/秒、dropped 205）；本次对 obs.jsonl、status.jsonl 的只读统计和对 desk_walk 的编码量测。

**成本**：S

**风险**：B 少了“30 帧里挑最新”的余地：单帧处理超过 66 ms 时（基线 p95 42 ms、最大 74 ms）下一帧会在槽位里多等几毫秒，端到端 p99 可能高 0–10 ms（估算）。board-notes 1.8 的对照行是按 A 的帧率标注的，回放和冒烟的数字要重新对一遍。退路：A_START_ARGS 去掉这个参数即回到 30 帧/秒。

**怎么验证**：同一画面下跑两次 scripts/smoke_e2e.py（A 30 帧/秒对 A 15 帧/秒），比 B status 的 rx_kb_per_s（应从约 1340 降到 670 附近）、room1 的 fps（应不变，或随建议 2 升到 15）、room1 端到端 p50/p95（应不变）、dropped（应接近 0），以及同时段 PC→X3、PC→树莓派各 20 次 ping 的丢包（负载下曾到 35%，看是否下降）。再用 scripts/replay_e2e.py 跑 desk_walk，scripts/replay_timeline.py 给出的标签段应与基线逐段一致。

### 建议 2：节流判据对采集时间戳抖动做稳：容差 7 → 15 ms；回放改用录像的内核时间戳作 ts_capture

**预期收益**：room1 的处理帧率从 13.6 回到约 15.0 帧/秒（+10% 的记录）。本次用项目自己的 b_edge.bridge_main.due() 在 desk_walk 的 9000 个采集时刻上离线重放，加标准差 4.55 ms 的白噪声（就是回放里量到的 A 时间戳抖动）得 13.79 帧/秒，和实测的 13.6–13.8 一致；容差 10/15/20 ms 分别得 14.46/14.92/15.15 帧/秒，容差 25–30 ms 会把 1 帧间隔的帧也放进来（15.8–17.3 帧/秒）。原因是实测的：相邻两条有人记录的 a_seq 间隔为 2 的 1887 次、为 3 的 481 次；跳帧不是因为工作线程忙（跳帧组和不跳帧组前一帧的 slack+total 中位数都是约 55 ms，p90 约 70 ms），而是 a→a+2 的时间差被 A 的定节奏抖动压到 59.67 ms 以下——跳帧组 err(b)−err(a) 的中位数是 −5.0/−5.3 ms，不跳组是 +2.0/0.0 ms；A 的抖动（对回录像时间轴）标准差 4.55 ms、范围 −10.9…+14.1 ms、lag-1 自相关 0.16。线上树莓派的 ts_capture 是读帧后取 time.time()，抖动没有量过；board-notes 1.8 里同一容差下 room1 是 13.8（A 30 帧）/14.0（A 15 帧）而 room2 是 15.0，推断是同一种症状，但没有证实。

**依据等级**：本项目实测（调研员标注：measured）

**出处**：b_edge/bridge_main.py:83（THROTTLE_TOL_S）、:190–205（due）、:637–644；a_edge/sources.py:107–111（回放：读帧后 time.time()）、:184–190（相机同样）；tests/test_b_edge_bridge.py:90–118；docs/benchmarks.md 第 7、8、10 节；docs/board-notes.md 1.7、1.8；本次对 obs.jsonl 和 data/clips/room1/desk_walk.ts 的只读分析与离线重放。

**成本**：S

**风险**：容差放到 25 ms 以上在同样抖动下会误收 1 帧间隔的帧，所以停在 15 ms。tests/test_b_edge_bridge.py:116 断言常量等于 0.007，要一起改并加一条带抖动的用例。改按固定节拍表判定的变体在仿真里平均帧率保持 15.00，但会把偶尔的一对帧排成 3+1（间隔 100 ms 和 32 ms），实现和说明都比改一个常量重。回放若改用 .ts 的内核时间戳当 ts_capture，端到端延迟会多出 A 的定节奏迟到量（最多 14 ms），和基线不可直接比。退路：常量改回 0.007。

**怎么验证**：改后重跑 scripts/replay_e2e.py：B status 的 room1 fps 中位数应到 15.0 附近，相邻有人记录 a_seq 间隔为 3 的比例应从 20% 降到 2% 以下；单测里在 32/32/36 ms 节拍上加标准差 5 ms 的白噪声，断言 ≥ 14.8 帧/秒。真机上用 scripts/smoke_e2e.py 比 room1 和 room2 的 fps，两者应同为 15.0 左右。

### 建议 3：用 A 真正发出的格式（960×540）做自检并扫 JPEG 质量，得到码率—精度曲线

**预期收益**：得到码率控制的质量下限。每帧字节数是本次实测的（desk_walk，900 帧，按 A 的预处理）：q75 44.6 KB、q65 35.8、q60 32.7（−27%）、q50 28.6（−36%）、q40 25.0（−44%）；960→800 宽 32.9、→640 宽 23.3 KB。如果 q60 在 BPU 上检出和关键点都不变，15 帧/秒下再从 670 降到 490 KB/s（实测每帧字节数 × 15）；降分辨率最省，但三米外坐着的人在 1280×720 上框高中位数只有 182 px（docs/benchmarks.md 第 3 节），到 960×540 上是 137 px，不建议动。精度是否不变现在没有任何数据：基线自检集用的是相机原始的 1280×720 JPEG，而线上 B 收到的是 960×540 q75（docs/design.md 3.1），格式不一样。线上格式下已有的一个数：本次把回放的记录对回标注，有人的 2396 条里检出 2366（98.7%；坐 1811/1838，站 555/558），和 1280×720 静帧集的 99.3% 接近，但这是 13.6 帧/秒的处理记录、不是自检口径。

**依据等级**：本项目实测（调研员标注：measured）

**出处**：scripts/extract_clip_frames.py（现在明确不重编码，docs/benchmarks.md 第 0 节）；docs/benchmarks.md 第 1–3 节；a_edge/preprocess.py:42–63（默认 960 宽、q75）；a_edge/edge_main.py:179–180；本次对 desk_walk 的编码量测，和 obs.jsonl 对 docs/dataset/annotations/desk_walk_room1.csv 的核对。

**成本**：S

**风险**：要占板子：每个质量档一遍 selftest_bpu.py（基线每组 258–528 秒），三档加起来约半小时；GPU 参照要给每个新集重生成（PC 上每张 11–12 ms）。如果降质量伤到检出或关键点（整帧上的“关键点对 GPU”现在就不过，丢在膝），下限就停在 q75，结论是“不要再降”，这本身也是有用的。不动现有三个集。

**怎么验证**：extract_clip_frames.py 加一个按 A 的预处理重编码的选项，生成 room1_wire_q75/q60/q50 三个集（各 1800 帧、同一个 manifest），板上各跑 selftest_bpu.py --repeats 30 --no-ssd，PC 上用 scripts/selftest_clip_stats.py 对标注算检出、对 GPU 算关键点一致率。q60、q50 对 q75 的检出率差在 0.5 个百分点以内、肩髋膝和 17 点一致率的差在 1 个百分点以内，才算质量不变。

### 建议 4：丢包和时延注入实验：先量 TCP 帧流在坏链路下的表现，再决定要不要换传输；顺带试“排队设上界”这一变体

**预期收益**：用一组数据代替争论，并留下以后比较的基线。现状（TCP + ZMQ PUB/SUB）的队头阻塞在这次回放里的代价是实测的：2282 张一到达就被处理的帧，传送加组包的时延 p50 16.5 ms、p99 59.7 ms、p99.9 137 ms、最大 178 ms，超过 60 ms 的 300 秒里 22 次（每秒 0.07 次）；B→PC 一跳对几百字节的记录是 p50 20.0 ms、p99 57.8 ms、最大 307 ms；board-notes 1.8 在 2.4 GHz 小区上 p95 曾到 311–514 ms。这些延迟对以秒计的久坐事件没有影响，只影响“最新帧”的新鲜度；真正把帧率压到 1.8–5.2 的那几次是链路本身丢包 15–25%。“排队上界”变体的收益是估算：停顿之后在途的旧帧从“内核发送缓冲（Linux 默认上限可到 4 MB，板上的实际值没看）加 ZMQ 的 10 帧（约 450 KB）”降到约 350 KB 以内；链路恢复到 5.84 MB/s 时分别是约 0.8 秒和约 0.06 秒，链路停在 300 KB/s 时是约 15 秒和约 1.2 秒。

**依据等级**：本项目实测（调研员标注：measured）

**出处**：本次对 obs.jsonl 的时延分解（slack = t_proc − t_cap − b_ms.total，只数前一帧 t_proc 早于本帧 t_cap 的记录）；docs/board-notes.md 1.5（5.84 MB/s）、1.8（坏链路的数、p95 311–514 ms）、第 4 节 2026-12-23 行（板间小包丢包 5–10%、负载下 PC→X3 到 35%）；a_edge/edge_main.py:222–224（PUB，SNDHWM 10）；b_edge/bridge_main.py:436–439（SUB，RCVHWM 4）；libzmq 文档 zmq_socket（PUB 到高水位即丢）https://libzmq.readthedocs.io/en/latest/zmq_socket.html、zmq_setsockopt（ZMQ_SNDBUF/RCVBUF 即内核缓冲）https://libzmq.readthedocs.io/en/latest/zmq_setsockopt.html；libzmq 源码 src/tcp.cpp（默认设 TCP_NODELAY）https://github.com/zeromq/libzmq/blob/master/src/tcp.cpp；RFC 9000 第 2.1 节（一条有序流上丢一个包，后面的都要等重传）https://www.rfc-editor.org/rfc/rfc9000.html；RFC 6298（重传超时算法）https://www.rfc-editor.org/rfc/rfc6298.html；RFC 8985（RACK-TLP，尾丢包探测）https://www.rfc-editor.org/rfc/rfc8985.html；Linux include/net/tcp.h（TCP_RTO_MIN = HZ/5）和 net/ipv4/tcp.c（tcp_wmem/tcp_rmem 的默认上限）。

**成本**：S

**风险**：netem 是运行时的排队规则、不是持久配置，但量完必须删掉（项目约定不动系统配置，性质和之前临时关省电一样）；注入期间不要同时跑别的占板子的实验。缓冲调得太小会在抖动大的链路上压低吞吐，所以只试 128 KB 一档，rx_kb_per_s 不掉才留。退路：去掉 socket 选项。

**怎么验证**：在树莓派的 wlan0 egress 上用 tc netem 做 loss 0/1/5/10% 各 60 秒，再加 delay 50 ms 一档；每档量 B 的 room1 fps、端到端 p50/p95、a_seq 间隔分布、status 的 dropped，以及 scripts/record_obs.py --check 的 seq 缺口。两种配置对比：现状，和 A 的 PUB 加 ZMQ_SNDBUF=131072、SNDHWM=2，B 的 SUB 加 ZMQ_RCVBUF=131072、RCVHWM=2。判据：现状在 5% 丢包下 fps ≥ 13 且 p95 ≤ 150 ms，就维持 TCP + ZMQ，只看变体是否让停顿后的恢复更快；达不到再立一项评估 SRT 或 QUIC 数据报（RFC 9221）。

### 建议 5：闭环码率控制：B 按帧传送时延调预算，A 按预算定帧率和 JPEG 质量，而不是编完之后整帧丢弃

**预期收益**：标称状态下维持建议 1 之后的约 670 KB/s；链路变差时有序降到 5 帧/秒（docs/design.md 第 0 节的验收下限），即 q75 下约 225 KB/s、q50 下约 143 KB/s（实测每帧字节数 × 5），代替现在“整帧丢弃加 TCP 停顿”的形态——board-notes 1.8 坏链路那几次是 B 处理 1.8–5.2 帧/秒、A→B 只收到 91–302 KB/s、没人的记录最大间隔 4.6–8.8 秒。能否在那样的链路上稳住 5 帧没有测，是估算；闭环控制器只能少排队，治不了丢包。质量下限要等建议 3 的结果。

**依据等级**：公开资料（调研员标注：literature）

**出处**：做法的出处：Salsify（NSDI 2018）按每帧的压缩长度适配网络容量 https://www.usenix.org/conference/nsdi18/presentation/fouladi ；AWStream（SIGCOMM 2018，doi:10.1145/3230543.3230554）运行时按可用带宽调数据率、同时保精度；AccMPEG（arXiv:2204.12534）在带宽预算下按对推理精度的影响分配码率；Chameleon（SIGCOMM 2018，doi:10.1145/3230543.3230574）动态选分辨率和帧率；Huang 等（SIGCOMM 2013，doi:10.1145/2486001.2486006）实测 TCP 在无线链路上的低效。本项目的现状：a_edge/edge_main.py:237–243、314–324（令牌桶，不够就整帧不发）；b_edge/bridge_main.py:1096–1104（转发 set_rate_limit）；docs/board-notes.md 1.7（set_rate_limit 真机试过）、1.8（坏链路的数）。

**成本**：M

**风险**：反馈环可能振荡（预算一降帧率掉、时延一好又升）：用带迟滞的 AIMD，一个 10 秒统计窗口最多调一级；控制器默认关，用启动参数打开；A 端在预算低于单帧大小 × 5 时钳在 5 帧/秒，令牌桶继续兜底。反馈信号依赖 off_ab 已测到（t_cap 为空的那几秒不调）。退路：关掉控制器，A 的行为和现在完全一样。

**怎么验证**：先在 B 的 status 里加帧传送时延（t_rx − t_cap 的 p50/p95；FrameItem 已有 t_rx 和 header.ts_capture，现在没有统计），在好链路上跑 scripts/replay_e2e.py 确认控制器不动预算。然后在树莓派上用 tc netem 加 loss 5% 和 rate 500kbit（量完删掉），比控制器关和开两种情况下 B 的 fps、room1 端到端 p95、没人的记录最大间隔；开控制器应做到 fps ≥ 5 且记录间隔 < 2 秒。

### 建议 6：B→PC 保持 TCP + JSON、只传关键点：更正 design.md 的码率量级，报告和 README 统一术语

**预期收益**：没有带宽可省，收益是表述准确。实测：一条带人的记录 660 B（最大 1049 B），没人的 266 B；整段回放 5.3 KB/s，任意 10 秒窗口最高 9.0 KB/s，是 A→B 1340 KB/s 的 0.4–0.7%；docs/design.md 第 1 节写的“每房间每秒几十 KB 量级，推断，未测”偏大 5–10 倍。术语怎么表述：在语义通信的文献里，这属于“任务导向的语义通信”——只传任务相关的信息而不是原始比特（Tang 等，arXiv:2601.01791；Strinati 和 Barbarossa，Computer Networks 2021；Xie 等，IEEE JSAC 2022），本项目传的是离散的符号结果，对应其中说的“数字语义通信”（Chen 等，arXiv:2512.24602）。在边缘视频分析的分流（offloading）文献里，这是“推理全在边缘做、只上传结果”，相对的是卸载帧（VideoEdge）和卸载中间特征（BottleNet++、Chinchali 等）。建议的中文说法：“边缘侧完成推理，只上传结构化结果（人体框和 17 个关键点），不上传像素；属于任务导向的语义通信。”注意本项目的保底路线 gpu/gpu_frame 传的是像素（裁剪图或整帧），报告里要分开说。

**依据等级**：本项目实测（调研员标注：measured）

**出处**：本次对 obs.jsonl 的统计（2545 条，1,620,048 字节 / 297.0 秒）；common/protocol.py:933–948（encode_obs，紧凑 JSON）；b_edge/bridge_main.py:398–404（PUB 5557）、:208–225（没人的记录每秒一条）；pc/pipeline.py:353–363（PC 的 SUB）；docs/design.md 第 1 节“画面到哪里为止”、第 3.2 节；docs/board-notes.md 1.8（到 PC 的 p95 由 X3→PC 一跳决定）。文献：https://arxiv.org/abs/2011.14844 和 doi:10.1016/j.comnet.2021.107930；doi:10.1109/JSAC.2022.3191326；https://arxiv.org/abs/2601.01791；https://arxiv.org/abs/2512.24602；VideoEdge doi:10.1109/SEC.2018.00016；BottleNet++ doi:10.1109/ICCWorkshops49005.2020.9145068；Chinchali 等 doi:10.15607/RSS.2019.XV.063。

**成本**：S

**风险**：没有实现风险。要守住一句话：“只传关键点”只在主路线（producer 为 bpu）成立，缩略图、capture 和两条保底路线会让画面到 PC（docs/design.md 第 1 节），别写成“永远不传像素”。

**怎么验证**：改完 docs/design.md 第 1 节和 README 后，用 scripts/record_obs.py --check 的 bytes_per_record 复核（基线 633.6 B/条，本次按含主题的 ZMQ 消息算是 660 B）；thumbs 打开时（design.md 3.4）另量缩略图的 KB/s，写进同一句。

### 建议 7：USB 网卡和双网卡方案落地后，补量传输侧的四件事：时延尾、负载下丢包、树莓派的省电状态、Tailscale 隧道的开销

**预期收益**：都是量，没有预设收益。(1) 时延的尾：A→B 传送 p99 59.7 ms、B→PC 一跳 p99 57.8 ms / 最大 307 ms、到 PC 接收 p95 103.8 ms / 最大 382 ms，是板载网卡钉在 2.4 GHz 时量的（2026-12-23 08:32 的回放）；USB 网卡在 5 GHz 上到网关的延迟实测是平均 1.4 ms、最大 3.5 ms、丢包 0（scripts/x3_setup/README.md），端到端的尾应跟着降，降多少要量。(2) 负载下 PC→X3 的 ping 丢包曾到 35%、板间 5–10%，原因没查清；建议 1 把码率减半后看这个数是否随负载变，能分清是空口拥塞还是别的原因。(3) 树莓派的省电状态没有量过：X3 上实测关掉省电没有变化（docs/board-notes.md 1.7），后来连接配置里关了（第 4 节 2026-12-23 行）；NetworkManager 的 wifi.powersave 不写时默认是 ignore，即沿用驱动的状态。省电的机制是接入点为休眠的站点缓存帧、站点醒来再取，Android 的低延迟 Wi-Fi 模式就是明确关掉省电；树莓派是发送端，影响多大只能量。(4) 数据面走哪条路：config.local.json 里 pi_stream、b_records、b_control、pc_stream 都是 Tailscale 网段（100.64.0.0/10）的地址，帧流是 TCP 套在 Tailscale 隧道里，另有两个局域网地址的键（pi_host_lan、x3_host_lan）；隧道在 A53 上的加密开销没有量过（回放时整板 CPU 43–63%，tailscaled 占多少不知道），换成局域网地址能省多少是估算。频段引导：项目里“路由器每 10 分钟左右把 X3 从 2.4 GHz 断开一次”的推断还没有证实（board-notes 1.9），Cisco 对 Band Select 的说明描述的是关联阶段的引导（压制 2.4 GHz 上的探测应答），不一定是同一个机制；Cisco 的文档还写明开了 Band Select 的 WLAN 不适合语音、视频这类时间敏感应用（漫游延迟会影响性能）。

**依据等级**：估算（调研员标注：estimate）

**出处**：scripts/x3_setup/README.md（USB 网卡的实测、“还没解决的”）、scripts/x3_setup/wifi_guard_setup_on_board.sh:59–65；docs/board-notes.md 1.6–1.9、第 2 节、第 4 节；docs/benchmarks.md 第 7 节；config.example.json 的键；NetworkManager.conf(5)（wifi.powersave 默认 ignore）https://man.archlinux.org/man/NetworkManager.conf.5.en；Linux 内核无线文档的省电一页 https://wireless.docs.kernel.org/en/latest/en/developers/documentation/ieee80211/power-savings.html；Android 低延迟 Wi-Fi 模式 https://source.android.com/docs/core/connect/wifi-low-latency；Cisco Catalyst 9800 Band Select https://www.cisco.com/c/en/us/td/docs/wireless/controller/9800/17-12/config-guide/b_wl_17_12_cg/m_config_band_select_ewlc.html。

**成本**：S

**风险**：Wi-Fi 这一层有协作者正在改（scripts/x3_setup/usb-wifi-driver.patch、wifi-guard.sh、tests/test_wifi_guard.py 等还在工作区里），这四项要等那批改动落地、板子空出来再量，不要同时占板。关省电的 A/B 是临时操作，量完恢复。数据面改走局域网地址意味着帧流在局域网上不再有隧道加密，要用户确认接受；局域网地址会随 DHCP 变。退路：config.local.json 改回 Tailscale 地址。

**怎么验证**：(1) 重跑 scripts/replay_e2e.py，按本次的口径算同样的分位数（A→B：前一帧 t_proc 早于本帧 t_cap 的记录的 slack；B→PC：t_rx − (t_proc − off_bp)），和板载网卡时的数对比。(2) 建议 1 前后各做一次“桥接在跑时 PC→X3、PC→树莓派各 20 次 ping”，scripts/smoke_e2e.py 已经报这个。(3) 树莓派上用 iw dev wlan0 get power_save 看状态，set power_save off 前后各录 60 秒，比帧到达间隔和 A→B 传送时延的 p99。(4) X3 上用 top 看 tailscaled 的 CPU；把 pi_stream 换成局域网地址再跑一次 scripts/smoke_e2e.py，比整板 CPU 和端到端 p50。

## 不推荐的路线（7 条）

1. 现在把 A→B 换成 H.264/H.265：树莓派 5 没有硬件编码器，官方白皮书里软件 libx264 的低延迟档（ultrafast + zerolatency）做 1080p30 也要 60–90% 一个核；X3 上按帧喂入的硬件解码没有试通（docs/board-notes.md 1.4），厂商 hobot_codec 解码 H.264/H.265 必须从第一帧开始（其 README 第 137 行）；帧间依赖让 B 不能随意跳帧。而码率现在不是瓶颈（无线路径 38–78 Mbit/s，MJPEG 才 10.7 Mbit/s），抽帧先省一半。出处：https://pip-assets.raspberrypi.com/categories/685-app-notes-guides-whitepapers/documents/RP-010033-WP-1-H.264%20encoding%20performance%20on%20Raspberry%20Pi%205_series%20computers.pdf ；https://www.raspberrypi.com/products/raspberry-pi-5/ （只列 4Kp60 HEVC 解码）；https://github.com/D-Robotics/hobot_codec ；scripts/x3_setup/README.md 的吞吐实测。

2. 现在把 A→B 换成 UDP 数据报、QUIC 数据报或 SRT：一帧 45 KB 要拆几十个包，板间 5–10% 的小包丢包下不加逐帧的重传或前向纠错几乎每帧残缺；而 TCP 的队头阻塞在这次回放里只是每秒 0.07 次超过 60 ms 的时延抖动，坏链路那几次是链路本身丢包 15–25%。先做丢包注入实验（建议 4）再谈。出处：RFC 9000 第 2.1 节、RFC 9221（QUIC 数据报扩展）https://www.rfc-editor.org/rfc/rfc9221.html ；docs/board-notes.md 第 4 节、1.8。

3. 区域裁剪优先发送或只发人体区域（分块里只保关心的区域）：基线实测裁剪对 BPU 的坐姿检出没有帮助，人站起走出课桌区域时反而丢了 40 帧（docs/benchmarks.md 第 3 节）。

4. B→PC 换二进制序列化、压缩或 UDP：一条记录 660 B、峰值 9 KB/s，没有可省的；时延尾来自 X3→PC 的无线一跳（docs/board-notes.md 1.8），换序列化或协议都不解决。

5. 单纯把 set_rate_limit 调低来扛坏链路：它是编完整帧、不符合预算就整帧丢弃（a_edge/edge_main.py:314–324），预算低于码率时帧率变得不均匀；docs/board-notes.md 1.8 还实测过 A 降到 15 帧/秒后 room1 的记录帧率和延迟都没有变好（当时的瓶颈不在带宽）。要做就按建议 5 闭环。

6. 把 JPEG 质量直接降到 q50 来省码率而不测精度：q50 只省 36%（实测 44.6 → 28.6 KB），不如抽帧的 −50%，而对 BPU 检出和关键点的影响没有任何数据；先做建议 3 的质量扫描。

7. 在 Wi-Fi 层另起一套方案：频段引导的取证、USB 无线网卡、双网卡看门狗已有协作者在做（docs/board-notes.md 1.9、scripts/x3_setup/README.md，工作区里还有未提交的改动）；1.9 节给的验证办法是在路由器上关掉“双频合一 / 频段引导”，那是路由器上的操作，不在本调研范围。
