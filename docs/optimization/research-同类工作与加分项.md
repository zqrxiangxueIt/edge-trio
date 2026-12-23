# 调研原始结果：同类工作与加分项

> 2026-12-23 调研（方向：同类工作与加分项）交回的原始结果，由汇总员转成 Markdown 存档，供以后查。
> 文字照录，没有改动，只把 JSON 的字段名换成小标题。汇总、排序和调研员之间的分歧见 [`docs/optimization-plan.md`](../optimization-plan.md)。
>
> 依据等级照抄调研员的标注：`measured` 写作“本项目实测”，`literature` 写作“公开资料”，`estimate` 写作“估算”。
> 标“本项目实测”的数字里，哪些是在板子上量的、哪些是 PC 上对已录数据的离线复算或模拟，以每条的“预期收益”“出处”里写的为准；调研员自己标成“估算”“推断”“没测”的地方也照录。

## 结论

结论：这个方向上性价比最高的是把已经量出来的东西摆到评审眼前——README 只有 7 行，data/ 和 b_edge/selftest_out* 都不入库，评审现在看不到任何证据（含“与同类工作的关系”和亮点排序，见建议 1）；其次是三处一天以内能做实的改动：节流容差取两种节拍的中点（回放里 13.6→约 15.0 帧/秒，本次已在 PC 上把原因定位到 A 侧时间戳抖动并复现）、room1 的 A→B 帧率降到 5 帧/秒（码率 −83 %，久坐时间线离线实测不变，板上待确认）、实验 5 的对照（同一批画面上 GPU 检出 75.4 % 对 BPU 98.7 %，到 PC 的码率约 665 KB/s 对 5.33 KB/s；两设备那一半是 PC 上的模拟）。同类工作的准确说法：我们是视频分析级联/自适应这一路的三设备实例，但 A→B 目前停在“全量发、B 端抽稀”的未自适应基线（门控因召回 1/88 没启用）；端边协同是任务级分工，不是模型分割；B→PC 只传关键点贴合“面向机器的编码/紧凑描述子”的思路，但还没有码率–准确率曲线；两个不重叠房间做的是决策层的跨摄像头关联，不是 V2X 那种特征融合。没做到的：没有访问任何板子，板上数字都没有重测；文献用 OpenAlex/Crossref/arXiv 接口和 mpeg.org 核对（WebSearch 全程限流且给出的书目有错，EuroSys 2019 那篇级联论文没核到所以没引）；同题公开仓库只找到 1 个；完整测试套件没有跑（按要求由脚本统一跑）。另有一件事排在演示前面：board-notes.md 1.9（我读完基线之后别的协作者新加的）记录 X3 的 Wi-Fi 约每 10.4 分钟被断开一次、每次离线约 10.7 秒，原因没有证实——不先处理，演示和 30 分钟同跑都会每 10 分钟断一次。

## 建议（7 条，按调研员给的顺序）

### 建议 1：README 按评审重写：亮点排序、证据图入库、“与同类工作的关系”一节和任务书对照表（性价比第一：零硬件成本，直接决定评审看到什么）

**预期收益**：对硬件没有收益，收益全在说服力。现状：README.md 一共 7 行，只有一句“项目正在开发中”（README.md:1-7）；.gitignore 忽略了 data/、b_edge/selftest_out*/ 和 *.log，所有实测的原始证据都不在仓库里（docs/benchmarks.md §9）；评审只看仓库和演示视频（任务说明）。
【亮点排序，按对评审的说服力；每条后面是要拿出的证据】
① 输出是事件和时间线，不是框：17 个关键点→坐/站/其他→久坐事件→时间线、用时、历史库、仪表盘（pc/pipeline.py 的模块说明，docs/design.md §5）。证据：演示里 60 秒久坐提醒的全过程（计时到 60 秒弹提醒、起身结束）；benchmarks.md §7“标注段对流水线段”那张表做成时间线图（9 段里 8 段一致，唯一不一致在标注草稿）。有说服力是因为任务书要的“有价值的最终分析结果”在这里；我查到的同题公开仓库（LH666-CODE/video-stream-computing-，已读 README）停在人脸/行人的检测、匿名跟踪和进出计数，两台设备、B 是笔记本。
② B 上是真 NPU 推理，而且是打通厂商 C 栈做出来的：b_edge/bpu_server/bpu_server.cpp（903 行）经 libdnn 的 C 接口加载、按厂商源码移植热图解码，解码自洽最大差 0.005 px、对厂商节点 131/140 = 93.6 %、绑核经 sysfs 的 ratio 核实、8000 次连续推理不崩、看护重拉（docs/board-notes.md 1.2）。证据：1.2 的表；演示画面上叠 B 的 status（dec/pipe/body/post 和两个核的占用）。
③ 数字是量出来的，没过的照实写：三个各 1800 帧的集、GPU 参照、分朝向；退出码 1/3/1；“裁剪对 GPU 有用、对 BPU 没用”；BPU 在三米坐姿上比 PC 的 GPU 模型更能找到人（坐姿帧 796 对 635，背对 107 对 51），room2 反过来（177 对 139）（docs/benchmarks.md §1–§5）。证据：两张图——分朝向检出率、逐点关键点一致率。有说服力是因为反直觉的结果和写出来的 FAIL 比只有框图和演示视频可信。
④ 三台设备三个时钟：逐跳 NTP 式对时、没测到就写 null 不当 0；回放按内核采集时刻定节奏，端到端误差 p50 3.7 ms；离线复算和线上 57 段逐段一致（docs/design.md §6，docs/benchmarks.md §7）。证据：§7 的两张表；再把“13.6 对 15.0”的原因写成建议 2 那样有数据的说明——查清一个基线里悬着的问题，本身就是亮点。
⑤ 链路问题是当成可取证的问题来做的：X3 在 5 GHz 小区上会坏（56 分钟被路由器断开 8 次，wpa_supplicant 日志），于是钉到 2.4 GHz、装了每分钟记一行链路轨迹的看门狗；钉住之后仍约每 10.4 分钟被断开一次、每次离线约 10.7 秒，断开前 wpa_supplicant 和 NetworkManager 没有任何动作，对照是树莓派在 5 GHz 上没有一次被 AP 断开——原因没有证实（怀疑路由器的频段引导），验证办法写在 1.9 里（docs/board-notes.md 1.6、1.9、§4）；“没信号”和“没人”在协议里是两回事（docs/design.md 3.2）。证据：1.9 的取证过程；演示里断一次 Wi-Fi，仪表盘显示“无信号”而不是“没人”。有说服力的是取证和对照本身，不要写成“Wi-Fi 问题已解决”——1.9 是我读完基线之后别的协作者新加的小节，演示能不能避开这 10 秒一次的断开见建议 6。
⑥ 画面不出板子：B→PC 带人的记录每条 659 字节、平均 5.33 KB/s（本次从 data/e2e_replay/desk_walk_20261223_083244/obs.jsonl 量），A→B 是 1340 KB/s。证据：两跳码率柱状图（就是建议 4 的表）。
⑦ 工程面：带版本号的线协议和黄金样本（common/protocol.py，tests/fixtures/）；tests/ 下 grep 到 739 个 test 函数（参数化展开前的数；本次没有跑测试）；设计文档即契约、改动带日期和依据（docs/design.md §0、4.1）。
【与同类工作的关系，怎么说才准确；书目都用 OpenAlex/Crossref/arXiv 的接口和 mpeg.org 核过】
(a) 视频分析的级联与卸载（NoScope、VideoStorm、AWStream、Chameleon、Reducto、AccMPEG、EdgeDuet）：我们是这条流水线的三设备实例——A 是相机节点，B 是边缘推理节点，PC 是分析端。差别照实说：A→B 现在是“全量发、B 端抽稀”（raw 30 帧/秒、960 宽 q75），相当于文献里的未自适应基线；端侧 NN 门控写好了但没启用，因为实测它对三米外坐着的人召回 1/88（docs/design.md §0），这正是级联类工作的前提——前级的召回框住整体的召回；B 的框→PC 大模型这种模型级联在设计里（§4.6），本版没有实现（docs/board-notes.md 1.7：producer gpu 不可用）。Reducto 的摘要写的是相机端用帧差类特征筛掉 51–97 % 的帧；EdgeDuet 是端侧在缩小的画面上找大目标、把小块送边缘做小目标检测（INFOCOM 2021）。
(b) 端边协同推理（Neurosurgeon、Edgent、SPINN、CoEdge、DeepThings、Musical Chair）：它们把一个网络按层、早退或分区拆到两台设备上。我们不拆网络：三台设备各跑完整的不同模型（A：SSD-MobileNet int8/LiteRT，可选；B：厂商人体关键点模型/libdnn/BPU；PC：YOLO11n-pose 作参照与保底），协同发生在任务层。只能写“任务级分工、异构三设备”，不能写“模型分割”。
(c) 面向机器的视频编码：ISO/IEC 23888（MPEG-AI）第 2 部分是 Video coding for machines、第 4 部分是 Feature coding for machines，按机器任务的准确率评码率；MPEG-7 第 15 部分的 CDVA 是“传紧凑描述子不传视频”。我们发的仍是给人看的 JPEG，相关的有两点：B→PC 只传关键点，是“传特征不传像素”的极端点；我们有能力做任务指标上的码率–准确率曲线（建议 5），但还没做。
(d) 多设备协同感知（OPV2V、V2X-ViT、Where2comm、CoBEVT）：有重叠视线的多个 agent 融合特征或观测。我们是两个不重叠的房间、单人，没有可融合的空间信息，只做决策层的跨摄像头关联（一个房间去抖为没人后 10 秒内另一个房间看到人算换房间，pc/activity/events.py 的 RoomChangeDetector）加逐跳对时。准确说法是“非重叠视场的跨摄像头时间线关联”，不是协同感知。

**依据等级**：公开资料（调研员标注：literature）

**出处**：本仓库：README.md:1-7；.gitignore；docs/benchmarks.md §1–§7、§9；docs/board-notes.md 1.2、1.6–1.9、§4；docs/design.md §0、§1、3.2、4.1、4.6、§6；pc/activity/events.py（RoomChangeDetector）；b_edge/bpu_server/bpu_server.cpp。同类工作（书目已核）：NoScope https://doi.org/10.14778/3137628.3137664 ；VideoStorm https://www.usenix.org/conference/nsdi17/technical-sessions ；AWStream https://doi.org/10.1145/3230543.3230554 ；Chameleon https://doi.org/10.1145/3230543.3230574 ；Reducto https://doi.org/10.1145/3387514.3405874 ；AccMPEG https://arxiv.org/abs/2204.12534 ；EdgeDuet https://doi.org/10.1109/infocom42981.2021.9488843 ；综述 Edge Video Analytics https://doi.org/10.1109/comst.2023.3323091 ；Neurosurgeon https://doi.org/10.1145/3037697.3037698 ；Edgent https://doi.org/10.1145/3229556.3229562 ；SPINN https://doi.org/10.1145/3372224.3419194 ；CoEdge https://doi.org/10.1109/tnet.2020.3042320 ；DeepThings https://doi.org/10.1109/tcad.2018.2858384 ；Musical Chair https://arxiv.org/abs/1802.02138 ；MPEG-AI（ISO/IEC 23888）https://www.mpeg.org/standards/MPEG-AI/ ；MPEG-7 第 15 部分 CDVA https://www.mpeg.org/standards/MPEG-7/15/ ；Duan 等 2020 https://arxiv.org/abs/2001.03569 ；Gao 等 2021 https://arxiv.org/abs/2105.12653 ；OPV2V https://doi.org/10.1109/icra46639.2022.9812038 ；V2X-ViT https://doi.org/10.1007/978-3-031-19842-7_7 ；Where2comm https://doi.org/10.52202/068431-0352 ；CoBEVT https://arxiv.org/abs/2207.02202 ；协同感知综述 https://doi.org/10.1109/mits.2023.3298534 ；NTPv4 https://www.rfc-editor.org/rfc/rfc5905 。同题公开仓库（只查到这一个）：https://github.com/LH666-CODE/video-stream-computing- 。说明：ACM/IEEE 的 DOI 链接对脚本访问返回 403/202（出版社的反爬页），DOI 和摘要本身已在 OpenAlex 核过；*.log 被 .gitignore 忽略，要入库的终端输出得用 .txt。

**成本**：S

**风险**：把没过的写成过的，评审一眼看穿，比不写更糟——退出码 1/3/1、room2 评不了、A 是 PC 顶替这三处必须原样保留。同题仓库我只查到一个（GitHub 搜索接口、三条查询），题面里“大多停在目标检测”我只能对这一个确认，README 里不要写成“所有同类仓库都……”。图和结果表会多出几十到几百 KB，放 docs/ 下，不要放入库的原始数据。退路：只加不改，docs/design.md 不动。

**怎么验证**：不量硬件。验收三条：找一个没参加过项目的人读 10 分钟 README，能答出四件事——每台设备上跑什么、最终输出是什么、量过哪些数、哪些没过；README 里每个数字都能在 docs/benchmarks.md 或 docs/board-notes.md 的某一小节找到；git ls-files 里能看到图和结果表（现在 data/ 下的东西都不在仓库里）。

### 建议 2：节流容差从 7 ms 改到约 15 ms（36 ms 和 64 ms 两种节拍的中点），回放的 ts_capture 改用 .ts 里的内核采集时刻；把 benchmarks §8、§10 里“原因没有查”换成有数据的结论

**预期收益**：回放里 room1 的处理帧率 13.6 → 约 15.0 帧/秒（记录多 10 %）。本次在 PC 上实测（命令见 source）：(a) 只用 .ts 的内核采集时刻走同一条规则（b_edge/bridge_main.py:190-205 的 due()）：15.00 帧/秒，a_seq 间隔全是 2，8998 个两帧间隔没有一个低于 59.7 ms——采集节拍本身没有问题。(b) 录下的那次运行里 479 次“隔 3 帧”（基线写 481，差在 t_cap 为空的记录），工作线程处理完上一帧后空等的中位数是 56.2 ms（p25 48.7、p75 63.2），没有一次是帧已经在槽里被覆盖（1895 次正常过渡里也只有 1 次）——中间那帧是被 due() 判成“不到期”主动跳过的，和每帧 37 ms 的处理时间、PC→X3 的到达抖动都无关。(c) 原因在 A 的时间戳：ts_capture 是 cap.read() 返回之后的墙上时间（a_edge/sources.py:107-111），带着读帧耗时的抖动。内核两帧间隔 64 ms 的帧被跳过 28.7 %（257/895），68 ms 的只跳过 15.0 %（222/1479，要抖 8.3 ms 才会跳）；留下来的 64 ms 对里 A 的两帧间隔最小值恰好是门槛 59.7 ms，低于 62 ms 的有 245 对。(d) 用项目自己的 VideoFileSource 实时重放 150 秒（4498 帧，不发送）量这批时间戳：两帧间隔相对内核节拍的偏差 p1 −13.9 / p95 +11.2 ms，27.4 % 低于 −4.3 ms；把 due() 离线套上去：容差 2 ms→11.88 帧/秒，7 ms→13.65（复现录下的 13.6，隔 3 帧 403 次），12 ms→14.73，15 ms→14.94（隔 3 帧 17 次、相邻两帧都处理 4 次），20 ms→15.21 但相邻两帧都处理 68 次。对真树莓派：好链路上本来就是 15.00（docs/board-notes.md 1.7），差链路上 13.15（1.8，同一次 room2 是 15.08）；树莓派的 CameraSource 同样在 cap.read() 之后取时间（a_edge/sources.py:175-190），推断是同一个机制，但没有在板上验证（估算）。

**依据等级**：本项目实测（调研员标注：measured）

**出处**：本次的命令（脚本在仓库外的 C:/temp/etr_research_4xl9LP/，只读项目数据、不写项目目录）：cd /c/temp/etr_research_4xl9LP && E:/edge_trio/.venv/Scripts/python.exe a1_throttle.py E:/edge_trio；同样方式跑 a2_gaps.py E:/edge_trio 和 a5_jitter.py E:/edge_trio 150。仓库内：b_edge/bridge_main.py:83（THROTTLE_TOL_S）、:190-205（due）、:634-644（工作线程）；a_edge/sources.py:107-111、:117-129（read_capture_stamps）、:175-190；docs/benchmarks.md §7、§8、§10；docs/board-notes.md 1.7、1.8；docs/design.md 4.1。

**成本**：S

**风险**：容差过大就会把相邻两帧（32–36 ms）都处理，帧率瞬间超过目标：实测 20 ms 时 150 秒里 68 次，15 ms 时 4 次，所以不要超过 15 ms；换一台节拍不同的相机要重算中点。改回放的时间戳会动 tests/test_sources.py 里对 ts_capture 的断言；协议不变（ts_capture 仍是采集时刻，只是更准）。真机上如果 15 ms 仍到不了 15.0，说明树莓派那边的抖动比 PC 上量的 ±14 ms 还大，要另查。退路：--throttle-tol 调回 0.007（参数已经存在）。

**怎么验证**：板上：scripts/replay_e2e.py 加 --throttle-tol 0.015 再跑一次 desk_walk，和 20261223_083244 那次比——status 里 room1 的帧率 15.0±0.1、a_seq 间隔只出现 2（没有 3，也没有 1）、dropped 不升、久坐事件仍在 219.7 秒左右触发。真机：scripts/smoke_e2e.py 默认配置跑两次，两个房间都不低于 15 帧/秒。离线：把 tests/test_b_edge_bridge.py::test_throttle_with_the_measured_capture_beat 扩成两组数——内核时间戳 0.002→10.0、0.007→15.0；带抖动的时间戳（把 a5 量到的那 4498 个存成夹具）0.007→13.65、0.015→14.94。

### 建议 3：A→B 的帧率按任务定：room1 先降到 5 帧/秒（A 加 --sample-every 6），板上确认时间线不变；再做“静止低速、有动加速”的闭环（闭环另算 M）

**预期收益**：A→B 码率 1340 → 约 224 KB/s（−83 %；按实测每帧 44.3 KB × 5 估算；1.8 节有实测的比例：30→15 帧/秒时 553→292 KB/s）；静止时保持 1 帧/秒约 44 KB/s（−97 %）。B 每个房间的忙碌时间从 37.3 ms × 13.6 ≈ 51 % 降到 19 %（5 帧/秒）或 4 %（1 帧/秒）（估算，b_ms.total 的 p50 是 37.3 ms）。任务指标不受影响的证据（本次实测，离线）：把录下的 BPU 记录抽稀后再喂一遍 pc.pipeline（sit.min_s=60）——每秒最多 5/3/2/1 条记录时，久坐事件分别在 219.96/220.56/220.66/220.36 秒触发（全量 13.6 帧/秒是 219.66，docs/benchmarks.md §7）；坐 129.7–136.7 秒、站 41.7–45.3 秒（全量 134 / 45）；主要段的边界和全量差不超过 1.4 秒；随机丢掉 30 % 的带人记录仍在 219.9 秒触发。局限：抽的是 B 已经处理过的那些记录，不是 B 在别的帧上会得到的结果，B 的跟踪器也没有重跑——所以板上必须再确认一次。这条和 docs/design.md §0 已经写下的方向一致（A 没看到人时低帧率、B 通过控制信道让 A 提速），也正好对上同类工作：AWStream 用离线加在线剖析得到准确率–带宽曲线、运行时按带宽调数据率；Chameleon 按分辨率/帧率选配置；Reducto 在相机端用帧差特征筛帧。

**依据等级**：本项目实测（调研员标注：measured）

**出处**：本次的命令（同上目录）：… a3_fps.py E:/edge_trio（各组 usage、事件时刻和段）；… a4_jpeg.py E:/edge_trio（每帧字节数）。仓库内：docs/benchmarks.md §0、§7（b_ms、A→B 码率 1334–1359 KB/s）；docs/board-notes.md 1.7（raw 30 帧/秒 1341–1358 KB/s）、1.8（--sample-every 2：553→292 KB/s）；docs/design.md §0（门控暂时不用和以后的方向）、4.1；a_edge/edge_main.py:178（--sample-every）、:286-295（set_rate_limit 通路）；a_edge/preprocess.py:98-116（event 模式已经算了运动分数）。文献：AWStream https://doi.org/10.1145/3230543.3230554 ；Chameleon https://doi.org/10.1145/3230543.3230574 ；Reducto https://doi.org/10.1145/3387514.3405874 ；AccMPEG https://arxiv.org/abs/2204.12534 。

**成本**：S

**风险**：帧率低了，姿态切换最多晚 1/帧率 加一个保持时间；1 帧/秒时走动的人靠 IoU 跟踪可能断（max_age 2 秒）；以后做跌倒检测要 5–10 帧/秒以上（估算），所以低速只能用在 room1 的久坐场景，room2（站着、走动）保持 15。不能用树莓派的 NN 门控来省这部分带宽——它对三米外坐着的人召回 1/88（docs/design.md §0）。退路：一个启动参数（--sample-every）和一个配置键（target_fps），改回去就行。

**怎么验证**：板上：A 用 --sample-every 6（5 帧/秒）和 --sample-every 3（10 帧/秒）各回放一次 desk_walk，scripts/replay_timeline.py 对 30 帧/秒那次（20261223_083244）——事件触发时刻差 ≤ 1 秒、各段边界差 ≤ 1 秒、坐/站用时差 ≤ 5 %；同时记 status 的 rx_kb_per_s（预期约 224 和 447 KB/s）、cpu_pct、bpu.core_ratio。闭环的验收：同一段回放里，人静坐时的 rx_kb_per_s 落到 1 帧/秒那一档，起身走动后 1 秒内回到 15 帧/秒那一档，时间线和定速那次一致。做法：A 的 event 模式的运动分数（a_edge/preprocess.py:98-116）加 --min-fps/--max-fps，低于阈值发 min-fps、超过后 N 秒发 max-fps；或者 B 看到人后经控制信道让 A 提速（set_rate_limit 的通路已经有，a_edge/edge_main.py:286-295）。

### 建议 4：把设计里的实验 5（去掉 B 的对照）做成一张表一张图：同一批画面、同一条流水线，树莓派直连 PC 用 GPU 对三设备用 BPU

**预期收益**：这是评审最会问的“为什么要三台”，数据已经齐了一大半。本次在 PC 上实测（同一段 desk_walk；A 的 raw 输出就是 960 宽 q75）：(1) 检出——PC 的 GPU 模型在 A 实际发出的画面上，1076 张有人的帧里检出 811（75.4 %；正对 187/189、背对 51/107、side-left 540/715）；在 1280×720 原图上是 880（81.8 %，和 gpu_ref.jsonl 对得上）；BPU 在线收到同样的画面时，标注有人的行里 2366/2396 = 98.7 % 的记录看到了人（回放的 timeline.json）。(2) 时间线——把 GPU 的结果按线协议喂进同一个 pc.pipeline：第一段坐（0–28.5 秒，含背对）只看到 1.01–10.94 秒，11–31 秒整段没有人，坐的计时最多到 10 秒；三设备是 3.80–33.44 秒连续、计时到 28.6 秒。坐的总时长 121.7 对 134 秒；标签段 74 对 57。长的那一段坐（160–230 秒）两边都在 219.5 秒左右触发（219.52 对 219.66）。动静标签的分布两边接近（坐着时判“大幅运动”70.1 对 72.4 秒），不是差别所在。(3) 码率——两设备方案里到 PC 的是画面本身：44.3 KB/帧 × 15 帧/秒 ≈ 665 KB/s（30 帧/秒是 1330；上一版 README 的真机数是约 1.2 MB/s）；三设备方案里到 PC 的只有关键点，实测 5.33 KB/s、带人的记录 659 字节一条。结论怎么写：加 B 省的不是局域网里的总字节（树莓派→X3 那一跳一样多），而是 PC 这一端的入流量降两个数量级、画面不进 PC，并且在这个最难的场景上召回高 23 个百分点。局限：两设备那一半是 PC 上的模拟（GPU 跑在重编码后的帧上、分数阈值 0.5、没有网络、固定 75 ms 延迟），不是上一版项目在真机上跑；BPU 的 98.7 % 是 13.6 帧/秒的记录数，GPU 的 75.4 % 是每 5 帧取 1 的静帧数，口径不同，表里要分列。

**依据等级**：本项目实测（调研员标注：measured）

**出处**：本次的命令（同上目录）：… a6_gpu960.py E:/edge_trio（表在崩溃前的输出里，崩在最后一段框高统计，不影响上面的数）；… a7_two_device.py E:/edge_trio（完整输出在 C:/temp/etr_research_4xl9LP/a7_out.txt）；… a2_gaps.py E:/edge_trio（B→PC 字节数）。仓库内：docs/design.md §9 第 5 条；docs/benchmarks.md §2、§7；data/e2e_replay/desk_walk_20261223_083244/timeline.json、history.db（不入库）；上一版项目的 README“实验结果”一节（E:/multi_system_design/README.md，只读参考：真机 raw 约 1.2 MB/s）。

**成本**：S

**风险**：对照里对 GPU 不公平的地方要写明：上一版可以用裁剪放大补救（room1_zone 上 GPU 是 997/1045，docs/benchmarks.md §2），所以结论只能说“按上一版实际做出来的样子（整帧 960 宽）”，不能说 GPU 模型不行。模拟里 GPU 阈值取 0.5，取 0.35 会多检出一些。退路：只放检出和码率两行，不放时间线。

**怎么验证**：再跑一遍 GPU 阈值 0.35 的模拟，把对 GPU 最有利的数也放进表。表的三列：两设备（树莓派→PC，GPU）/ 三设备（树莓派→X3→PC，BPU）/ 差；行：A 发出的码率、到 PC 的码率、三米坐姿检出（整帧）、背对检出、第一段坐被看到的时长、久坐事件触发时刻。可选补真机那一半：上一版项目（E:/multi_system_design，只读）在同一场景跑 60 秒，记 A→PC 的码率和它的坐姿检出，和本表对上量级。

### 建议 5：补“码率–任务准确率”曲线里缺的那一半：JPEG 质量（75/50/40）× 宽度（960/640）在板上跑自检，指标用检出、关键点、姿态段和久坐事件

**预期收益**：码率这一半本次已在 PC 上量了（room1_full 每 10 帧取 1，共 180 帧，按 A 的 raw 做法重编码）：960 宽 q75 每帧 44.3 KB（和板上实测 1340 KB/s ÷ 30 ≈ 44.7 KB 对得上）；q60 32.5 KB（73 %）、q50 28.5（64 %）、q40 25.0（56 %）、q30 21.6（49 %）；640 宽 q75 23.1（52 %）、q50 15.5（35 %）；480 宽 q50 9.8（22 %）。PC 的 GPU 模型在这批帧上的检出（1076 张有人的帧）：原图 880、960/q75 811、640/q75 762、960/q40 880——对 GPU 模型，q75→q40 少 44 % 字节不丢检出，宽度降到 640 会丢；空帧误检 0/711（q40 时 1/711）。BPU 这一侧没有测（我没有板子）。如果 BPU 也是这样，叠加上一条（5 帧/秒 × q40）A→B 约 125 KB/s，比现在的 1340 少 91 %（估算）。这张曲线是同题仓库不会有的东西，也正是 ISO/IEC 23888-2（VCM）和 AccMPEG 那一路的思路：码率按机器任务的准确率来定，不按人眼。

**依据等级**：估算（调研员标注：estimate）

**出处**：本次的命令（同上目录）：… a4_jpeg.py E:/edge_trio；… a6_gpu960.py E:/edge_trio。仓库内：docs/benchmarks.md §0–§6（三个集的做法、每帧各段耗时）、§11（复现步骤）；docs/board-notes.md 1.4（JPEG 解码耗时）；scripts/extract_clip_frames.py、scripts/selftest_gpu_ref.py、b_edge/selftest_bpu.py、scripts/selftest_clip_stats.py。文献：MPEG-AI（ISO/IEC 23888）https://www.mpeg.org/standards/MPEG-AI/ ；Duan 等《Video Coding for Machines: A Paradigm of Collaborative Compression and Intelligent Analytics》https://arxiv.org/abs/2001.03569 ；Gao 等《Recent Standard Development Activities on Video Coding for Machines》https://arxiv.org/abs/2105.12653 ；Fischer 等《Video Coding for Machines with Feature-Based Rate-Distortion Optimization》https://arxiv.org/abs/2203.05890 ；AccMPEG https://arxiv.org/abs/2204.12534 。

**成本**：M

**风险**：BPU 模型对压缩的反应可能和 YOLO 不同（厂商量化的模型）；低质量先伤小的、被挡住的人（room2 站着的人），空帧误检可能上升（room1_zone 上 GPU 空帧误检 21 次）；每组占板 4–9 分钟，五六组加上传帧集要半天板时。退路：质量按房间配置，room2 保持 q75；曲线只作为实验放进 README，不改默认值。

**怎么验证**：PC 上按 extract_clip_frames.py 的做法再生成五个集：960/q75（“现在的基线”）、960/q50、960/q40、640/q75、640/q50（room2 再做 960/q50、960/q40 两组）；各跑一遍 selftest_bpu.py --repeats 30 --no-ssd，selftest_clip_stats.py 出对标注的检出（分朝向）、关键点对 GPU、逐帧姿态；画“KB/帧 对检出率、肩髋膝一致率”的图，取曲线的拐点。对拐点那一个点再回放一次 desk_walk（A 的 --jpeg-quality 改掉），确认久坐事件和时间线与 q75 那次一致。

### 建议 6：录演示之前先处理 X3 的周期性断开（路由器侧，board-notes 1.9 的验证办法）并给 room2 换机位重录一段（人全身入画、腿不被桌面挡住），再按亮点清单拍演示

**预期收益**：room2 现在的数字会被评审当成系统的短板：检出 76.0 %（139/183；背对 21/41、side-left 44/59、side-right 12/21），关键点对 GPU 64.8 %，标注为站的人逐帧判成坐的有 95/139、判站的只有 14/139（docs/benchmarks.md §2、§4、§5）。本次看了叠图 data/selftest_clips/room2_full/overlays/f03850_pair.jpg：人站在反光的木桌后面，头被画面上沿切掉，两个模型都把膝、踝画进桌面的倒影——是机位问题，不是模型问题。换机位（相机抬高俯一点或挪近，让站立的人头脚都在画面里、腿不被桌子挡）之后，预期 room2 的检出和站姿判定接近 room1 的水平（99 %、97.5 %）——这是估计，没有实测；成本是零代码，只要重录和重跑一次自检。对评审的意义：演示里 room2 的人被判成“坐”，会直接削弱亮点①和③；两个房间各有画面、换房间一次，才看得出“三设备”。演示的前置条件：docs/board-notes.md 1.9（我读完基线之后别的协作者新加的小节）记录 X3 的 Wi-Fi 约每 10.4 分钟被断开一次、每次离线约 10.7 秒（01:13–08:16 共 41 次，09:30 起到 12:48 又 21 次），原因没有证实；B 在 X3 上，两个房间到 PC 的记录都经它，照这样录演示，每 10 分钟会出一段约 10 秒的“无信号”。1.9 给的验证办法：在路由器上关掉双频合一/频段引导（或把两个频段拆成两个 SSID），看是否不再断开。基线那次回放（08:32–08:38）落在 08:15–09:30 的空档里，没受影响。

**依据等级**：估算（调研员标注：estimate）

**出处**：docs/benchmarks.md §2（room2 分朝向）、§4（关键点）、§5（姿态）、§10；data/selftest_clips/room2_full/overlays/f03850_pair.jpg（本次看过）；docs/dataset/README.md（desk_walk 的录法和时段）；docs/board-notes.md 1.6、1.9（Wi-Fi 断开的取证和验证办法）。

**成本**：S

**风险**：断开没解决之前不要录演示：这是路由器侧的问题（1.9 的推断，没有证实），代码这边只能保证断开时显示“无信号”、恢复后时间线续上；改路由器设置要先征得网络的主人同意。新录像的标注仍是模型草稿，28.5 秒那类边界问题还会有；room1、room2 两路录像的时间轴要重新对齐（record_clips.sh 两台同时开录、.ts 各带内核时间戳，问题不大）。退路：desk_walk 保留为基线数据，新录像只用于演示和 room2 的补充一行。

**怎么验证**：新录像每 5 帧取 1 跑 selftest_bpu.py 和 selftest_clip_stats.py：room2 有人的帧 BPU 检出 ≥ 95 %、背对 ≥ 90 %、标注为站的帧逐帧判站 ≥ 90 %（现在 14/139）。演示按亮点①–⑥ 各取一个镜头：久坐 60 秒提醒的全过程；两个房间各一个火柴人加 B 的 status 叠字；两个核的占用随两个房间同时来人而变化；断一次 Wi-Fi 看仪表盘变“无信号”；回放工具把同一段录像的时间线叠在标注上。Wi-Fi 那一项的验收：改完路由器设置后让 X3 空跑 30 分钟，wpa_supplicant 的日志里不再出现 CTRL-EVENT-DISCONNECTED（1.9 里现在的节奏是约 10.4 分钟一次）。

### 建议 7：把设计里便宜但还没做的三个实验和两处标注收尾做掉：两房间同跑 30 分钟、玻璃到玻璃延迟、门控在没人时的价值；改掉 28.5 秒的标注边界；人眼标 20–30 个侧对坐姿的膝

**预期收益**：每一项都是 README 表里的一行，不需要新功能。(a) 两房间同跑 30 分钟是 docs/design.md §4.7 的门槛（每个 10 秒窗口 ≥ 0.8×target_fps、total 的 p95 ≤ 100 ms、restarts 0），现在只有 20–30 秒的录制（docs/board-notes.md 1.7）和单房间的 312 秒回放（docs/benchmarks.md §7）——预期通过（估算：单房间 total 的 p95 是 42.2 ms，两核同时推理只比独占慢 1.5 ms，§6）。(b) 玻璃到玻璃延迟是实验 1，现在只有 t_proc−t_cap p50 54.5 ms（不含相机缓冲和显示）；做出来预计一两百毫秒（估算）。(c) 门控的价值是实验 4：人在座时 cascade 加区域的码率 870 KB/s 对 raw 的 1341–1358 KB/s 已经有数（1.7、1.8），缺没人时的数。(d) 草稿标注从 28.5 秒写没人，GPU 时间线和 B 的记录都看到人到 31.3 秒（docs/benchmarks.md §7、§10）——按画面把这 3 秒改掉，“和预期对照”表里唯一的不一致就没了；room2 的 50 个“标注没人、GPU 看到人”的采样逐个看。(e) 膝盖：两个模型在侧对坐姿的膝上只有 55–60 % 一致，谁准没有判定（§4）；本次只看了 1 张叠图（room1_zone/overlays/f00110_pair.jpg），两边的腿都画得像样、差十几像素，我看不出谁对。标 20–30 个膝就能判定，进而知道 room1_full 那条 FAIL（肩髋膝 83.9 %，门槛 85 %）是 BPU 的缺点还是参照的缺点。

**依据等级**：估算（调研员标注：estimate）

**出处**：docs/design.md §9 第 1、4 条，§4.7 的“两房间同跑”一行；docs/board-notes.md 1.2（两核同时 16.8–16.9 ms）、1.7、1.8；docs/benchmarks.md §2、§4、§6、§7、§10；docs/dataset/README.md；docs/dataset/annotations/desk_walk_room1.csv。

**成本**：S

**风险**：(a) 要先解决 docs/board-notes.md 1.9 的周期性断开，否则 30 分钟里会有约 3 次、每次约 10.7 秒的离线，门槛过不了；30 分钟同跑要占板半小时，期间别人不能动板子和 Wi-Fi；玻璃到玻璃要用另一块屏幕或手机显示毫秒计时器；人眼标膝要作者自己做（我看图给不出判定）。退路：哪项没时间就不写进 README，不影响其他。

**怎么验证**：(a) 跑满 30 分钟后从每 5 秒一次的 status 里算：两个房间每个 10 秒窗口的帧率 ≥ 12、ms_p95.total ≤ 100、restarts 0、按 seq 丢帧 0。(b) 屏幕上的毫秒计时器拍进相机，在仪表盘回显里读出相差，报 p50/p95。(c) 没人 60 秒：cascade 模式 A→B 的 rx_kb_per_s，对 raw 的 565–783 KB/s（docs/board-notes.md 1.8）。(d) 改后的标注重跑 replay_timeline.py，“和预期对照”表里不再有不一致行。(e) 标注后算两个模型的膝到人眼标注的距离（以 0.1 倍框高计），写进 §4。

## 不推荐的路线（12 条）

1. BPU 和 CPU 流水线重叠（异步 INFER，解码下一帧时推理上一帧）：每帧 total 的 p50 37.3 / p95 42.2 ms，离 66.7 ms 的预算还有余量，帧率不缺它；要改 stdio 协议加请求编号（docs/design.md 4.1），评审前不值。

2. 硬件 JPEG 解码（hobot_vio/libsrcampy）：解码只占 8.3–10.3 ms（960×540），按帧喂入的用法没试通（docs/board-notes.md 1.4），省下的几毫秒不在瓶颈上。

3. 把树莓派的 NN 门控当省带宽的主手段：整帧对三米外坐着的人召回 1/88，加区域也只在区域内有效（docs/design.md §0，docs/board-notes.md 1.7），人会走出区域；省帧率应该用建议 3 那种按任务定帧率、靠 B 的可靠检出闭环的办法。

4. 给 BPU 裁课桌区域（room1_zone 那样）：实测对坐姿检出没有帮助（整帧 796/798 对裁剪 797/798），人站起走出区域反而丢 40 帧，只省 7 ms（docs/benchmarks.md §3、§6）。

5. A→B 用 1280×720：解码 20.2 ms 对 960 宽的 8.3–10.3 ms，114.5 对 44.3 KB/帧，没有任何实测说明 BPU 需要更高的分辨率（docs/benchmarks.md §6；本次 a4_jpeg.py）。

6. 换更大的模型：yolov8n 640×640 在这块 BPU 上 114 ms，人体关键点模型 12–15 ms（docs/board-notes.md 1.1，docs/benchmarks.md §6），两个房间各 15 帧/秒做不到。

7. 评审前实现 gpu / gpu_frame 保底路线（B 的框→PC 大模型的模型级联）：工作量一周以上，而且那条路线里“B 上跑神经网络”是打了折扣的（docs/design.md §1、4.6）；在 README 里写清它是设计里的下一级就够。

8. Neurosurgeon 那类把一个网络拆到树莓派和 X3 上：两边运行时不同（LiteRT 的 TFLite 对厂商量化好的 .hbm 和 libdnn），没有工具链支持，时间上不可行；我们的说法停在“任务级分工”。

9. A→B 改成 H.264/HEVC 视频流：树莓派 5 没有硬件编码器，软编码占 CPU，而且门控、抽帧、按区域裁剪都是逐帧决策（上一版 README“端侧：采集与编码”一节，E:/multi_system_design/README.md）。

10. 跌倒、多人、长时间无活动：docs/design.md §0 已经收缩出去，评审时不为它们提意见；演示里不要露出没做的功能的入口。

11. 把 13.6 帧/秒归到 Wi-Fi 上（基线里写的“PC→X3 的到达抖动”）：本次数据已经排除（隔 3 帧时工作线程在空等，不是忙不过来），原因在 A 侧时间戳的抖动，见建议 2；Wi-Fi 上真正要处理的是 board-notes 1.9 的周期性断开（约每 10.4 分钟一次），那是另一件事。

12. 直接引用搜索工具给出的书目：这次 WebSearch 全程限流，返回的是没有链接的“凭记忆”摘要，其中 EdgeDuet 的会议和内容（实为 INFOCOM 2021 的小目标分块检测）、Reducto 的会议和作者（实为 SIGCOMM 2020，Li 等）、EuroSys 2019 那篇级联论文的 DOI 都是错的（已用 OpenAlex/Crossref 核对推翻）；那篇 EuroSys 2019 的论文没有核到，所以没有引用。
