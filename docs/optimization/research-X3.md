# 调研原始结果：X3

> 2026-12-23 调研（方向：X3）交回的原始结果，由汇总员转成 Markdown 存档，供以后查。
> 文字照录，没有改动，只把 JSON 的字段名换成小标题。汇总、排序和调研员之间的分歧见 [`docs/optimization-plan.md`](../optimization-plan.md)。
>
> 依据等级照抄调研员的标注：`measured` 写作“本项目实测”，`literature` 写作“公开资料”，`estimate` 写作“估算”。
> 标“本项目实测”的数字里，哪些是在板子上量的、哪些是 PC 上对已录数据的离线复算或模拟，以每条的“预期收益”“出处”里写的为准；调研员自己标成“估算”“推断”“没测”的地方也照录。

## 结论

这个方向上最值得做的两件事都不在 BPU 上：BPU 每核在每房间 15 帧/秒时只忙约 18%（core_ratio 0.13–0.27，背靠背同步推理单核 58–69 次/秒），两核流水和课桌区域第二遍都不值得做；每帧 37 毫秒也不是帧率卡在 13.6 的原因（处理超过 59.7 毫秒的帧占 0.1%，481 次“差 3 帧”里至少 276 次是节流规则对 A 的时间戳抖动敏感，至多 205 次是深度为 1 的槽位被覆盖）。一是把 kps_conf_min 从 0.25 提到 0.40：这条是我在 PC 上从已有记录复算的（回放的 2401 条有人记录逐帧坐姿对标注 90.6%→98.8%，“蹲或弯腰”150 帧→3 帧，零运行时代价）；二是 JPEG 解码改走板上的硬件解码器并直接出 NV12，厂商文档有逐帧喂入的接口，去掉的是实测的解码 10.3 毫秒加 NV12 转换 3.2 毫秒，预计每帧省 11–14 毫秒，但板子上没有量过。我没有设备访问，没有跑任何测试，没有改任何仓库文件；网页搜索工具限流，公开资料来自直接读厂商文档页、GitHub 仓库和厂商源码。

## 建议（6 条，按调研员给的顺序）

### 建议 1：把 B 的 kps_conf_min 从 0.25 提到 0.40（合适范围 0.35–0.45），这个阈值按姿态一致率选，不按门槛通过率选

**预期收益**：【离线实测：PC 上从已录下的结果复算，没有占板子】room1_full 866 个配对的人：GPU 判坐的帧里 BPU 也判坐 94.6%（583/616）→ 99.4%（612/616），站 247/247 → 245/247；对标注坐 92.9% → 97.3%，站 97.5% → 95.9%。room1_zone 1038 对：坐 94.3% → 98.3%，对标注坐 93.4% → 96.7%。整条回放里 B 实际发出的 2404 个人（离标注边界 1 秒以上的 1754 条坐姿记录）：逐帧坐姿对标注 90.6%（1589/1754）→ 98.8%（1733/1754），站 99.3% → 98.9%；标注为坐而 BPU 判成蹲或弯腰的帧 150 → 3。机理（实测）：0.25 时判成蹲或弯腰的 27 帧腿点分数中位 0.29；GPU 可见的膝盖里，BPU 分数 0.25–0.5 的只有 28% 落在 0.1 倍框高内，0.5–0.7 的 76%，0.7 以上的 98%。所以 BPU 的分数是有信息量的可靠度，不是 GPU 置信度的另一种刻度；下游只判断 c>0（posture.py 不读数值），不需要把两种置信度互相换算。代价（实测，回放记录）：每人可见点中位 16 → 14，17 点全可见 43.1% → 31.0%，2404 人里 8 人（0.3%）肩髋可见点少于 3 个、姿态会变成未知。没有运行时代价。0.25 处我复算的数字和 docs/benchmarks.md 第 5 节一致（94.6%、94.3%、73.0%）。

**依据等级**：本项目实测（调研员标注：measured）

**出处**：docs/benchmarks.md 第 4、5 节（0.25 处的基线，已复现）；b_edge/decoders.py:53-76（kps19_to_coco17：分数不高于阈值的点置为不可见）；b_edge/bridge_main.py:248-280（build_persons）；pc/activity/posture.py:5-6、259-261（只用 c>0 判断可见）；docs/design.md 3.2、3.4（kps_conf_min）、4.7（选法）。我跑的只读脚本放在仓库外 C:/temp/x3research.xFEmQJ/，命令形如 E:/edge_trio/.venv/Scripts/python.exe -B C:/temp/x3research.xFEmQJ/a4_posture_sweep.py E:/edge_trio room1_full room1_zone：a3_kps_sweep.py（门槛通过率、查准率、膝盖分数分段）、a4_posture_sweep.py（三个集的姿态一致率随阈值）、a5_live_relabel.py（data/e2e_replay/desk_walk_20261223_083244/obs.jsonl 逐帧重标）、a10_coverage.py（可见点数）。

**成本**：S

**风险**：阈值和评估用的是同一段录像，标注是模型输出的草稿（benchmarks 第 0 节），也没有躺姿样本，所以 0.40 是这段场景下的值，不是通用常数；到 0.60 以上坐姿一致率掉到 89.1%（坐→未知 51 帧），不能再往上提；自检的“基本可用”指示（17 点全可见）会下降；“关键点对 GPU”门槛不会因此通过（肩髋膝 84.7% → 83.5%），见第 4 条。退回：只是一个配置值（design.md 3.4 的 set_config kps_conf_min，默认值在 common/protocol.py 的 BConfig 和 --kps-conf-min）。

**怎么验证**：改默认值后先做两步。第一步不占板子：E:/edge_trio/.venv/Scripts/python.exe -m b_edge.selftest_bpu --results data/selftest_clips/<集>/bpu_results.jsonl，三个集各一次，“姿态一致”的坐应从 room1_full 1258/1298、room1_zone 1603/1662 明显上升。第二步占板子：重跑 scripts/replay_e2e.py --clip desk_walk --sit-min 60，再跑 scripts/replay_timeline.py，和改前的同一次回放（benchmarks 第 7 节）逐段对比：流水线里 58.34–60.77 秒那段“蹲或弯腰”应消失，其余标签段和久坐触发时刻（219.66 秒）不变或更贴近标注，用时统计里的“其他”应从 2 秒降到接近 0。

### 建议 2：JPEG 解码改走板上的硬件解码器，直接出 NV12 送进 BPU（去掉 cv2.imdecode 和 BGR→NV12）

**预期收益**：【估算：底数是本项目实测和厂商数字，板子上没有量过】去掉的是实测的两段：解码 10.3 毫秒（p95 11.2）和 BGR→NV12 转换 3.2 毫秒（960×540）；换成硬件解码（厂商：X3 上 1080p JPEG→NV12 4.4 毫秒、单核 CPU 17%，含一次 ROS 传递；960×540 没有公开数字）加一次约 0.5 毫秒的补边拷贝（把 540 行放进 960×544 的模型输入，估算）。783 KB 的管道传输（写入 0.6 加读入 0.83 毫秒，实测）也跟着消失。合计预计从 37.3 毫秒降到 24–26 毫秒，每帧省 11–14 毫秒（30–37%）；端到端 p50 54.5 毫秒预计到 43–46 毫秒；整板 CPU 每个房间约少 5 个点（13.5 毫秒 × 13.6 帧/秒 = 单核的 18%），两个房间约少 9 个点。

**依据等级**：估算（调研员标注：estimate）

**出处**：厂商文档（查阅）：Python 解码器 https://developer.d-robotics.cc/rdk_x_doc/Basic_Application/multi_media_sp_dev_api/RDK_X3/pydev_multimedia_api_x3/object_decoder —— decode(file, video_chn, decode_type, width, height)，decode_type 1–3 对应 H264/H265/MJPEG；set_img(img, chn, eos)“将单帧编码数据送入解码模块，并进行解码”，要求建通道时 file 置空；get_img；close。C 接口 https://developer.d-robotics.cc/rdk_x_doc/Basic_Application/multi_media_sp_dev_api/RDK_X3/cdev_multimedia_api_x3/decoder_api —— sp_start_decode 的 stream_file 传空字符串时用 sp_decoder_set_image 逐帧送；sp_decoder_get_image 返回“NV12 的 YUV 图像”，缓冲区大小为 宽×高×3/2。性能 https://github.com/D-Robotics/hobot_codec （X3：JPEG→NV12 解码 4.4 ms、CPU 17.0%、1080p 进 30.3 出 30.3；注意事项里写编解码要求宽高按 8 字节对齐）。C 示例 https://developer.d-robotics.cc/rdk_x_doc/Basic_Application/multi_media_sp_dev_api/RDK_X3/cdev_multimedia_api_x3/cdev_demo （解码→绑定 VPS→BPU）。第三方逐帧用法 https://blog.csdn.net/Zhaoxi_Li/article/details/148500812 （decode("", 0, 3, w, h) → set_img(bytes) → get_img()）。本项目实测：docs/board-notes.md 1.4（只验证过按文件解码，按帧喂入没试通）、1.2（“解码对厂商”131/140 = 93.6%）；docs/benchmarks.md 第 6、7 节；代码 b_edge/bridge_main.py:230-237（decode_jpeg）、688（to_nv12），b_edge/nv12.py:92-114，b_edge/bpu_server.cpp:517-555（输入内存）、682-698（从管道读入两个平面）；scripts/x3_probe/hwjpeg.py:26-38（当时的探测用的是带文件名的 decode）。

**成本**：M

**风险**：(1) 逐帧喂入在这块板上没跑过：当时对同一个文件反复调用带文件名的 decode() 会阻塞，这和文档一致（那是整段码流解码），不能说明 set_img 不行，但也说明不了它行。(2) 输出的色彩范围和色度位置未知（OpenCV 路径是演播室范围，board-notes 1.4），模型结果可能偏移；线索是厂商参照那条链路本来就是硬解后的 NV12，和我们 cv2 路径的关键点在肩髋上 93.6% 一致，但三米外逆光的小目标没有验证。(3) 540 不是 8 的倍数，可能要按 544 建通道，或者自己补 4 行。(4) Python 绑定可能不释放 GIL、要多拷一次 778 KB，两个房间同跑时会互相拖。(5) 实际耗时可能远大于 4.4 毫秒。退回：做成开关（例如 --decoder cv|hw），默认保持 cv2 路径；硬解不过门槛时还有一条便宜的备选——让 libjpeg-turbo 直接输出 YUV 平面，只省转换那 3.2 毫秒（估算，板上有没有这个库没有查）。

**怎么验证**：第一步只读探测（板上约 10 分钟，用板上 data/selftest_clips 里现成的 960×540 帧）：按文档的 set_img/get_img 逐帧喂 1800 张，量 p50/p95，和 cv2.imdecode 的 8.3–10.3 毫秒比；打印 Y 平面均值和 cv2 的灰度均值，并和 nv12.to_nv12 的输出逐字节比；高分别试 540 和 544；两个线程同时喂，看会不会互斥。量之前先记下 CPU 调频策略（/sys/devices/system/cpu/cpufreq/policy0/scaling_governor），厂商测 4.4 毫秒时锁了最高频。第二步：selftest_bpu.py 走硬解路径把三个集各跑一遍，对标注的检出（room1 1038/1045、room2 139/183）和关键点一致率（0.25 处 84.7%/86.0%）不能掉出噪声范围。第三步：scripts/replay_e2e.py 重跑 desk_walk，b_ms.total 的 p50 从 37.3 降到 27 以内算达到预期，status 的 cpu_pct 从 43–63% 下降。

### 建议 3：取帧规则改成对准目标帧率的时间栅格（不再拿上一帧的实际时间戳当基准），槽位深度从 1 改成 2

**预期收益**：【原因实测，收益估算】回放里 481 次“相邻两条有人记录差 3 帧”中间都没有空记录；槽位覆盖全段累计 205 次，所以至少 276 次（57%）是 due() 自己判的“不到时候”。A 的采集戳是读出时刻（a_edge/sources.py:111），相对 30 帧理想栅格的抖动标准差 8.0 毫秒（p1 −16.0、p99 +16.9），而规则只留了 7 毫秒余量：上一对的间隔 ≥77 毫秒时，下一对差 3 帧的概率从基线 9–12% 升到 69–73%。处理时间不是原因：b_ms.total 超过 59.7 毫秒的帧占 0.1%；481 次里只有 88 次是工作线程在上一帧采集 64 毫秒后还没空，其中还混着到达延迟（p99 64.6 毫秒、最大 178 毫秒）。这就是 benchmarks 第 10 节里“13.6 对 15.0 没有查原因”的答案。按事件数估算：栅格规则本身约 +6%（13.6 → 约 14.4 帧/秒），再加深度 2 的槽位约 +10%（→ 约 15.0）。这是 PC 顶替 A 的回放上的数；树莓派的戳也是读出时刻，但它的抖动没有量过，在真机上的收益未验证。

**依据等级**：估算（调研员标注：estimate）

**出处**：b_edge/bridge_main.py:190-205（due：tc − last_tc ≥ 1/target_fps − tol）、159-182（LatestSlot 只留一帧）、637-644（节流跳过不计 dropped）；a_edge/sources.py:84-111（文件源按 .ts 定节奏，返回 time.time()；相机源同样返回 cap.read() 之后的 time.time()）；docs/benchmarks.md 第 7、8、10 节；docs/design.md 4.1。我的只读脚本（命令形如 E:/edge_trio/.venv/Scripts/python.exe -B C:/temp/x3research.xFEmQJ/a2_replay.py E:/edge_trio/data/e2e_replay/desk_walk_20261223_083244）：a2_replay.py（15 秒之后槽位覆盖 193 次对差 3 帧 458 次；差 3 帧的概率按上一对间隔分段的表）、a8_phase.py（戳的抖动）、a9_gap3_paths.py（481 次中间都没有空记录）、a1_replay.py 的前半段（到达延迟、b_ms 分布）。a1_replay.py 在解析 status.jsonl 时抛了 ValueError，后半段没有输出，status 的数取自 a2。

**成本**：S

**风险**：栅格规则在工作线程迟到超过一个周期之后必须重新对齐，否则会连着补处理；源帧率不是目标帧率整数倍时选中的帧会变，但帧率仍是目标值；深度 2 的槽位让约 8% 的帧多等一个处理周期（约 37 毫秒），design.md 4.1“槽位里始终只留一帧，不排队”要同步改；dropped 的口径（design.md 3.4）要保留。tests/test_b_edge_bridge.py::test_throttle_with_the_measured_capture_beat 复现的 32/32/36 节拍下 15.00 帧/秒必须继续成立，并要加一个带抖动的用例。退回：两个改动各自是一个函数，可以单独回退。

**怎么验证**：占板子重跑 scripts/replay_e2e.py --clip desk_walk --sit-min 60，再用 a2/a9 的算法数一遍：差 3 帧的次数应从 481 降到 205 以内（只做栅格规则）或接近 0（加槽位）；status 里 room1 的帧率 p50 从 13.6 升到 14.4 或 15.0 左右；端到端 p95 不变或更好。再用真树莓派跑 scripts/smoke_e2e.py，和 board-notes 1.8 的 13.15 帧/秒、1.7 的 15.00 帧/秒比。

### 建议 4：“关键点对 GPU”门槛改成同时看查全率和查准率；design.md 4.7 里选 kps_conf_min 的规则改成按姿态一致率选

**预期收益**：【实测】现在的门槛把“被置为不可见”和“可见但位置错”都算未命中，所以阈值越低分越高：room1_full 原图上肩髋膝通过率在 0.25 处 84.7%、0.20 处 85.2%、0.15 处 86.1%、0.05 以下 88.9%，门槛（85%）只在阈值 ≤0.20 时过；而同一区间坐姿一致率（对 GPU）从 94.6% 掉到 89.4%（0.20）、84.4%（0.15）、47.4%（0）。design.md 4.7 写的“取让‘关键点对 GPU’通过率最高的值”会选到最低的阈值，和下游要的正好相反。改成“在所配阈值下同时报查全（命中数 / GPU 可见点）和查准（命中数 / GPU 可见且 BPU 可见的点）”之后，room1_full 在 0.40 处是查全 84.2%、查准 97.1%（0.25 处 86.0%、95.1%），room1_zone 更高，room2 仍然不过（参照不可靠，benchmarks 第 4 节）。收益是让门槛和阈值朝同一个方向，不再靠调低阈值换 PASS；它本身不提高检出率或一致率。

**依据等级**：本项目实测（调研员标注：measured）

**出处**：b_edge/selftest_bpu.py:110-113（BOX_SCORE_MIN、GPU_VIS_CONF、KPS_CONF_MIN）、376-404（gpu_compare：GPU 可见的点里 BPU 不可见或不在线内都只进 k_total/k_invisible，不区分）；docs/design.md 4.7 的门槛表和“kps_conf_min 在 M1 用 GPU 参照选定：在测试集上扫一遍，取让‘关键点对 GPU’通过率最高的值”；docs/benchmarks.md 第 1 节（FAIL 83.9% 对门槛 85%）；我的 a3_kps_sweep.py 输出（0.25 处的 84.7%/86.0% 与 benchmarks 第 4 节一致）。

**成本**：S

**风险**：看过结果再改门槛定义有“移动球门”的嫌疑，必须在 design.md 4.7 写明原定义为什么奖励低阈值，并在 gates.json 里新旧两个数并排给出。膝的查全率在任何阈值下都只有 50–57%（侧对坐姿两个模型不一致，没有人眼参照，benchmarks 第 4、10 节），所以退出码 0 仍然要等躺姿样本、厂商参照和人眼复核，这条改动不解决它。退回：门槛定义只是一个函数，旧口径可以同时保留。

**怎么验证**：三个集用 selftest_bpu.py --results 离线复算，同一份 bpu_results.jsonl 在 0.25 和 0.40 两个阈值下新旧口径并排写进 gates.json；再补 20 张左右侧对坐姿的人眼膝盖标注（benchmarks 第 10 节已列为缺口），判定膝上到底谁准——没有这一步，这条门槛对膝没有裁决力。

### 建议 5：把 build_persons 和记录组装里的逐点 Python 循环向量化

**预期收益**：【估算】有人的帧 post 是 4.0 毫秒（p95 5.9），空帧 0.03 毫秒；其中纯粹的映射、19→17 和裁剪在自检里只要 1.0 毫秒，所以约 3 毫秒是逐点取整（17 个点各三次 round）、逐框换算、跟踪和记录组装的 Python 开销。向量化预计每帧省 1–2 毫秒，占现在 37.3 毫秒的 3–5%；做了硬解之后它会占剩余时间的更大一块。能省多少没有量过。

**依据等级**：估算（调研员标注：estimate）

**出处**：b_edge/bridge_main.py:240-245（_keypoint）、248-280（build_persons）、697-717（post 的计时范围）；docs/benchmarks.md 第 6 节（映射 1.0 毫秒）、第 7 节（post 4.0/5.9）；docs/board-notes.md 1.4。

**成本**：S

**风险**：线上的字节不能变：坐标 0.1 像素、置信度 0.001 的取整规则和 tests/fixtures/obs_golden.json 的逐字节一致要保住；板上是 Python 3.10。退回：纯 Python 改动，逐函数回退。

**怎么验证**：板上对比 b_ms.post 的 p50/p95（现在 4.0/5.9）；对 data/selftest_clips/<集>/bpu_results.jsonl 里录下的模型输出，新旧两版 build_persons 产出的人、框、关键点逐字段相等；tests/test_b_edge_bridge.py 和协议黄金样本测试通过。

### 建议 6：先把 room2 漏掉的 44 帧在 BPU 输出里的分数记下来，再决定要不要给 room2 单独的框分数门槛

**预期收益**：【问题实测，收益未知】room2 对标注的检出 76.0%（139/183；背对 21/41、侧左 44/59、侧右 12/21）。自检在写结果之前就把分数低于 0.5 的框丢掉了，所以这 44 帧是“模型输出里分数 0.3–0.5”还是“根本没有输出”，现有数据答不了。如果是前者，给 room2 单独一个框门槛最多能把检出提高到 183/183，代价是空帧误检（≥0.5 时 2/1567）；如果是后者，调门槛没用，问题在机位（头被画面上沿切掉，benchmarks 第 2 节）。room1 不受影响：回放里线上发出的 2404 个框最低分 0.70（p1 0.74、p10 0.88），桥接本来没有框门槛，加 0.5 不丢任何东西。

**依据等级**：估算（调研员标注：estimate）

**出处**：docs/benchmarks.md 第 2 节；b_edge/selftest_bpu.py:110、315（BOX_SCORE_MIN 的过滤在写结果之前）；b_edge/bridge_main.py:262-272（build_persons 不按框分数过滤）；我的 a7_live_scores.py 输出（框分数最小 0.70；32 秒之后的“没人”时段 0 个误检）。

**成本**：S

**风险**：要占板子约 5 分钟（room2_full 一组自检，记录时不过滤分数）；room2 调低门槛会增加“有人”的误报；这一组下半身被桌子挡住，关键点和姿态评不了，只能看检出。退回：只是量测，不改线上行为。

**怎么验证**：自检加一个“记录全部框”的开关（门槛仍按 0.5 评），在 room2_full 上跑一遍，画出检出率和空帧误检随门槛的曲线；取空帧误检不超过约千分之一帧的最高检出点；如果 0.3–0.5 之间几乎没有漏检的人，就把这条路线关掉，记到 benchmarks 第 10 节。

## 不推荐的路线（10 条）

1. BPU 两核做双任务流水（厂商 dnn_benchmark_example 的 task_num=2）：一核背靠背同步推理就有 58–69 次/秒（data/selftest_clips/*/selftest_log.txt 的延迟表），每房间 15 帧/秒时 core_ratio 只有 0.13–0.27（benchmarks 第 7 节；两房间同跑 0.08–0.20，board-notes 1.7、1.8），两个房间本来就一核一个进程，厂商“一轮约 30 ms”折合每核 15 ms，和我们一核的 14.5–16 ms 一样（board-notes 1.2）；要等目标帧率超过每房间约 55 帧或每帧再加模型时才值得改协议。

2. 先裁出课桌区域放大再做一遍识别：实测对 BPU 没有用——1076 帧里只有裁剪才检出的 1 帧，人站起走出区域时反而丢 40 帧（benchmarks 第 3 节），而且线上 A 送来的已是 960 宽，区域放大后放进 960×544 的横向输入只放大 1.32 倍；真要做，最省是在解码后的帧上裁剪再走一次 INFER（约 15 毫秒推理加约 5 毫秒 CPU，估算），厂商节点里还有不改内存、只改 validShape 和地址偏移的裁剪（hobot_dnn 标签 tros_2.5.4 的 dnn_node/src/libdnn/easy_dnn/input_process.cpp），但它不放大，对检出没有帮助。

3. 零拷贝（hbmem 共享内存 → dnn 节点的 is_shared_mem_sub，https://developer.d-robotics.cc/tros_doc/tros_dev/zero_copy ）：省的只是管道里 783 KB 的拷贝（写入 0.6 加读入 0.83 毫秒）和 2.5 毫秒往返开销的一部分，要走厂商的 ROS 链路，而文档里的解码器接口本来就是拷进用户缓冲区；解码搬进 bpu_server 之后这部分大半自然消失，不值得单做。

4. 硬件缩放 VPS（https://developer.d-robotics.cc/rdk_x_doc/Basic_Application/multi_media_sp_dev_api/RDK_X3/cdev_multimedia_api_x3/vio_api ，输出宽 32 对齐）：线上两路都是 960×540，to_nv12 不缩放（scale 1.0，只补 2 行，design.md 4.4），没有缩放可以卸载；只有 1280×720 的静帧集才缩放（9.9 毫秒），那不是线上路径。

5. 硬件 JPEG 编码（Encoder）：只服务缩略图和 capture，缩略图默认关，capture 一次一张，省不到每帧路径上。

6. 把 CPU 锁在最高频或超频到 1.8 GHz（厂商发布说明里写了支持，https://developer.d-robotics.cc/rdk_doc ）：design.md 第 10 节规定不动系统配置，板上现在的调频策略也没有量过，给不出有依据的收益。

7. 把 A 的发送宽度从 960 降到 640 来省解码时间：960 宽解码 9.0 毫秒、640 宽 4.2 毫秒（board-notes 1.4），但模型输入还是 960×544，要多一次放大，而且三米外坐姿在 640 宽下的检出没有量过（GPU 在 1280 整帧上已经只有 84.2%，benchmarks 第 2 节），风险在准确率那边，也不在 X3 这边。

8. 换更小输入或别的关键点模型来缩短推理：板上可用的只有这一份人体关键点模型（board-notes 1.1、1.2），推理的 15 毫秒也不是瓶颈。

9. 继续试带文件名的 decode()（scripts/x3_probe/hwjpeg.py 的做法）：文档写明那是整段码流解码，阻塞是预期行为，逐帧要走 file 置空加 set_img。

10. 在 B 上同时开 SSD 取物体来用掉空闲的 BPU：SSD 的成本主要在 CPU 侧（letterbox 4.1 毫秒加解码 5.6 毫秒，board-notes 1.3），而且物体检测不在当前范围（design.md 第 0 节）。
