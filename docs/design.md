# 设计：两房间活动与安全看护（三设备视频流计算）

这是全体协作者共享的契约。改接口先改这份文件，再改代码。
事实性的板卡信息在 `board-notes.md`，这里不重复。
文中的数字分三种：标“实测”的来自板卡笔记或仓库里的测试；标“暂定”的是默认值，等实测来替换；标“示意”的只是例子里的数。

## 0. 当前范围（2026-12-22 收缩）

先跑通全链路，只做久坐提醒和用时统计。下面这些推后，跑通之后再按后面的章节补，评审时不为它们提意见：

- 跌倒检测、躺卧姿态、长时间无活动、床和沙发的区域标定（5.3、5.4 节里涉及的部分）。
- 换房间事件、多人。
- 第 7 节的大批录像和标注。现在用的是一组书桌样本：人坐在三米外的课桌前，6 帧，带 GPU 参照，存放在不入库的 `data/room_scale/` 下；以及已有的弯举片段。

现在要交付的：

- 姿态只分 坐、站、其他（蹲或弯腰、未知都算其他）。
- 事件只做久坐：姿态为坐持续 `sit.min_s` 就提醒（演示时可以调短，比如 60 秒）；起身之后计时清零，短于 `sit.break_s` 的打断不算。
- 用时统计：本次会话里坐、站各多长时间，在每个房间停留多长时间，仪表盘上显示。
- **端侧 A 的门控暂时不用。** 树莓派自带的检测器在三米坐姿下几乎认不出人（实测：88 次采样检出 1 次；同一批画面上 PC 的 GPU 模型每帧都检出），靠它决定发不发，这个最常见的场景就会一帧都不发。所以在久坐提醒和用时统计跑通之前，A 用 `raw` 模式持续发帧，B 按 `target_fps` 只取最新的一帧。门控的节省留到之后做，方向是：A 没看到人时保持低帧率（不是每秒一帧的保活），B 看到人之后通过控制信道让 A 提速，人走了再降回去。

BPU 主路线在三米坐姿下做到哪一步（2026-12-22，书桌样本 6 帧，人侧坐在三米外的课桌前、逆光，`data/room_scale/pi_desk_20261222/`，不入库）。**自检没有通过，退出码是 3**；能评的门槛都过了，评不了的照实记为 NOT RUN：

- `b_edge/selftest_bpu.py` 在板上跑过这组样本，记录在 `b_edge/selftest_out_desk/gates.json`（不入库，从板上拷回）：2 条 PASS、5 条 NOT RUN。
  - 关键点对 GPU **PASS**：GPU 可见的点里，BPU 的点落在 0.1 倍框高内的比例，肩、髋、膝 66/72 = 91.7%，17 点合计 161/168 = 95.8%（12 张图，含镜像）。解码自洽 **PASS**（114 个点，最大差 0.005 px）。
  - 检出对 GPU：总体 12/12，但这条是 **NOT RUN**，没有标注为躺的帧，躺的那一半评不了。
  - 基本可用 **NOT RUN**：GPU 参照在这组帧上全身 17 个点都 ≥ 0.5 的人是 0 个，要 20 个。BPU 的 17 个点在这 6 帧上全部可见，这只是参考指标，不是门槛。
  - 其余三条（解码对厂商、19→17 顺序、姿态一致）**NOT RUN**：没有厂商参照、没有人眼复核记录和背面视角、只有坐的帧（坐 12/12 一致，站和躺 0 个）。
- 25 张静帧那组（`b_edge/selftest_out/gates.json`）同样是 3：解码自洽、解码对厂商、关键点对 GPU 通过，19→17 顺序、基本可用、检出对 GPU、姿态一致评不了。
- 按现有素材退出码 0 到不了，要补：全身都在画面里的样本（≥ 20）、标注为躺的帧、站坐躺各 ≥ 10 个的姿态样本、≥ 5 张背面视角加人眼复核记录（`kps19_review.json`）。
- 耗时：人体模型单次同步推理 p50 15.6 毫秒；每帧各段的 p50 相加约 33 毫秒（解码 9.7、转换 3.3、推理 15.6、管道开销 3.3、后处理 1.3），都是 25 张静帧那组的实测（`board-notes.md` 1.2、1.4）。整帧的合计耗时没有单独量过，33 是各段相加；书桌这次运行的延迟表只打印在终端，没有留存。
- 改了 `pc/activity/posture.py` 之后不用占板子：`selftest_bpu.py --results <bpu_results.jsonl>` 在 PC 上从录下的结果复算不需要 BPU 的门禁（4.7 节）。

## 1. 要做什么

两块板子放在两个房间，各接一个摄像头，检测同一个人的姿态、动静、位置和活动；PC 把两个房间拼成一条时间线，识别久坐、跌倒、长时间无活动、换房间等事件，并以火柴人的方式实时展示。

它同时是任务书要求的三设备视频流计算系统：端侧设备 A（能力较弱）做初步计算后发给边缘侧设备 B（能力较强），B 上运行神经网络，PC 输出有价值的结果。

| 设备 | 角色 | 房间 | 做什么 |
|---|---|---|---|
| 树莓派 5 | 端侧 A | 房间 1（`room1`） | 采集；板载人体检测做门控，有人时才发帧，没人时每秒发一帧保活帧；缩到 960 宽的 JPEG 发给 B |
| RDK X3 | 边缘侧 B | 房间 2（`room2`） | 收 A 的帧，加本机相机；BPU 上跑人体关键点模型（同时给出人体框和关键点）；跟踪分配 ID；把结构化结果发给 PC |
| PC | 输出 | — | 对时、融合两个房间、识别活动、判定事件、时间线和统计、网页仪表盘、历史记录 |

**画面到哪里为止。** 默认配置下画面不离开板子：A 到 B 之间传的是压缩画面（同一局域网内），B 到 PC 之间只传关键点和框（每房间每秒几十 KB 量级，推断，未测）。下面三种情况画面会到 PC，都要显式开启：

- 仪表盘缩略图（`thumb`，默认关）；
- 截取房间背景照片（`capture`，一次一张）；
- 保底路线（第 4.6 节）：人体裁剪图（`gpu`）或缩放后的整帧（`gpu_frame`）。这时 B 到 PC 是每房间每秒几百 KB 到 MB 的量级（推断，未测）。

保底路线里 B 上的神经网络只剩 SSD：`gpu` 路线里它负责找人，`gpu_frame` 路线里它只低频取物体。“B 上运行神经网络”这一条在保底路线里是打了折扣的，走到哪条路线、打了多少折扣，报告里要照实写。

**适用范围。** 以单人为主。多人时只报各房间有没有人、各人的姿态和位置，不报换房间（第 5.3 节）。跌倒判定只在标定了床或沙发区域的房间生效；长时间无活动也只在标定了床或沙发区域的房间生效（第 5.3、5.4 节）。README 里“原始画面不离开板子”要按这几段改写。

## 2. 目录

```
a_edge/        端侧 A（树莓派）：edge_main.py、preprocess.py、cascade.py、sources.py（沿用上一版）
b_edge/        边缘侧 B（X3）：bridge_main.py、bpu.py、nv12.py、decoders.py、
               bpu_server/（C++ 推理小程序与构建脚本）、selftest_bpu.py
pc/            PC：pipeline.py、records.py、gpu_producer.py、fusion.py、timeline.py、app.py、power.py、history.py、
               activity/（posture.py、motion.py、location.py、room.py、events.py、filters.py、geometry.py）、
               reference_pose/（GPU 上的 YOLO11n-pose，评估与保底用）
common/        两端共享：protocol.py（线协议）、classes.py（类名表）、tracker.py（分配 ID）、config.py（本机配置读取）
dashboard/     网页仪表盘（单页，无构建步骤）
scripts/       部署、自检、基准、实验脚本；record_obs.py、replay_obs.py、gen_records.py、gen_synthetic.py；
               x3_probe/ 是板卡探测脚本
tests/         pytest；fixtures/ 里是线协议的黄金样本
data/          不入库：录像片段、录下的记录、GPU 参照、背景照片、区域标定（第 7 节）
docs/          本文件、板卡笔记、标注（dataset/）、实验数据与说明
```

## 3. 线协议

所有 JSON 都是 UTF-8、紧凑编码、键顺序固定。B→PC 的消息（`obs`、`thumb`、`crop`）和 PC→B 的请求带整数版本号 `v`，现在是 1；收到不认识的 `v` 就丢掉并计数。应答不带 `v`。A→B 的帧头沿用上一版，没有版本号：B 的解码器遇到不认识的键会报错（`common/protocol.py` 的 `decode_frame`），所以帧头只能加、不能改，加字段要 A、B 两边一起更新，扩展优先放在 `extra` 里。B→PC 这边解码时，多出来的键保留不动（向前兼容），缺必需的键或类型不对报 `ValueError`。

### 3.1 A → B：视频帧

ZMQ PUB/SUB，主题 `frame`，三段消息：主题、JSON 头、JPEG。线格式沿用上一版，不改。头字段见 `common/protocol.py` 的 `FrameHeader`（`seq`、`ts_capture`、`mode`、`w`、`h`、`jpeg_q`、`motion`、`a_proc_ms`、`extra`）。头里的 `w`、`h` 是相机原始分辨率（1280×720），不是 JPEG 的尺寸（960×540）。

行为上有一条新规定：

- **保活帧。** A 在 `cascade` 模式下没人时，每 `keepalive_s`（暂定 1.0 秒）照发一帧：整幅画面的 JPEG，头里 `extra.persons` 是空数组、`extra.keepalive` 是 `true`（`extra` 本来就是自由字典，线格式不变）。上一版的 `--keepalive` 按输入帧数计（`a_edge/edge_main.py:132–133`、`a_edge/preprocess.py:186–194`），要改成按秒计，并加上这个标记。
- 允许的模式只有 `cascade`（默认）和 `raw`（调试，以及实验 4、5 的对照）。`event` 靠运动门控，静止的人会从画面里消失；`privacy` 只发人体区域，坐标系对不上。这两个模式本项目不用。

A 的控制信道是端口加一的 REP socket（5556），命令 `set_mode`、`set_rate_limit`、`ping`，请求和应答都是 JSON，格式沿用上一版（应答带 `t_reply`、`mode`、`seq`、`echo`、`result`）。B 转发 PC 的命令（第 3.4 节），并用 `ping` 测 A−B 的时钟偏移（第 6 节）。

A 默认 `cascade` 模式，默认最大宽度 960。

### 3.2 B → PC：感知记录 `obs`

ZMQ PUB/SUB，主题 `obs`，两段消息：主题、JSON。B 每处理完一帧发一条；没人的记录最多每秒一条（`empty_fps`，暂定 1.0：上一条也是空记录且不到 1 秒的就不再发，看到人之后的第一条空记录立即发）。

```json
{
  "v": 1,
  "session": "9f2c1a7e",
  "room": "room1",
  "seq": 1234,
  "a_seq": 1180,
  "t_cap": 1797864003.4912,
  "t_proc": 1797864003.5312,
  "w": 960, "h": 540,
  "producer": "bpu",
  "a_mode": "cascade",
  "a_gate": true,
  "b_ms": {"dec": 9.0, "pipe": 2.1, "body": 21.4, "post": 1.2, "total": 35.0},
  "persons": [
    {"id": 3, "box": [120.5, 80.0, 400.2, 520.7], "score": 0.97,
     "kps": [[260.3,108.5,0.91],[246.1,104.2,0.88],[274.8,104.0,0.87],[232.0,109.4,0.72],[288.9,109.1,0.70],
             [214.6,166.0,0.93],[305.9,165.5,0.92],[199.8,268.4,0.85],[321.0,267.9,0.84],[189.5,368.2,0.79],
             [331.4,367.7,0.78],[231.2,301.0,0.86],[289.7,300.6,0.85],[226.0,411.3,0.80],[295.1,410.8,0.79],
             [222.4,515.6,0.74],[298.6,515.0,0.73]]}
  ],
  "objects": [{"cls": "chair", "box": [0.0, 300.0, 220.0, 540.0], "score": 0.81}]
}
```

（示例里的数字都是示意。）

| 字段 | 类型 | 含义 |
|---|---|---|
| `v` | int | 协议版本 |
| `session` | string | B 每次启动生成的随机标识（8 个十六进制字符）。`id` 和 `seq` 只在同一个 `(session, room)` 里有意义 |
| `room` | string | `room1` 是 A 的相机，`room2` 是 B 本机相机 |
| `seq` | int | B 上每个房间各自递增的帧号，只在同一 `session` 内递增；PC 用它统计丢帧 |
| `a_seq` | int 或 null | `room1` 专有：A 帧头里的 `seq`，PC 用它统计 A→B 这一跳的丢帧；`room2` 为 `null` |
| `t_cap` | number 或 null | 采集时刻，**B 的时钟**（秒，浮点）。`room1` 的值是 A 的 `ts_capture` 减去 B 测得的 `off_ab`（第 6 节）。B 没测到 `off_ab` 时写 `null` |
| `t_proc` | number | B 处理完这一条的时刻，B 的时钟 |
| `w`、`h` | int | 后面所有坐标参照的图像尺寸，取 **B 解码后那一帧的尺寸**（`room1` 是 960×540，`room2` 是相机分辨率）。不是 A 帧头的 `w`、`h`，也不是模型输入的 960×544 |
| `producer` | string | `bpu`：关键点来自 B 的 BPU 模型。`gpu`：走了保底路线里的裁剪图路线，B 只给了人体框，`persons[]` 里**没有 `kps` 键**，由 PC 的 `gpu_producer` 补上（第 4.6 节）。`gpu_frame`：走了整帧路线，B 给的 `persons` 只是占位，PC 的 `gpu_producer` 会整个换掉（第 4.6 节）。`gpu_ref`：离线生成的 GPU 参照记录，关键点是 PC 的 GPU 模型在整帧上算的，`persons[]` 自带完整的 `kps`（第 7 节），线上不会有这个取值 |
| `a_mode` | string 或 null | `room1` 专有，A 当时的模式；`room2` 为 `null` |
| `a_gate` | bool 或 null | `room1` 专有：A 的门控在这一帧有没有看到人（帧头 `extra.persons` 非空）。保活帧和宽限期内的帧是 `false`。`raw` 模式和 `room2` 为 `null`。它和 `persons` 一起用来量门控的漏检率（实验 7） |
| `b_ms` | object | B 端各阶段耗时（毫秒）：`dec` 解码、`pipe` 经管道把输入交给 `bpu_server` 并取回应答、`body` 人体模型、`post` 解码后的映射、跟踪和发记录。`total` 是工作线程处理这一帧的实测总耗时，不小于四段之和（排队、线程调度都算在里面）。这一帧跑了 SSD 才多一个 `ssd`。没跑的阶段为 `null` |
| `persons` | array | 检出的人，最多 `max_persons` 个。**空数组表示产生记录的一方在 `t_cap` 这一刻看到了画面、没看到人**（显式空记录） |
| `persons[].id` | int | `common/tracker.py` 分配的整数，从 1 起，同一 `(session, room)` 内不重复使用。tracker 的 `max_age_s` 和 PC 的 `person.lost_s`（见下）取同一个值，所以漏检保持期间人在 B 那边还是同一个 `id` |
| `persons[].box` | `[x1, y1, x2, y2]` | 人体框，坐标约定见下 |
| `persons[].score` | number | 0 到 1 |
| `persons[].kps` | array | 17 个关键点，见下。`producer` 为 `gpu`、`gpu_frame` 的记录里没有这个键 |
| `objects` | array | 物体检测跑过的帧才带，否则省略这个键。`cls` 是规范类名（见下），`box`、`score` 同上 |

**坐标约定**（`obs`、`thumb`、`crop` 里所有的框和点都适用）：

- 框写成 `[x1, y1, x2, y2]`，浮点像素，原点在左上，x 向右，y 向下，已经裁到图内（`0 ≤ x1 < x2 ≤ w`，`0 ≤ y1 < y2 ≤ h`）。
- 关键点 17 个，顺序是 鼻、左眼、右眼、左耳、右耳、左肩、右肩、左肘、右肘、左腕、右腕、左髋、右髋、左膝、右膝、左踝、右踝。左右是**人的**左右（COCO 的约定）。每项 `[x, y, c]`：`x`、`y` 是源图像素坐标（可见的点裁到图内），`c` 是置信度（0 到 1）。
- **看不见的关键点写成 `[-1.0, -1.0, 0.0]`。** 产生记录的一方负责把 `c` 低于阈值的点换成这个值，所以消费方只判断 `c > 0`。取 −1 而不是 0，是因为 (0, 0) 是合法的图内坐标。阈值按来源分开，因为 BPU 的 `c` 是热图得分的 sigmoid、GPU 的 `c` 是 YOLO 的关键点置信度，两个分布没有对齐过：B 这边用 `kps_conf_min`（B 的配置，暂定 0.25，M1 用 GPU 参照选定，见 4.7），PC 这边用 `kps_conf_min_gpu`（PC 的配置，暂定 0.25）。

**类名表**（`common/classes.py`，`obs` 和标注都用它）：

- 规范类名用 COCO 的写法：小写英文、空格分词，如 `person`、`chair`、`bed`、`dining table`、`potted plant`、`tv`、`bottle`。只有一处不同：`sofa`（COCO 叫 `couch`）。
- VOC 到规范类名：`diningtable` → `dining table`，`tvmonitor` → `tv`，`pottedplant` → `potted plant`，`aeroplane` → `airplane`，`motorbike` → `motorcycle`，其余同名。表外的名字原样通过（转小写、下划线换空格）。
- 主路线的 `objects` 只会出现 `person`、`chair`、`sofa`、`potted plant`、`tv`、`bottle`（SSD 的 VOC 20 类里室内用得上的，`board-notes.md` 1.3）。主路线**没有检测床的模型**，`bed` 只会出现在 `gpu_ref` 记录里；“床上”靠区域标定（第 5.4 节）。

**没人、漏检和未知是三回事**：

- `persons` 为空数组 = 这一条记录里没看到人（显式空记录）。B 每收到一帧都照常跑完整个通路，包括 A 的保活帧，所以空记录是产生记录的一方自己看了画面得出的结论，B 照原样发，不去抖。
- **去抖由 PC 做。** 从最后一次看到人（非空记录）起，不到 `person.lost_s`（暂定 2.0 秒）的空记录都算**漏检**：保持上一次的姿态、动静、位置和历史，计时不打断，也不算离开房间。超过 `person.lost_s` 还没再看到人，才算**没人**，那一刻才清计时。`person.lost_s` 按 `t_cap` 累计（`t_cap` 为 `null` 时按接收时刻）。
  - 为什么要这个中间态：4.7 的验收门槛允许 BPU 漏掉 10% 的帧、躺姿漏掉 20%。一条空记录就清零的话，静止的人攒不够 1800 秒，跌倒中间漏一帧就把“此前是站立”的历史清掉了。
  - 已知的局限：保活节奏（每秒一条记录）下，两条连续的空记录就会判成没人。门控漏检和模型漏检同时发生时，仪表盘会在这个人和没人之间来回。M2 用数据决定要不要把 `person.lost_s` 调大。
- 一个房间超过 `offline_s`（暂定 3.0 秒，三倍保活间隔）没有任何记录 = **未知**（失联）：可能是 A 或 Wi-Fi 掉了、B 重启了。PC 显示“无信号”，不当作没人。
- PC 只把去抖后的没人当作没人。未知期间不判定任何事件（第 5.3 节）。门控漏掉的人（`a_gate` 为 `false` 而 `persons` 非空）只会以保活的节奏（每秒一条）出现在记录里。

### 3.3 B → PC：缩略图 `thumb` 和裁剪图 `crop`

都是三段消息（主题、JSON 头、JPEG），和 `obs` 在同一个 PUB socket 上。示例里的数字都是示意。

**`thumb`**：头 `{v, session, room, seq, t_cap, w, h}`。PC 用 `set_config` 打开 `thumbs` 之后才发，默认关闭；受 `thumb_fps`（暂定 1.0）和 `thumb_w`（暂定 320）限制。由 `obs` 同一帧等比缩小得到，头里的 `w`、`h` 是缩略图自己的尺寸；缩略图坐标 = `obs` 坐标 × `w` / `obs` 的 `w`。用途是仪表盘的背景和调试，不参与分析。

**`crop`**：保底路线用（第 4.6 节），只在 `producer` 为 `gpu` 或 `gpu_frame` 的房间发，在同一个 `(room, seq)` 的 `obs` **之前**发出：

- `gpu` 路线：每个检出的人一条，头里带 `id`。
- `gpu_frame` 路线：每个处理过的帧一条整帧，`id` 为 `null`，`crop` 是整幅 `[0, 0, w, h]`（`w`、`h` 是 `obs` 的），长边缩到 `frame_long_side`（暂定 640，以 GPU 模型的实际输入尺寸为准），最多每秒 `gpu_frame_fps` 条（暂定 5.0）。

```json
{"v":1,"session":"9f2c1a7e","room":"room1","seq":1234,"t_cap":1797864003.4912,
 "id":3,"crop":[50.6,0.0,470.1,540.0],"w":248,"h":320,"jpeg_q":80}
```

- `crop`：这块 JPEG 在 `obs` 坐标系里覆盖的矩形。`gpu` 路线里是人体框四边各扩 `crop_pad_frac`（暂定 0.25），再裁到图内。上面这条就是 3.2 示例里那个人的裁剪图。
- `w`、`h`：JPEG 自己的尺寸（`gpu` 路线长边缩到 `crop_long_side`，暂定 320；宽高都取偶数）。
- 换回 `obs` 坐标：`x_obs = crop[0] + x_jpeg × (crop[2] − crop[0]) / w`，y 同理。

### 3.4 PC → B：控制

REP socket，端口 5558，JSON 请求、JSON 应答。B 在单独的线程里应答，推理再慢也不耽误对时和状态查询。不认识的命令回 `{"ok":false,"error":"unknown cmd"}`，不让 REP 卡死。

| 请求 | 应答 |
|---|---|
| `{"cmd":"ping","v":1,"t0":…}` | `{"ok":true,"t_reply":…}`。PC 用 NTP 的做法估计 `off_bp`（第 6 节） |
| `{"cmd":"status","v":1}` | 见下 |
| `{"cmd":"set_config","v":1,"arg":{…}}` | `{"ok":true,"config":{…完整的当前配置…}}`。只改给出的键 |
| `{"cmd":"set_a_mode","v":1,"arg":{"mode":"cascade"}}` | 转发给 A。只放行 `cascade` 和 `raw`；其他回 `{"ok":false,"error":"mode not allowed: event"}`，不转发。成功：`{"ok":true,"result":"ok","mode":"cascade"}` |
| `{"cmd":"set_rate_limit","v":1,"arg":{"kb_per_s":0}}` | 转发给 A，数值原样放进 A 的 `kbps` 字段。`kb_per_s` 的单位是 KB/s（1 KB = 1024 字节），0 是不限。A 的代码里参数名叫 `kbps` 但按 KB/s 处理（`a_edge/edge_main.py:209–218`），转发时不要再乘或除 8 |
| `{"cmd":"capture","v":1,"arg":{"room":"room2"}}` | `{"ok":true,"room":"room2","w":960,"h":540,"t_cap":…,"jpeg_b64":"…"}`。取这个房间最近解码的一帧（`obs` 的尺寸和视场，质量 85）编成 JPEG 放在应答里，B 不落盘。`room1` 在门控静默时靠保活帧，最多旧 1–2 秒；超过 `offline_s` 没有帧就回 `{"ok":false,"error":"no frame"}` |

`set_config` 的键（都是可选的，没给的保持不变）：

| 键 | 类型 | 含义 | 默认 |
|---|---|---|---|
| `producer` | `{"room1":"bpu","room2":"bpu"}` | 每个房间各自选 `bpu`、`gpu` 或 `gpu_frame`（第 4.6 节） | 都是 `bpu` |
| `objects` | bool | 要不要跑 SSD 取物体 | true |
| `objects_every_s` | number | `bpu`、`gpu_frame` 模式下 SSD 取物体的间隔（秒）；`gpu` 模式下 SSD 每帧都跑 | 1.0 |
| `thumbs` | bool | 发不发缩略图 | false |
| `thumb_fps`、`thumb_w` | number、int | 缩略图的帧率和宽度 | 1.0、320 |
| `max_persons` | int | 每条记录最多带几个人 | 6 |
| `target_fps` | `{"room1":15,"room2":15}` | 每个房间的目标帧率，工作线程按它节流（第 4.1 节）。`gpu_frame` 模式下实际帧率是它和 `gpu_frame_fps` 里小的那个 | 15 |
| `gpu_frame_fps`、`frame_long_side` | number、int | 整帧路线的帧率和整帧的长边 | 5.0、640 |
| `crop_long_side`、`crop_pad_frac` | int、number | 裁剪图的长边和扩边比例 | 320、0.25 |
| `kps_conf_min` | number | B 这边：低于它的 BPU 关键点置为不可见 | 0.25 |

`status` 的应答：

```json
{"ok":true,"running":true,"session":"9f2c1a7e","uptime_s":123.4,
 "rooms":{
   "room1":{"producer":"bpu","fps":14.8,"dropped":3,"seq":1234,"rx_kb_per_s":612.0,
            "a_last_frame_age_s":0.03,
            "ms_p50":{"dec":9.0,"pipe":2.1,"body":21.4,"post":1.2,"total":35.0},
            "ms_p95":{"dec":12.0,"pipe":3.0,"body":27.0,"post":2.0,"total":46.0}},
   "room2":{"producer":"bpu","fps":15.0,"dropped":0,"seq":1200,"rx_kb_per_s":598.0,
            "ms_p50":{…},"ms_p95":{…}}},
 "cpu_pct":78.5,
 "bpu":{"core_ratio":[0.31,0.28],"restarts":0},
 "a_mode":"cascade","a_reachable":true,"off_ab":-0.0123,"off_ab_age_s":12.4,
 "config":{…}}
```

- 所有速率和耗时的统计窗口是 `stat_window_s`（暂定 10 秒）。
- `rooms.<room>.fps`：这个房间的工作线程在窗口里处理的帧数除以窗口秒数，不管有没有发记录。`dropped`：工作线程忙不过来时被“只取最新帧”跳过的帧数（第 4.1 节）；按 `target_fps` 节流跳过的不算。
- `rx_kb_per_s`：窗口里这个房间的输入码率（KB/s，1024 字节）。`room1` 是从 A 收到的字节（帧头加 JPEG），`room2` 是从相机读到的字节。
- `ms_p50`、`ms_p95`：和 `obs` 的 `b_ms` **同名同义**（`dec`、`pipe`、`body`、`post`、`total`，跑了 SSD 的帧另有 `ssd`）。
- `a_last_frame_age_s`：A 的最后一帧到达 B 是几秒前，从没收到过为 `null`。`a_reachable`：最近 `a_probe_every_s`（暂定 10 秒）内 `ping` A 成功过。两者只出现在 `room1`。
- `cpu_pct`：整块板子在窗口里的 CPU 忙碌百分比（0–100，四个核平均，读 `/proc/stat`；`bpu_server` 是独立进程，只算桥接进程会漏掉它们）。
- `bpu.core_ratio`：`[核 0, 核 1]`，各是 0 到 1 的比例，读自 `/sys/devices/system/bpu/bpu{0,1}/ratio`。这个文件的满量程是多少没测过，M1 第一次带负载时核对后再定换算。`bpu.restarts`：两个 `bpu_server` 启动以来被重启的总次数。
- `off_ab`：A−B 的时钟偏移，单位秒，符号见第 6 节；`off_ab_age_s` 是它测出来到现在过了几秒，没测到为 `null`。

### 3.5 端口

树莓派：5555（帧）、5556（控制）。X3：5557（`obs`、`thumb`、`crop`）、5558（控制）。

### 3.6 契约的代码形态和工具

契约的机器可读形式是 `common/protocol.py`，M0 先落它，别的模块才能照着并行开工：

- `ObsRecord`、`Person`、`Object`（名字以实现为准）和 `obs`/`thumb`/`crop` 的 dataclass 与 `encode`/`decode`；控制信道的请求和应答同样各有一组。`common/` 在 PC（3.12）和 X3（3.10）两边都要能导入：用 `from __future__ import annotations`，不用 3.10 没有的语法。
- `common/protocol.py` 现有模块说明里“A 的时间戳从不与 B 的时钟比较”（`common/protocol.py:25–29`）和 `TOPIC_CONTROL` 的 PUB/SUB “ctl” 主题（`common/protocol.py:40`）是上一版的，和第 3.1、6 节矛盾，删掉；A 的控制信道就是 REP 加 JSON。
- `common/tracker.py`：按 IoU 匹配的跟踪器，`update(boxes, t)` 返回带 `id` 的框；`max_age_s` 和 `person.lost_s` 取同一个值。B 和 PC 都用它，M0 就要有（`gen_records.py` 要用）。
- 黄金样本：把 3.2 示例的值原样存成 `tests/fixtures/obs_golden.json`（紧凑编码），控制的请求和应答各存一份。测试断言 `decode(encode(x)) == x`，且 `encode` 的字节输出和文件逐字节相同。`pytest` 里从此有 `obs` 的往返测试（现在 `tests/` 里没有一处出现 `obs`）。
- 录制、回放、生成，都在 `scripts/` 下：
  - `record_obs.py --connect tcp://<x3>:5557 --out <文件>.jsonl`：把 5557 上的所有主题连接收时刻记下来（每行一条：主题、接收时刻、各段 base64）。
  - `replay_obs.py --file <文件>.jsonl --bind tcp://127.0.0.1:5557`：按录制时的**接收时刻**定间隔原速重发，消息内容原样保留。不用 `t_cap` 定间隔，因为 room1 的 `t_cap` 可能是 `null`。PC 端不占板子就能跑。
  - `gen_records.py --video <片段> --room <房间> --out <文件>.jsonl [--fps 15] [--drop 0] [--miss 0]`：对一段录像跑 GPU 姿态模型和 `common/tracker.py`，生成 `producer` 为 `gpu_ref` 的记录。`--fps` 是抽帧率，默认 15（等于 `target_fps`），让参照记录的节奏和线上一致；`--drop` 按比例随机丢掉记录，模拟处理不过来；`--miss` 按比例把非空记录换成空记录，模拟漏检。它就是第 7 节的 GPU 参照。
  - `gen_synthetic.py`：合成记录（火柴人在两个房间之间走动，可设帧率、丢帧、空记录、未知区间），给 PC 端的单元测试用。

## 4. B 上的 BPU 通路

这是全项目风险最高的一环，所以排最前面做。目标：从 Python 稳定地拿到人体框和 17 个关键点，并且知道每次推理用的是哪个 BPU 核。

### 4.1 进程模型

```
bridge_main.py（一个 Python 进程）
├─ 收帧：SUB 5555（room1，一个线程）；本机相机（room2，一个线程）。每个房间一个“只留最新一帧”的槽位
├─ 工作线程，每个房间一个：解码 → to_nv12 → INFER → 映射回源图 → 跟踪 → 发 obs / thumb / crop
│    room1 用 bpu_server --core 0，room2 用 bpu_server --core 1
├─ SSD 线程：Python 绑定跑 ssd_mobilenetv1，只加载一个模型对象，各工作线程把请求排给它
├─ 看护线程：拉起、看护、重拉两个 bpu_server（bpu.py）
└─ 控制线程：REP 5558；周期探测 A 的时钟和存活
bpu_server（两个 C++ 进程）：各加载一份人体关键点模型，各自同步推理，一问一答
```

- **一核一进程。** 核号在厂商栈里是每次推理的参数，不是加载模型时的属性（`board-notes.md` 1.2）。一个一问一答的子进程同一时刻只能跑一次推理，两个房间共用它只能串行，所以每个核一个进程、各加载一份模型、各自同步。
- **SSD 不进人体模型的队列。** `ssd_mobilenetv1` 用 Python 绑定在独立线程里跑（已验证，实测 7.3 ms）。全进程只有这一个 SSD 线程、这一个模型对象，工作线程把请求排给它，串行执行：两个房间各 15 帧/秒时每秒 30 次、约 220 毫秒，占这个线程两成多时间。`bpu` 模式下它低频取物体；`gpu` 模式下它每帧给人体检出（4.6 节）；`gpu_frame` 模式下它低频取物体。这样做是因为板卡笔记只实测过两个**进程**并行跑 SSD（`board-notes.md` 1.1），同一个进程里两个线程并发调用 `pyeasy_dnn` 是否安全没有测过；M1 可以测“每个线程各加载一份模型并发调用”，测过正确、延迟不叠加，才允许改。
- **帧率。** 每个房间有目标帧率 `target_fps`（暂定 15）。定它的式子：目标帧率 = min(源帧率，1000 / 该房间 `b_ms.total` 的 p95)。M1 的延迟表出来后按式子重定。工作线程按它**主动节流**，以帧的采集时刻为基准：手头这帧的采集时刻比上一帧处理过的晚不到 `1 / target_fps`（减 2 毫秒容差）就跳过它、等更新的帧。在此基础上做完一帧才去槽位取**最新**的一帧，槽位里始终只留一帧，不排队。节流跳过的帧是设计内的，不计数；工作线程忙不过来而被跳过的帧计入 `status` 里的 `dropped`。
- **控制信道单独线程**，见 3.4。
- 先做一问一答。现在这个 stdio 协议下，Python 发出下一条 `INFER` 之前必须读完上一条的应答，一个进程同一时刻只有一个任务在飞。以后要在单核上做流水，得给协议加请求编号、改成异步，到时再改协议；它不是不改协议就能用的后手。

### 4.2 `bpu_server` 的命令

`b_edge/bpu_server/bpu_server.cpp`：从标准输入读一行命令，往标准输出写一行 JSON 应答（`INFER` 另带二进制）。

| 命令 | 应答 |
|---|---|
| `LOAD <模型路径> <核号 0\|1>\n` | `{"ok":true,"outputs":[…]}`。`outputs` 是每个输出张量的数据类型、形状、对齐后的形状、量化的 scale 和 shift。失败则打印错误并以非零码退出 |
| `INFO\n` | 同 `LOAD` 应答里的 `outputs` |
| `INFER <宽> <高> <跨度> <字节数>\n`，紧跟着原始 NV12：一块里先是 Y 平面 `高` 行、再是 UV 平面 `高/2` 行，每行 `跨度` 字节 | `{"ms":21.4,"boxes":[[l,t,r,b,score],…],"kps":[[[x,y,score],…19 项],…]}`。坐标是 960×544 模型输入图上的像素。`kps` 的 19 个点按模型输出的原顺序给出，19→17 的选择在 Python 里做 |
| `INFER … raw`（同上，行末多一个 `raw`） | `{"ms":…,"bytes":[…]}`，紧跟着各输出张量的原始字节。只给自检和 `scripts/x3_probe/` 用，桥接程序不用 |
| 出错 | 一行 `{"error":"…"}`，继续服务，不退出 |

- **解码在进程内做。** 原始关键点张量按笔记里的形状 (30,16,16,57) int32 算是 1.75 MB（按形状推算，对齐后可能更大），每次都经管道搬回 Python 太重；解码是固定的厂商算法，在 C++ 里做一次，应答只剩几 KB。19→17 的选择留在 Python，是因为上游没有写明映射（第 4.7 节要用叠图确认），改表不必重新编译。
- **核号**在进程启动时定下，之后每次推理都带在 `hbDNNInferCtrlParam` 里。推理因参数被拒（`HB_DNN_INVALID_ARGUMENT`）时直接报错，不许像厂商节点那样悄悄换默认参数重试（`dnn_node_impl.cpp:383–396`），否则“绑核”名存实亡。
- **内部走法二选一**，由 4.5 的冒烟决定，命令和应答不变：直接调 libdnn 的 C 接口；或继承厂商的 `DnnNode`（像 `dnn_benchmark_example` 那样），stdio 只是外壳。
- `b_edge/bpu.py`：`BpuServer` 类，提供 `load`、`info`、`infer_body`（返回 `(boxes, kps)`，模型输入坐标系）。

### 4.3 生命周期与构建

- `bpu.py` 的看护线程启动两个子进程，各发 `LOAD`，都成功桥接程序才开始收帧。
- 子进程一启动就设 `PR_SET_PDEATHSIG`（SIGTERM）。这个信号绑定的是**创建子进程的那个线程**，不是进程：那个线程一退出，信号就发出（`PR_SET_PDEATHSIG(2const)` 的 CAVEATS）。所以拉起和重拉都在同一个长期存活的看护线程里做，工作线程和控制线程不许顺手拉起子进程；否则看护线程先退出的话，子进程就不再跟着父进程退出，会一直占着 BPU。子进程设完信号后检查 `getppid()`：已经不是桥接进程就自己退出。`bpu.py` 另在 `atexit` 里收尾。
- 看护线程从子进程的 stdout 读到 EOF（崩溃或被杀）：隔 1 秒重新拉起并重新 `LOAD`，次数记在 `status` 的 `bpu.restarts`；期间该房间的帧丢进 `dropped`。
- 启动前检查板上有残留的 `bpu_server` 就报错退出，并打印 `pkill -f 'bpu_server[.]'`，不自动杀：可能是别的协作者在用板子（第 10 节）。
- 编译：`b_edge/bpu_server/build.sh` 由部署脚本 `scripts/deploy_x3.sh` 执行，不在启动时执行。可执行文件不存在时 `bpu.py` 报错退出并提示构建命令；`pc/power.py` 启动 B 之前先检查它在不在。

### 4.4 预处理与坐标映射

- `b_edge/nv12.py`：`to_nv12(bgr, 960, 544)` 返回 `(nv12, scale, pad_x, pad_y)`：等比缩放、居中补边、BGR 转 NV12、行补齐到 16 字节的倍数（`board-notes.md` 1.1）。960×540 的输入 `scale = 1.0`、`pad_x = 0`、`pad_y = 2`。
- `b_edge/decoders.py`：`to_source(points, scale, pad_x, pad_y)` 把模型输入图上的坐标换回源图并裁到图内（`x_src = (x − pad_x) / scale`）；`KPS19_TO_COCO17` 是 19→17 的下标表（4.7 节确认后填）；`decode_ssd`（softmax、先验框解码、非极大值抑制）。**映射回源图这一步只在这里做**，别处不许各算各的。
- `obs` 的 `w`、`h` 取 B 解码后那一帧的尺寸。
- room2 的相机：`/dev/video8`，960×540、MJPG、30 fps（相机支持的格式，实测）。选它是因为 960 宽的 JPEG 解码实测 9.0 ms，720p 是 19.9 ms，而且和 room1 解码后的尺寸一样。

### 4.5 C 接口的已知事实和第一步冒烟

已知事实全部来自读上游源码（`hobot_dnn` 标签 `tros_2.5.4`，就是板上这版），**没有一条在板上跑通过**（`board-notes.md` 1.2）：

- 取模型句柄要先 `hbDNNGetModelNameList` 再 `hbDNNGetModelHandle`；每次推理都要新建任务，一个任务不能重复用。
- NV12 输入按 Y、UV 两个独立平面传，要求 `y_stride == uv_stride`，地址 16 字节对齐。
- 厂商基准程序 `dnn_benchmark_example` 用 `task_num = 2`、两个任务交替用两个核，一轮约 30 ms（实测）。这是流水线的吞吐，不是单次同步推理的延迟，不能当成单核的数字。

M0 的冒烟，一天内出结果（要占板，提前排时间）：

1. 一个 C++ 源文件，照厂商 `easy_dnn` 的顺序：初始化 → 取名 → 取句柄 → 打印输入输出张量属性 → 把厂商自带的 `test0.jpg` 缩放补边成 960×544 的 NV12、按对齐要求分配输入输出内存 → 推理一帧 → 打印三个输出的头几个数值和耗时。连续推理 100 次不崩。
2. 同一天试编一个继承 `DnnNode` 的小节点（照 `dnn_benchmark_example` 的写法），只需编译通过、能加载模型。代价是编译和运行都要先 `source /opt/tros/humble/setup.bash`。
3. 决定：第 1 步通过就走 C 接口；第 1 步一天内过不了而第 2 步能编过，就走 `DnnNode`；两条都不通，M1 直接做保底路线（先 `gpu`，SSD 找人达不到门槛就 `gpu_frame`，见 4.6），BPU 通路留作后续。

### 4.6 保底路线：两条，按顺序退

哪个房间走哪条路线用 `set_config` 的 `producer` 按房间分别切。顺序是：BPU 的门槛（4.7）不过，先修；修不动就退到 `gpu`；`gpu` 自己的门槛不过，再退到 `gpu_frame`。两条路线里 B 都是通路的一环，PC 端都经 `pc/gpu_producer.py`，应用和界面不变。

**第一条 `gpu`：B 的 SSD 找人，裁剪图给 PC。**

- **B 这边**：解码后每帧通过 SSD 线程检测人体（这是这条路线里 B 上跑的神经网络），用 `common/tracker.py` 分配 ID，和主路线同一套 ID 规则。按 3.3 裁出每个人的裁剪图发 `crop`，然后发一条 `producer` 为 `gpu` 的 `obs`：`persons` 里每个人的 `box`、`score` 来自 SSD，没有 `kps` 键；`objects` 照常；没人的记录照常发（`persons` 为空）。
- **PC 这边** `pc/gpu_producer.py`（在 `pc/pipeline.py` 里、解析记录之前）：只处理 `producer` 为 `gpu` 的记录，别的取值原样通过。按 `(session, room, seq, id)` 配上 `crop`（B 先发 `crop` 再发 `obs`，同一个 socket 上不会乱序；最多再等 `gpu_join_ms`，暂定 100），对每张裁剪图跑 `pc/reference_pose` 的 YOLO11n-pose，取中心离裁剪图中心最近的那个人，把框和关键点换回 `obs` 坐标、裁到图内、按 `kps_conf_min_gpu` 置不可见点，补进记录。没等到裁剪图、或 GPU 没检出人的人：保留 B 给的框和 ID，`kps` 写成 17 个不可见点，计入 `gpu_miss`。**人已经带了 `kps` 的记录一律不动**，免得哪天有人把带关键点的记录误标成 `gpu`，被改写成一片不可见点。
- **带宽**：每房间每人每秒 150–300 KB（按 320 像素、质量 80 的裁剪图估算，推断，未测，M1 实测）。

**第二条 `gpu_frame`：B 发整帧，PC 自己找人和算姿态。** SSD 是在 300×300 的 VOC 模型上找人的，躺姿可能漏得多，所以给它也留一条退路。

- **B 这边**：解码后把整帧长边缩到 `frame_long_side`，按 3.3 发一条 `crop`（`id` 为 `null`，`crop` 是整幅），最多每秒 `gpu_frame_fps` 条；然后照发一条 `producer` 为 `gpu_frame` 的 `obs`，`persons` 里仍是 SSD 的框（没有 `kps`），只是占位。SSD 低频取物体照常。
- **PC 这边**：`gpu_producer` 收到 `gpu_frame` 记录时，丢掉骨架里的 `persons`，在整帧 `crop` 上跑 YOLO11n-pose 检测加姿态，再跑自己的 `common/tracker.py` 实例（每个 `(session, room)` 一个）分配 ID，把结果换回 `obs` 坐标、裁到图内、按 `kps_conf_min_gpu` 置不可见点，填进 `persons`。没人的整帧就是空数组。没等到整帧就丢掉这条记录并计 `gpu_drop`，不能当成没人。
- **带宽**：640 像素长边、质量 80 的整帧按每帧 40–80 KB 估（推断，未测），5 帧/秒时每房间每秒 200–400 KB。
- **打折扣的地方**：这条路线里 B 上的神经网络只剩低频的 SSD 物体检测，找人和姿态都在 PC 上，“B 上运行神经网络”这一条基本只剩名义（第 1 节）。它的姿态质量就是上一版架构（树莓派直连 PC）的水平，实验 5 会量。

两条路线共同的几条：

- 人体画面会到 PC（第 1 节）。
- `pc/records.py` 对缺 `kps` 的人也补 17 个不可见点，这样任何绕过 `gpu_producer` 直接读 `obs` 的消费者都不会崩。但只有 `gpu_producer` 之后的记录才是完整的：`gpu_frame` 骨架里的 `persons` 是占位的，不经过它不要拿去用。
- PC 这半边和 `scripts/gen_records.py` 共用 GPU 姿态模型和跟踪器，后者又是实验 2 的参照和实验 5 的对照，所以它是 M1 的交付物，不是出事才做的事。两条路线各自的门槛在 4.7。
- M1 要在板上实测的一件事：SSD 线程在工作线程同时等 `INFER` 的时候稳不稳定（结果对不对、延迟有没有叠加）。同一个进程里两个线程各加载一份模型并发调用 `pyeasy_dnn` 是可选项，测过了才允许改成那样（4.1 节）。

### 4.7 验收门槛 `b_edge/selftest_bpu.py`

在板上跑，退出码 0 表示通过，意思是它负责的 7 条门槛这一次全部评了且全过；1 = 有门槛不过；3 = 没有不过的，但有门槛评不了，**不算通过**；2 = 跑不起来。每次运行的门禁记录是 `<out>/gates.json`，第一项是退出码，后面是各条门槛的 PASS / FAIL / NOT RUN 和说明（2026-12-22 之前的两份记录没有退出码这一项）。`--results <bpu_results.jsonl>` 在 PC 上从录下的结果复算不需要 BPU 的那几条门禁，写成 `gates_offline.json`，用来在改了 `pc/activity/posture.py` 之后重评“姿态一致”而不用占板子；解码自洽和 19→17 顺序（镜像配对那一半）评不了，所以离线的退出码永远是 3。`scripts/deploy_x3.sh` 把 `b_edge/selftest_out*/` 拷回 PC，`--out` 取别的名字门禁记录就会留在板上。测试集是第 7 节的片段每个场景抽帧（每秒 2 帧），GPU 参照由 `scripts/gen_records.py` 生成。

| 门槛 | 怎么比 | 暂定值 |
|---|---|---|
| 解码自洽 | 同一张图：`bpu_server` 进程内解码的结果，对 `INFER … raw` 的原始张量用 Python 独立解码（`scripts/x3_probe/decode_check.py`，按 `board-notes.md` 1.2 的公式） | 每个点相差 ≤ 0.5 像素 |
| 解码对厂商 | 同一张图：本实现对 `mono2d_body_detection` 节点（9 输出模型）发布的 `body_kps` | 躯干和髋的点 80% 以上落在 0.1 倍框高内（两个模型不同，只查量级） |
| 19→17 的顺序 | 带序号的关键点叠图，至少 5 张不同姿态的图 | 人眼确认左右没反、索引没错位；结论写进本文件和 `KPS19_TO_COCO17` |
| 基本可用 | 至少 20 张有人的图 | 八成以上给出带 17 个关键点的人 |
| 关键点对 GPU | GPU 可见的点（`c ≥ 0.5`）里，BPU 的点落在 0.1 倍框高内的比例。**被置为不可见的点按未命中计** | 肩、髋、膝 6 个点 ≥ 85%；17 个点合计 ≥ 75% |
| 检出对 GPU | GPU 检出的人（`score ≥ 0.5`）里，BPU 给出 IoU ≥ 0.5 的框的比例 | 总体 ≥ 90%；标注是躺的帧 ≥ 80% |
| 姿态一致 | `pc/activity/posture.py` 的第一版（M1 做，阈值用暂定默认值）分别吃 GPU 关键点和 BPU 关键点 | 站 ≥ 90%、坐 ≥ 85%、躺 ≥ 80% |
| 两房间同跑 | 两个房间同时跑 30 分钟 | 每个房间每个 10 秒窗口的帧率 ≥ 0.8 × `target_fps`；`b_ms.total` 的 p95 ≤ 100 ms；`bpu.restarts` 为 0 |
| `gpu` 路线 | B 的 SSD 对 GPU 的检出（同上算法）；GPU 在裁剪图上对 GPU 在整帧上的关键点 | SSD 检出总体 ≥ 90%、躺的帧 ≥ 80%；关键点 90% 以上落在 0.05 倍框高内 |
| `gpu_frame` 路线 | GPU 在 640 像素长边的整帧上对 GPU 在原分辨率整帧上的检出和关键点 | 检出总体 ≥ 90%、躺的帧 ≥ 80%；关键点 90% 以上落在 0.05 倍框高内 |

- 门槛值都是暂定的，M1 评审时可以改，改了要写明依据。
- 处置按 4.6 的顺序：BPU 的门槛不过，先修；修不动就把受影响的房间切到 `gpu`。`gpu` 路线自己的门槛不过，切到 `gpu_frame`。`gpu_frame` 的门槛也不过的话，后面没有下一级了：那就是上一版架构的水平，如实报告。
- `kps_conf_min`（BPU 这边的阈值）在 M1 用 GPU 参照选定：在测试集上扫一遍，取让“关键点对 GPU”通过率最高的值，然后写回本文件。
- 绑核是否生效不在这里查，M1 第一次带负载时只跑一个进程、看 `/sys/devices/system/bpu/bpu{0,1}/ratio` 哪个核在动。

## 5. PC 端

### 5.1 模块

| 模块 | 职责 |
|---|---|
| `pc/pipeline.py` | 订阅 `obs`、`crop`、`thumb`，交给 `gpu_producer`，解析记录，探测 B 的时钟，驱动以下模块，给界面提供线程安全的状态快照 |
| `pc/gpu_producer.py` | 保底路线的 PC 半边：GPU 姿态模型（整帧路线上还有跟踪），把 `gpu`、`gpu_frame` 的记录补成完整的 `obs`（4.6 节） |
| `pc/records.py` | 解析并校验 `obs`，转成 dataclass；换算到 PC 的时钟；`session` 变了通知各模块清状态 |
| `pc/activity/posture.py` | 由关键点和框判断姿态，带秒级迟滞。第一版在 M1 做，给 4.7 的“姿态一致”门槛用；阈值在 M2 调 |
| `pc/activity/motion.py` | 由髋中心的位移和关键点速度判断动静 |
| `pc/activity/location.py` | 由人体的脚点和区域标定判断位置（5.4 节） |
| `pc/activity/room.py` | 一个房间的状态：有人、漏检保持、没人、未知；对“没人”去抖（3.2 节）；每个人的平滑关键点、姿态、动静、位置 |
| `pc/fusion.py` | 全屋状态：人在哪个房间、何时离开、何时到达；单人为主，多人时按 `(session, room, id)` 分开 |
| `pc/activity/events.py` | 四个事件（5.3 节），按秒迟滞，带冷却 |
| `pc/timeline.py` | 把连续状态切成时间段，统计各房间停留、久坐时长、活动量 |
| `pc/app.py` | FastAPI 加 WebSocket 的仪表盘后端，以及电源管理接口 |
| `pc/power.py` | 通过 SSH 启停 A 的推流和 B 的桥接程序（参考上一版的 `server/power.py`） |
| `pc/history.py` | SQLite 历史（5.5 节） |
| `dashboard/index.html` | 户型图上两个房间各一个火柴人，叠在房间背景照片上；活动标签；事件流；时间线；各段链路带宽和 BPU 占用；在背景照片上画区域 |

### 5.2 标签

存储和标注用英文键，界面显示中文。阈值都做成配置键（`posture.*`、`motion.*`），默认值由实现者在 M2 用 GPU 参照记录调出来后写回本节。

| 类别 | 取值 | 看什么 | 什么时候输出“未知” |
|---|---|---|---|
| 姿态 `posture` | `standing` 站立、`sitting` 坐、`lying` 躺、`squat_or_bend` 蹲或弯腰、`unknown` 未知 | 躯干走向、髋和膝的夹角、框的高宽比 | 肩和髋里可见的少于 3 个 |
| 动静 `motion` | `still` 静止、`walking` 走动、`vigorous` 大幅运动、`unknown` 未知 | 髋中心的位移速度和关键点速度 | 姿态未知 |
| 位置 `location` | `bed` 床上、`sofa` 沙发上、`chair` 椅子上、`desk` 桌前、`floor` 地面、`other` 其他 | 人体的脚点落在哪个标定区域（5.4 节） | 不输出未知。房间一个区域都没标时一律是 `other` |

- 蹲和弯腰合成一个标签。正面视角下它和“坐”分不开，实验 6 要报这两类的混淆，界面和 README 不承诺区分。
- 下半身被桌子挡住时，“坐”只凭可见的肩、髋判；髋也看不见就输出未知，位置仍然可以给出（桌前）。
- 位置只看区域标定，不看 SSD 的物体框（5.4 节）。

### 5.3 事件

通用规则：

- 只在“有人”且姿态已知时计时。**没人要经过去抖**（3.2 节）：漏检保持期间沿用上一次的姿态、动静、位置，计时继续，历史保留；去抖后的没人（超过 `person.lost_s` 没再看到人）才清零。“未知”期间暂停：那段时间不计入任何时长，也不判定事件；未知持续超过 `unknown_reset_s`（暂定 60 秒）才清零。
- 时间常数一律按秒（第 6 节）。每个事件有保持时间，大多数有冷却。
- 单人模式下才判换房间。任一房间去抖后的状态里多于 1 个人并持续 2 秒以上，就算多人：只报各房间有没有人、各人的姿态和位置。

| 事件 | 前提 | 阈值（配置键，暂定） | 冷却 |
|---|---|---|---|
| 跌倒 `fall` | 姿态为躺，脚点不在床、沙发、椅子区域里（也就是在地面上或桌前）；房间至少标定了床或沙发区域之一；而且此前 `fall.window_s` 内姿态是站立、蹲或弯腰，或动静是走动、大幅运动。中间的漏检按 3.2 节保持，不会把这段历史清掉 | 保持 `fall.hold_s` 2.0 秒；窗口 `fall.window_s` 5.0 秒 | `fall.cooldown_s` 60 秒 |
| 久坐 `prolonged_sit` | 姿态为坐，不限位置；中间的打断短于 `sit.break_s` 就不算打断 | `sit.min_s` 1800 秒；`sit.break_s` 20 秒 | 每次坐下只报一次 |
| 长时间无活动 `inactivity` | 动静为静止，姿态不是躺，位置不是床上、沙发上；房间至少标定了床或沙发区域之一 | `inactive.min_s` 1800 秒 | 每段只报一次 |
| 换房间 `room_change` | 单人模式；房间 X 去抖后判为没人（离开的时刻取最后一次看到人的 `t_cap`）之后，`room.transfer_s` 内房间 Y 第一次看到人 | `room.transfer_s` 10.0 秒 | 无 |

- 躺在地面、但之前一段时间里没有站姿（系统启动时人已经躺在地上，或者门控漏检导致中间没记录）：不报跌倒，仪表盘把“躺在地面”显示成警示状态。
- 没有标定床或沙发区域的房间：不报跌倒（分不清躺在哪里），也不报长时间无活动（分不清是不是在床上或沙发上休息）。仪表盘提示“未标定”。
- 在床上或沙发上睡觉不会触发“长时间无活动”：位置是床上、沙发上的不算，躺姿也不算。
- 换房间要求两个房间都不处于未知；任一房间未知时不判。两个房间都超过 `room.transfer_s` 没人，显示“离开看护区域”，不算事件。

### 5.4 区域标定

- 每个房间在它的背景照片上画矩形：床、沙发、椅子、桌前，有哪个标哪个。背景照片用 `capture` 取，和 `obs` 同一视场、同一尺寸，所以照片上的像素就是 `obs` 坐标。PC 把它们存在 `data/zones.json`。
- **位置只看区域标定。** 用人体的**脚点**（框的底边中点）落在哪个区域。区域重叠时按 床、沙发、椅子、桌前 的先后取第一个命中的。都没命中时：房间标了至少一个区域就是“地面”，一个都没标就是“其他”。SSD 的 `chair`、`sofa` 框不参与位置判定，只画在仪表盘上、用在实验里。
- **床和沙发的标定在 M3 就做**：跌倒和长时间无活动都靠它（5.3 节）。椅子和桌前可以在 M4 补。
- 主路线不检测床。SSD 的 VOC 20 类里室内只有椅子、沙发等（`board-notes.md` 1.3）；能检出床的 YOLOv8n 单次 114 ms（实测），输出还要在 A53 上自己做 DFL 解码（`scripts/x3_probe/bpu_variant.py:86`，耗时未测），所以不把它升为必需。
- 挪动相机或家具之后要重标。

### 5.5 历史库 `pc/history.py`（SQLite）

现有的 `sessions`、`reps` 两张表是上一版的健身记录，整个换掉，不迁移。时间都是 PC 时钟的 Unix 秒（浮点）。

| 表 | 字段 |
|---|---|
| `sessions` | `id` INTEGER 主键、`started_at`、`ended_at`、`session_b` TEXT（B 的 `session`）、`note` TEXT |
| `events` | `id` 主键、`session_id` 外键、`t_start`、`t_end`（进行中的事件为空）、`type`（`fall`、`prolonged_sit`、`inactivity`、`room_change`）、`room`（事件发生的房间；换房间填到达的房间）、`person_id`（可空）、`confidence` REAL、`data` TEXT（JSON；换房间存 `{"from":"room1","to":"room2"}`） |
| `segments` | `id` 主键、`session_id` 外键、`room`、`person_id`、`t_start`、`t_end`、`posture`、`motion`、`location` |

`segments` 就是时间线：同一个人的三个标签都不变的一段时间一行。仪表盘的时间线、事件流和历史查询都从这三张表读，不各自另存。

## 6. 时间

- **偏移的定义全项目只有一个**：`off_xy = t_x − t_y`（秒），换算式 `t_y = t_x − off_xy`。
  - A→B：`off_ab = t_A − t_B`。`ping` 的应答里 `t_reply` 是 A 的时钟，`off_ab = t_reply − (t0 + t3) / 2`，和上一版 `server/pipeline.py:56` 的算法同号。B 把 room1 的 `t_cap` 换到 B 的时钟：**`t_cap = ts_capture − off_ab`**。
  - B→PC：`off_bp = t_B − t_PC`，PC 用 `t_pc = t_cap − off_bp`。
- 单位是秒，符号如上。`status` 里的 `off_ab` 就是它。
- 测法：各发 10 次 `ping`，取往返最小的一次；往返超过 `clock.rtt_max_s`（暂定 0.05 秒）的样本丢掉。每 `clock.probe_every_s`（暂定 60 秒）重测；新值和旧值相差不到 `clock.update_step_s`（暂定 0.020 秒）就不换，免得每条记录的 `t_cap` 来回跳。
- **没测到偏移时不许当作 0**（树莓派和 PC 相差约 0.8 秒，实测）：B 没有 `off_ab` 时，room1 记录的 `t_cap` 写 `null`；PC 见到 `null` 用接收时刻代替，并把该房间的时间线标成“未校时”。
- PC 对相邻两条记录的间隔做截断：`dt = clamp(t_cap − 上一条的 t_cap, 0, clock.max_dt_s)`，`clock.max_dt_s` 暂定 2.0 秒。时长统计和迟滞用 `dt` 累加；“多久没记录”这类看门狗用 PC 自己的单调时钟。
- `session` 变了（B 重启）：PC 清掉各房间的跟踪、丢帧统计、上一条的 `t_cap` 和所有计时器，历史库里新开一行 `sessions`。PC 不跨房间比较 `id`。
- 所有滤波和迟滞的时间常数一律按秒写，不按帧数。一个房间的记录可能是 15 帧/秒（有人），也可能只有 1 帧/秒（没人，或者被门控漏掉的人）。

## 7. 数据：录像与标注

这是 M0 第一周的任务，和协议并行。没有这批数据，BPU 的去留和实验 2、6、7 都没有依据。`videos/` 里现有的三段是两段哑铃弯举和一段合成片段（实测：1920×1080 14.6 秒、2160×3840 10 秒、640×480 10 秒），不够用。

- **怎么录**：用每个房间自己的相机录，MJPG 编码、AVI 容器、相机原生分辨率、30 帧/秒。room1 用树莓派的相机（1280×720），room2 用 X3 的相机（960×540）。回放时 room1 走 `a_edge.edge_main --source file`，room2 走 `bridge_main.py --room2-source <文件>`，和在线时的解码路径一致。
- **放哪里**：录像在 `data/clips/<room>/<场景>_<序号>.avi`，不入库（`data/` 已忽略，体积大）。清单 `docs/dataset/clips.csv` 入库：文件名、房间、场景、时长、帧数、录制日期、校验和。
- **录什么**：每个房间各录
  - 站（静止；原地活动）、坐（椅子；沙发；床沿；坐在桌前、下半身被挡住）、躺（床上；沙发上；地面）、走（走进走出画面；横穿）；
  - 跌倒：从站立倒下，前倒、侧倒、后倒各一次；从椅子上滑下一次；
  - 蹲或弯腰：系鞋带、捡东西各一次（跌倒的混淆项）。

  人离相机 2–4 米，每段 20–60 秒。换房间：两个房间同时开机，人从一个走到另一个再走回来，至少 3 个来回。久坐和长时间无活动另各录一段 5 分钟以上的。
- **怎么标**：每个片段一个 `docs/dataset/annotations/<片段名>.csv`，一行一个时间段，首尾相接覆盖整段：

  ```
  t_start,t_end,posture,motion,location,event,note
  0.0,3.2,standing,still,floor,,
  3.2,6.0,walking,walking,floor,,
  17.4,19.0,lying,still,floor,fall,向后倒，手撑地
  ```

  取值用 5.2、5.3 的英文键：姿态和动静可以写 `unknown`，位置没有 `unknown`，只有 `bed`、`sofa`、`chair`、`desk`、`floor`、`other`。人不在画面里时三项都写 `out_of_view`。`event` 只在有跌倒的那一行写 `fall`；久坐和无活动时间太长，不进片段标注，评估时把阈值调短。
- **GPU 参照**：`scripts/gen_records.py` 对每个片段跑一遍 YOLO11n-pose，生成 `producer` 为 `gpu_ref` 的记录到 `data/reference/<片段名>.jsonl`（不入库，可以重新生成）。它是实验 2 的对照、BPU 验收的依据，也是 PC 端不占板子开发的数据。它的节奏要和线上一致：`--fps` 默认 15（等于 `target_fps`），线上有丢帧和漏检时，用它对应的参数（3.6 节）再生成一份，M2 调阈值用它们。

## 8. 里程碑

每一批做完做一轮交叉审核再进下一批。

0. **M0 契约、素材和冒烟**（约一周，三件事并行）
   - 协议：`common/protocol.py`、`common/classes.py`、`common/tracker.py`、黄金样本测试、录制回放和生成工具（3.6 节）。
   - 数据：第 7 节的录像、标注和 GPU 参照。
   - 板上：4.5 的冒烟，出 C 接口和 `DnnNode` 两条路的结果，定内部走法。
1. **M1 BPU 通路或保底**：`bpu_server`（两个进程）、`bpu.py`、`nv12.py`、`decoders.py`、`selftest_bpu.py` 和延迟表（写到 `docs/latency.md`）；`pc/activity/posture.py` 的第一版，供“姿态一致”门槛用；并行做 `pc/gpu_producer.py` 和 B 端的 `crop`（两条保底路线）。按 4.7 的门槛、按房间定 `producer`。
2. **M2 单房间端到端**：先用回放的记录和 GPU 参照把 PC 端跑通（不占板子），再接房间 2（X3 本机相机，不依赖树莓派），最后房间 1（树莓派 → X3）。PC 上有实时的火柴人和姿态标签。姿态分类器的阈值在这里调；调完回头复核 M1 的“姿态一致”。
3. **M3 两房间融合**：换房间、久坐、长时间无活动、时间线、仪表盘、历史、电源管理，以及床和沙发的区域标定。做到这里是一个完整可交付的三设备系统（跌倒除外）。
4. **M4 场景标定与跌倒**：椅子和桌前的区域、SSD 物体、躺卧和跌倒的区分、跌倒事件、配置项。跌倒检测在实验 7 达标之后才写进交付声明。
5. **M5 实验与收尾**：实验、README、演示视频。

## 9. 实验

1. 三级延迟与带宽拆分，并测玻璃到玻璃延迟（屏幕上的毫秒计时器拍进相机，再看画面回显）。数据来自 `obs` 的 `b_ms` 和 `status`。
2. BPU 关键点对 GPU 关键点：同一批录像上比关键点偏差、姿态分类的一致率、事件判定的一致率。BPU 这边的记录用 `record_obs.py` 在回放时录下来，GPU 那边用 `data/reference/`（`gpu_ref`）。
3. BPU 预算：两个房间同时跑时的帧率、每个模型的延迟、两个核的占用（`status` 的 `fps`、`ms_p95`、`bpu.core_ratio`）。
4. 门控的价值：房间空着和有人时 A→B 的带宽、B 的 CPU 和 BPU 占用（`status` 的 `rx_kb_per_s`、`cpu_pct`、`bpu.core_ratio`），对照是 A 的 `raw` 模式。
5. 去掉 B 的对照：树莓派直连 PC 用 GPU 姿态（上一版架构），比带宽、各机负载、活动识别准确率。
6. 活动识别准确率：标注的时间线对系统输出的 `segments`，逐类算查准率和查全率，以及时间边界的误差；蹲或弯腰和坐的混淆单独列出。
7. 跌倒检测：演练的跌倒对正常的躺卧、坐下、弯腰，算检出和误报。另外报门控的漏检率：标注有人的时间段里，B 收到的保活帧数 ÷ 该时间段的秒数（门控没看到人时保活帧每秒最多一帧，所以这个比值就是门控没看到人的时间占比）；只用 B 在保活帧上也检出了人的那些，按站、坐、躺分开报。

数字只报实测的，推断的要标明。

## 10. 工作约定

- **只写 `E:\edge_trio`**。`E:\multi_system_design` 是上一版，只读参考，不许改。
- `common/` 和 `b_edge/` 的代码要兼容 Python 3.10；`pc/` 用 3.12。
- 本机相关的值（地址、密钥路径）只放 `config.local.json`（已忽略），不进仓库，不写进文档。`config.example.json` 要列全下面这些键（现在缺后三行）：

  | 键 | 用在哪 |
  |---|---|
  | `pi_user`、`pi_host`、`pi_key`、`pi_dir`、`pi_python`、`pi_stream` | 树莓派：SSH、目录、解释器、帧的地址 |
  | `x3_user`、`x3_host`、`x3_key`、`x3_dir`、`b_records`、`b_control` | X3：SSH、目录、记录和控制信道的地址 |
  | `x3_camera`：`node`、`width`、`height`、`fps` | X3 本机相机（4.4 节） |
  | `x3_models`：`body_kps`、`ssd` | 板上两份模型的路径（`board-notes.md` 1.2、1.3） |
  | `pi_det_model` | 树莓派上门控检测模型的路径 |

- **README 的说法**以本文件为准：画面默认不出板子，三种例外要点名（第 1 节）；单人为主，多人只报有没有人；跌倒和长时间无活动都要标定床或沙发区域才生效；蹲或弯腰不承诺和坐区分开。
- `pytest -q` 必须全绿。需要硬件的检查写成 `scripts/` 或 `b_edge/` 下的脚本，不让 pytest 默认收集。
- 硬件是共享资源：同一时间只有一个协作者操作板子；摄像头、BPU、端口 5555–5558 不能两个程序同时用。M0 里冒烟和录数据都要占板，先排时间。启动的进程自己收尾。不动系统配置，不升级系统包。
- 提交：每个完整的步骤提交一次，写在 `main` 上，提交信息说明做了什么、为什么。
- 表述：实测和推断分开写；不夸大；README 用平实的语气，不用口号和表情符号。
