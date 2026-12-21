# 设计：两房间活动与安全看护（三设备视频流计算）

这是全体协作者共享的契约。改接口先改这份文件，再改代码。
事实性的板卡信息在 `board-notes.md`，这里不重复。

## 1. 要做什么

两块板子放在两个房间，各接一个摄像头，检测同一个人的姿态、动静、位置和活动；PC 把两个房间拼成一条时间线，识别久坐、跌倒、长时间无活动、换房间等事件，并以火柴人（不传原始画面）的方式实时展示。

它同时是任务书要求的三设备视频流计算系统：端侧设备 A（能力较弱）做初步计算后发给边缘侧设备 B（能力较强），B 上运行神经网络，PC 输出有价值的结果。

| 设备 | 角色 | 房间 | 做什么 |
|---|---|---|---|
| 树莓派 5 | 端侧 A | 房间 1（`room1`） | 采集；运动检测或人体检测做门控，没人时一帧都不发；JPEG 发给 B |
| RDK X3 | 边缘侧 B | 房间 2（`room2`） | 收 A 的帧，加本机相机；BPU 上跑检测与人体关键点；跟踪分配 ID；把结构化结果发给 PC |
| PC | 输出 | — | 对时、融合两个房间、识别活动、判定事件、时间线和统计、网页仪表盘、历史记录 |

原始画面不离开板子。A 到 B 之间传的是压缩画面（同一局域网内），B 到 PC 之间只传关键点和框，每房间每秒几十 KB 量级。

## 2. 目录

```
a_edge/        端侧 A（树莓派）：edge_main.py、preprocess.py、cascade.py、sources.py（沿用上一版）
b_edge/        边缘侧 B（X3）：bridge_main.py、nv12.py、bpu.py、decoders.py、tracker.py、
               bpu_server/（C++ 推理小程序与构建脚本）、selftest_bpu.py
pc/            PC：pipeline.py、records.py、fusion.py、timeline.py、app.py、power.py、history.py、
               activity/（posture.py、motion.py、location.py、room.py、events.py、filters.py、geometry.py）、
               reference_pose/（GPU 上的 YOLO11n-pose，评估与保底用）
common/        两端共享：protocol.py（线协议）、config.py（本机配置读取）
dashboard/     网页仪表盘（单页，无构建步骤）
scripts/       部署、自检、基准、实验脚本；x3_probe/ 是板卡探测脚本
tests/         pytest
docs/          本文件、板卡笔记、实验数据与说明
```

## 3. 线协议

### 3.1 A → B：视频帧（沿用上一版，不改）

ZMQ PUB/SUB，主题 `frame`，三段消息：主题、JSON 头、JPEG。头字段见 `common/protocol.py` 的 `FrameHeader`（`seq`、`ts_capture`、`mode`、`w`、`h`、`jpeg_q`、`motion`、`a_proc_ms`、`extra`）。
A 的控制信道是端口加一的 REP socket，命令 `set_mode`、`set_rate_limit`、`ping`。
A 默认 `cascade` 模式（画面里有人才发），默认最大宽度 960。

### 3.2 B → PC：感知记录

ZMQ PUB/SUB，主题 `obs`，两段消息：主题、JSON（UTF-8，紧凑编码）。每处理完一帧发一条。

```json
{
  "v": 1,
  "room": "room1",
  "seq": 1234,
  "t_cap": 1797864003.4912,
  "t_proc": 1797864003.5312,
  "w": 960, "h": 544,
  "producer": "bpu",
  "a_mode": "cascade",
  "b_ms": {"dec": 9.0, "bpu": 28.5, "post": 1.2, "total": 40.0},
  "persons": [
    {"id": 3, "box": [120.5, 80.0, 400.2, 520.7], "score": 0.97,
     "kps": [[x, y, c], "…共 17 项"]}
  ],
  "objects": [{"cls": "chair", "box": [0.0, 300.0, 220.0, 540.0], "score": 0.81}]
}
```

- `room`：`room1` 是 A 的相机，`room2` 是 B 本机相机。
- `seq`：B 上每个房间各自递增的帧号，PC 用它统计丢帧。
- `t_cap`：采集时刻，**B 的时钟**（秒，浮点）。`room1` 的值是 A 的 `ts_capture` 加上 B 测得的 A−B 时钟偏移。
- `t_proc`：B 处理完这一条的时刻，B 的时钟。
- `w`、`h`：后面所有坐标所参照的图像尺寸。
- `producer`：`bpu` 表示关键点来自 B 的 BPU 模型；`gpu` 表示走了保底路线（B 发裁剪图，PC 用 GPU 姿态模型算出后自己生成同格式的记录）。
- `a_mode`：`room1` 专有，A 当时的推流模式；`room2` 为 `null`。
- `b_ms`：B 端各阶段耗时，仪表盘和实验用。
- `persons[].kps`：17 个 COCO 关键点，顺序是 鼻、左眼、右眼、左耳、右耳、左肩、右肩、左肘、右肘、左腕、右腕、左髋、右髋、左膝、右膝、左踝、右踝。每项是源图像素坐标 `x`、`y` 和置信度 `c`（0 到 1）。看不见的关键点 `c` 为 0。
- `objects`：物体检测跑过的帧才带，否则省略这个键。`cls` 用小写英文类名（`chair`、`sofa`、`bed`、`dining table`……）。

可选主题 `thumb`：三段消息（主题、JSON 头 `{room, seq, t_cap, w, h}`、低分辨率 JPEG）。PC 通过控制信道开启后才发，默认关闭。用途是仪表盘的背景和调试，不参与分析。

### 3.3 PC → B：控制

REP socket，端口 5558，JSON 请求、JSON 应答。

| 请求 | 应答 |
|---|---|
| `{"cmd":"ping","t0":…}` | `{"t_reply":…,"ok":true}`。PC 用 NTP 的做法估计 B−PC 偏移：多次探测取往返最小的一次 |
| `{"cmd":"status"}` | `{"ok":true,"running":true,"uptime_s":…,"fps":{"room1":28.5,"room2":30.0},"bpu":{"ms_p50":{"body":28.5,"ssd":7.3},"core_ratio":[0.31,0.28]},"a_mode":"cascade","a_offset":0.0123,"config":{…}}` |
| `{"cmd":"set_config","arg":{"objects":true,"objects_every_s":1.0,"thumbs":false,"thumb_fps":1.0,"max_persons":6}}` | `{"ok":true,"config":{…}}` |
| `{"cmd":"set_a_mode","arg":{"mode":"cascade"}}` | 转发给 A；`{"ok":true,"result":"ok","mode":"cascade"}` |
| `{"cmd":"set_rate_limit","arg":{"kbps":0}}` | 转发给 A；`{"ok":true,"result":"…"}` |
| `{"cmd":"capture","arg":{"room":"room2","path":"…"}}` | 让 B 存一张原图，用于仪表盘背景和标定；`{"ok":true,"w":…,"h":…}` |

不认识的命令回 `{"ok":false,"error":"unknown cmd"}`，不让 REP 卡死。

### 3.4 端口

树莓派：5555（帧）、5556（控制）。X3：5557（记录）、5558（控制）。

## 4. B 上的 BPU 通路

这是全项目风险最高的一环，所以排最前面做。目标：从 Python 稳定地拿到人体框和 17 个关键点，并能指定用哪个 BPU 核。

- **C++ 小程序 `b_edge/bpu_server/bpu_server.cpp`**：板上用 g++ 原生编译（`build.sh`），走 libdnn 的 C 接口，只做通用的推理：从标准输入读命令，往标准输出写结果。
  - `LOAD <名字> <模型路径> <核号 0|1|255>\n`，`255` 表示自动。
  - `INFO <名字>\n`，回一行 JSON：每个输出张量的数据类型、形状、对齐后的形状、量化缩放和移位数据。
  - `INFER <名字> <宽> <高> <行跨度> <字节数>\n`，紧跟着原始 NV12 数据；回一行 JSON `{"ms":7.3,"bytes":[…]}`，紧跟着各输出张量的原始字节。
  - 出错时回一行 `{"error":"…"}` 并继续服务，不要退出。
- **`b_edge/bpu.py`**：`BpuServer` 类，拉起子进程，提供 `load`、`info`、`infer`；`infer` 返回按对齐跨度裁好的 numpy 数组。
- **`b_edge/nv12.py`**：`to_nv12(bgr, w, h, stride)`，等比缩放加补边、BGR 转 NV12、行补齐到 `stride`。
- **`b_edge/decoders.py`**：`decode_ssd`（softmax、先验框解码、非极大值抑制）和 `decode_body_kps`（按官方解析器的算法移植，见板卡笔记 1.2）。
- 人体模型用 3 输出的 `multitask_body_kps_960x544.hbm`，房间 1 绑核 0，房间 2 绑核 1。物体检测优先用 Python 绑定直接跑 SSD（已验证），YOLOv8n 作为可选的低频补充。
- **验收 `b_edge/selftest_bpu.py`**（在板上跑，退出码 0 表示通过）：两份模型都能加载；对至少 20 张有人的测试图，人体模型在八成以上的图里给出带 17 个关键点的人；关键点落在人体框附近；输出延迟表；把关键点画到图上存到 `b_edge/selftest_out/` 供人眼检查。
- 验收通过后，再拿真实房间尺度的录像（人离相机 2–4 米，站、坐、躺）和 PC 上 GPU 模型的结果对比，决定能否作为主路线。不行就走保底路线：B 发裁剪图，PC 用 `pc/reference_pose` 生成同格式记录（`producer` 为 `gpu`），应用和界面不变。

## 5. PC 端模块

| 模块 | 职责 |
|---|---|
| `pc/records.py` | 解析并校验 `obs` 记录，转成 dataclass |
| `pc/activity/posture.py` | 由关键点和框判断姿态：站立、坐、躺、蹲或弯腰、未知。带时间迟滞 |
| `pc/activity/motion.py` | 由髋中心和关键点速度判断动静：静止、走动、大幅运动 |
| `pc/activity/location.py` | 由人体框和物体框判断位置：床上、沙发上、椅子上、桌前、地面、其他 |
| `pc/activity/room.py` | 一个房间的状态：有没有人、每个人的平滑关键点、姿态、动静、位置 |
| `pc/fusion.py` | 全屋状态：人在哪个房间、何时离开、何时到达；单人为主，多人时按 ID 分开 |
| `pc/activity/events.py` | 事件：跌倒（躺且在地面）、久坐、长时间无活动、换房间。按秒迟滞，带冷却 |
| `pc/timeline.py` | 把连续状态切成时间段，统计各房间停留、久坐时长、活动量 |
| `pc/pipeline.py` | 订阅记录，驱动以上模块，给界面提供线程安全的状态快照 |
| `pc/app.py` | FastAPI 加 WebSocket 的仪表盘后端，以及电源管理接口 |
| `pc/power.py` | 通过 SSH 启停 A 的推流和 B 的桥接程序（参考上一版的 `server/power.py`） |
| `pc/history.py` | SQLite 历史会话、事件、时间段 |
| `dashboard/index.html` | 户型图上两个房间各一个火柴人，叠在房间背景照片上；活动标签；事件流；时间线；各段链路带宽和 BPU 占用 |

活动标签的中文：站立、坐、躺、蹲或弯腰；静止、走动、大幅运动；床上、沙发上、椅子上、桌前、地面。事件：跌倒、久坐、长时间无活动、换房间。

## 6. 时间

- 时钟偏移都现测：B 用控制信道探测 A−B，PC 探测 B−PC。都取多次探测里往返最小的一次，并周期性重测。
- 所有滤波和迟滞的时间常数一律按秒写，不按帧数。送达帧率会变。
- 每条记录带 `t_cap` 和 `t_proc`，端到端延迟由 PC 用校正后的时钟计算。

## 7. 里程碑

每一批做完做一轮交叉审核再进下一批。

1. **M1 BPU 通路**：C++ 小程序、Python 封装、解码器、自检脚本、延迟表。
2. **M2 单房间端到端**：先做房间 2（X3 本机相机，不依赖树莓派），再做房间 1（树莓派 → X3）。PC 上有实时的火柴人和姿态标签。
3. **M3 两房间融合**：换房间、事件、时间线、仪表盘、历史、电源管理。
4. **M4 物体与场景**：低频物体检测、床上和沙发的区分、跌倒与正常躺卧的区分、配置项。
5. **M5 实验与收尾**：实验、README、演示视频。

做到 M3 就是一个完整可交付的三设备系统。

## 8. 实验

1. 三级延迟与带宽拆分，并测玻璃到玻璃延迟（屏幕上的毫秒计时器拍进相机，再看画面回显）。
2. BPU 关键点对 GPU 关键点：同一批录像上比关键点偏差、姿态分类的一致率、事件判定的一致率。
3. BPU 预算：两个房间同时跑时的帧率、每个模型的延迟、两个核的占用。
4. 门控的价值：房间空着和有人时 A→B 的带宽、B 的 CPU 和 BPU 占用。
5. 去掉 B 的对照：树莓派直连 PC 用 GPU 姿态（上一版架构），比带宽、各机负载、活动识别准确率。
6. 活动识别准确率：手工标注的时间线对系统输出的时间线，逐类算查准率和查全率，以及时间边界的误差。
7. 跌倒检测：演练的跌倒对正常的躺卧、坐下、弯腰，算检出和误报。

数字只报实测的，推断的要标明。

## 9. 工作约定

- **只写 `E:\edge_trio`**。`E:\multi_system_design` 是上一版，只读参考，不许改。
- `common/` 和 `b_edge/` 的代码要兼容 Python 3.10；`pc/` 用 3.12。
- 本机相关的值（地址、密钥路径）只放 `config.local.json`（已忽略），不进仓库，不写进文档。
- `pytest -q` 必须全绿。需要硬件的检查写成 `scripts/` 或 `b_edge/` 下的脚本，不让 pytest 默认收集。
- 硬件是共享资源：同一时间只有一个协作者操作板子；摄像头、BPU、端口 5555–5558 不能两个程序同时用。启动的进程自己收尾。不动系统配置，不升级系统包。
- 提交：每个完整的步骤提交一次，写在 `main` 上，提交信息说明做了什么、为什么。
- 表述：实测和推断分开写；不夸大；README 用平实的语气，不用口号和表情符号。
