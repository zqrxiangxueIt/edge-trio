# edge-trio：两房间活动与安全看护（三设备视频流计算）

三台设备组成的视频流计算系统：端侧设备 A 是树莓派 5（房间 1），边缘侧设备 B 是带 BPU 的 RDK X3（房间 2），PC 输出结果。两块板子各接一个摄像头，检测同一个人的姿态、动静和位置，PC 把两个房间拼成一条时间线，识别久坐、跌倒、长时间无活动和换房间，并以火柴人的方式实时展示。原始画面不离开板子。

项目正在开发中。设计、线协议、里程碑和实验计划见 [`docs/design.md`](docs/design.md)；板卡的实测事实见 [`docs/board-notes.md`](docs/board-notes.md)。

`a_edge/`、`common/`、`pc/activity/filters.py`、`pc/activity/geometry.py`、`pc/reference_pose/` 和 `pc/history.py` 取自作者的上一版两设备项目 [edgefit-coach](https://github.com/zqrxiangxueIt/edgefit-coach)。
