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
