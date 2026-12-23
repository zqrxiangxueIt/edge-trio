# 终端输出（入库的证据）

`docs/benchmarks.md` 里的数字是从 `data/` 下不入库的原始数据算出来的。评审看不到 `data/`，所以把算出这些数字的终端输出原样存成 `.txt` 放在这里（`.log` 被 `.gitignore` 忽略），连同 `docs/figures/evidence.json`，就是仓库里能查到的全部依据。每个文件都是下表里的命令直接输出的，没有手工编辑过；里面没有地址、用户名或密钥路径（`tests/test_evidence_figures.py` 会检查）。

这些输出都是在 PC 上跑脚本得到的，脚本本身不碰设备；它们评估的板上运行在表里点名。命令都在仓库根目录下用 `.venv` 的 Python 运行，原始数据（静帧集、回放记录、录像）不在仓库里，换一台机器没有这些文件就重跑不了，只能读这里的输出和 `evidence.json`。

| 文件 | 产生它的命令 | 支撑 benchmarks.md 的哪里 |
|---|---|---|
| `selftest_clip_stats_<集>_kps025.txt`、`_kps040.txt`（6 个） | `python scripts/selftest_clip_stats.py --set data/selftest_clips/<集> --kps-conf-min 0.25`（或 `0.40`），2026-12-23 19:42–19:43 | 第 1–6 节的检出、关键点、姿态（0.25 那份和基线文档逐个数字相同），第 13 节的全部附加字段（`agreement`：翻转噪声底、PCK 曲线、查全率查准率、角度差、κ） |
| `selftest_bpu_offline_<集>_kps025.txt`、`_kps040.txt`（6 个） | `python -m b_edge.selftest_bpu --results data/selftest_clips/<集>/bpu_results.jsonl --data data/selftest_clips/<集> --out … --kps-conf-min 0.25`（或 `0.40`），2026-12-23 18:34，板上自检结果的离线复算 | design.md 4.7 的“0.25 和 0.40 并排的数” |
| `exp5_two_vs_three.txt` | `python scripts/exp5_two_vs_three.py --run data/e2e_replay/desk_walk_20261223_083244_offline_20261223 --run data/e2e_replay/desk_walk_20261223_183628 --json …`，2026-12-23 20:0x | 第 15 节（实验 5 的对照表），图 `exp5_two_vs_three.png` |
| `inject_gaps_reference.txt`、`inject_gaps_empty_3s.txt`、`inject_gaps_empty_5s.txt`、`inject_gaps_outage_10_7s.txt` | `python scripts/inject_gaps.py --run data/e2e_replay/desk_walk_20261223_083244`，后三个加 `--empty 170:3`、`--empty 170:5`、`--outage 170:10.7`，2026-12-23 19:5x | 第 14 节（PC 端逻辑改动的离线数字），图 `sit_timeline.png` |
| `replay_latency_baseline_board_wifi.txt` | `python scripts/replay_latency.py --run data/e2e_replay/desk_walk_20261223_083244_offline_20261223 --no-write`，2026-12-23 20:16（对基线回放 08:32 的记录算） | 第 12.1 节时延表的“基线”一列 |
| `replay_latency_R1_usb_default.txt`、`R2_usb_every_frame.txt`、`R3_usb_old_settings.txt` | 板上回放之后 `python scripts/replay_latency.py --run data/e2e_replay/desk_walk_20261223_<183628 / 184351 / 184933>`，2026-12-23 18:42–18:54 | 第 12.1 节时延表的 R1、R2、R3 |
| `replay_latency_smoke_se1.txt`、`smoke_def1.txt`、`smoke_def2.txt` | 三次真机 smoke 之后 `python scripts/replay_latency.py --recording data/obs_smoke/x3impl_smoke_<se1 / def1 / def2>.jsonl --offset <仪表盘那次测到的 off_bp>`，2026-12-23 18:57 | 第 12.2 节时延的三行 |
| `plot_benchmarks.txt` | `python scripts/plot_benchmarks.py`（从 `docs/figures/evidence.json` 画图） | `docs/figures/` 的五张图；`evidence.json` 由同一个脚本加 `--collect` 从上面这些原始数据生成 |

图在 `docs/figures/`，画图的脚本是 `scripts/plot_benchmarks.py`。
