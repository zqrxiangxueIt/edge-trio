"""The figures of docs/figures/: the numbers of docs/benchmarks.md drawn as pictures.

    python scripts/plot_benchmarks.py                   # draws docs/figures/*.png from docs/figures/evidence.json
    python scripts/plot_benchmarks.py --collect         # rebuilds evidence.json from the runs under data/ (not in the repo)
    python scripts/plot_benchmarks.py --collect --stats-dir data/selftest_clips/_stats_<date> --exp5 data/exp5/<file>.json ...

``evidence.json`` is committed: every number the figures show and where it came from, so the
figures can be redrawn without the recordings.  ``--collect`` reads, under ``data/``, the
outputs of ``scripts/selftest_clip_stats.py`` (``--kps-conf-min`` 0.25 and 0.40),
``scripts/exp5_two_vs_three.py``, ``scripts/inject_gaps.py`` (``--trace``),
``scripts/replay_timeline.py`` (``trace.csv``, ``timeline.json``), ``scripts/replay_latency.py``
and ``scripts/smoke_e2e.py --save`` (through the latency script's functions), and the clip's
draft annotation (``docs/dataset/annotations/``); it copies numbers, never a frame, and no
address.  Labels are Chinese when a CJK font is on the machine (Microsoft YaHei, SimHei,
Noto Sans CJK SC, Source Han Sans SC, PingFang SC), English otherwise.

Figures:

* ``detection_posture.png``   the three still sets: detection against the annotation (BPU
                              against the GPU reference) and the frame-by-frame posture
                              agreement at kps_conf_min 0.25 and 0.40, each with the
                              reference's own noise floor (its answer under a horizontal
                              flip) and Cohen's kappa (benchmarks.md sections 2, 5, 13).
* ``keypoints_agreement.png`` room1_full: PCK curves of the BPU against the GPU per joint
                              group and of each side against its own flip; recall and
                              precision of the keypoint gate's rule (section 13).
* ``latency_segments.png``    the replay of desk_walk on the board's own Wi-Fi (the
                              baseline) and on the USB adapter (three runs), and the three
                              20 s smokes with the Raspberry Pi: p50 / p95 / p99 of every
                              hop (sections 7, 12).
* ``sit_timeline.png``        the sit timer over the clip: the PC logic before and after
                              2026-12-23, and with a 3 s and a 5 s missed detection and a
                              10.7 s outage injected (sections 7, 14).
* ``exp5_two_vs_three.png``   experiment 5: the previous two-device chain (GPU on the PC)
                              against the three-device chain -- detection, what reaches
                              the PC, and the timelines (section 15).

Runs on the PC; needs matplotlib (requirements.txt).
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FIG_DIR = ROOT / "docs" / "figures"
EVIDENCE = FIG_DIR / "evidence.json"
SETS = ("room1_full", "room1_zone", "room2_full")
KCM_TAGS = ("025", "040")                  # selftest_clip_stats.py --kps-conf-min 0.25 / 0.40
HOPS = (("a_to_b_transport_ms", "A→B 传送", "A -> B transport"),
        ("b_clock_e2e_ms", "B 内（t_proc − t_cap）", "inside B (t_proc - t_cap)"),
        ("b_to_pc_hop_ms", "B→PC 一跳", "B -> PC hop"),
        ("to_pc_ms", "到 PC 接收（t_rx − t_cap）", "to the PC (t_rx - t_cap)"))
POSTURE_COLORS = {"sitting": "#1f77b4", "standing": "#2ca02c", "squat_or_bend": "#9467bd", "unknown": "#bbbbbb",
                  "out_of_view": "#eeeeee", "none": "#eeeeee"}
C_BPU, C_GPU = "#1f77b4", "#ff7f0e"       # the BPU, the GPU reference
C_BPU_LIGHT, C_GPU_LIGHT = "#9ecae1", "#fdd0a2"


def _load_module(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ------------------------------------------------------------------ collect --

def collect_stills(stats_dir: Path) -> dict:
    """stats.json of the three sets at both confidence limits (selftest_clip_stats.py)."""
    out = OrderedDict()
    for s in SETS:
        out[s] = OrderedDict()
        for tag in KCM_TAGS:
            d = _json(stats_dir / f"{s}_kps{tag}.json")
            det, kp = d["detection"], d["gpu_reference"]["keypoints"]
            out[s][f"kps{tag}"] = {
                "kps_conf_min": d["kps_conf_min"],
                "detection": {"person_frames": det["overall_person_frames"], "by_group": det["by_group"],
                              "by_facing": det["person_frames_by_facing"]},
                "keypoints": {k: kp[k] for k in ("pairs", "shoulders_hips_knees", "shoulders_hips_knees_pct", "all17",
                                                  "all17_pct", "bpu_points_invisible", "posture_agreement")},
                "agreement": d["agreement"]}
    return out


def collect_exp5(path: Path) -> dict:
    return _json(path)


def _latency_view(lat: dict) -> dict:
    return {key: lat[key] for key, _zh, _en in HOPS} | {"b_ms_total": lat["b_ms"]["total"]} | {
        "a_seq_gaps_person_pairs": lat.get("a_seq_gaps_person_pairs"), "records": lat.get("records")}


def collect_latency(replays: dict, smoke: list[tuple[str, Path, Path]]) -> dict:
    """latency_room1.json of the replay runs; the smoke recordings through replay_latency's functions."""
    RL = _load_module("replay_latency")
    from pc.records import Recording  # noqa: E402
    out = OrderedDict()
    for name, run in replays.items():
        j = _json(Path(run) / "latency_room1.json")
        out[name] = {"latency": _latency_view(j["latency"]), "a_sample_every": j["latency"].get("a_sample_every")}
    for name, rec, off_file in smoke:
        off_bp = float(Path(off_file).read_text(encoding="utf-8").strip())        # the dashboard's off_bp of that run
        lat = RL.latency(RL.room_records(Recording(str(rec)), "room1"), off_bp, 1)
        out[name] = {"latency": _latency_view(lat), "a_sample_every": 1}
    return out


def read_trace(path: Path, t_min: float = 0.0, t_max: float = 250.0, stride: int = 3) -> list:
    """``[clip_t, sit_s, posture, occupancy]`` of a trace.csv (replay_timeline.py / inject_gaps.py), every
    ``stride``-th record of the window plus every record where the posture or the occupancy changed."""
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("clip_t"):
                t = float(r["clip_t"])
                if t_min <= t <= t_max:
                    rows.append((t, r))
    out, last = [], None
    for i, (t, r) in enumerate(rows):
        sit = r.get("sit_s")
        post = r.get("posture")
        cur = ("none" if post in (None, "", "None") else post, r["occupancy"])   # csv writes a missing posture as None
        if i % stride and cur == last:
            continue
        out.append([round(t, 2), round(float(sit), 2) if sit not in (None, "", "None") else 0.0, cur[0], cur[1]])
        last = cur
    return out


def collect_sit_timeline(annotation: Path, before: Path, after: Path, gaps: dict) -> dict:
    RT = _load_module("replay_timeline")
    rows = RT.read_annotation(annotation)
    tb, ta = _json(Path(before) / "timeline.json"), _json(Path(after) / "timeline.json")
    return {
        "annotation": [[r["t_start"], r["t_end"], r["posture"]] for r in rows],
        "sit_min_s": 60.0,
        "before": {"run": Path(before).name, "trace": read_trace(Path(before) / "trace.csv"),
                   "events": [{k: e[k] for k in ("clip_start", "clip_fired", "clip_end")} for e in tb["db_events"]],
                   "note": "the live pipeline of the baseline replay (2026-12-23 08:32), PC logic before the change"},
        "after": {"run": Path(after).name, "trace": read_trace(Path(after) / "trace.csv"),
                  "events": ta["offline"]["events"],
                  "note": "the same records through the PC pipeline as of the evening (offline pass)"},
        "gaps": OrderedDict((name, {"trace": read_trace(csv_path, 150.0, 250.0), "gap_sides": _json(js)["injected"]["gap_sides"],
                                    "events": _json(js)["injected"]["events"]})
                            for name, (csv_path, js) in gaps.items())}


def collect_pc_side(ref_json: Path, gap_jsons: dict) -> dict:
    """The numbers of inject_gaps.py (the checks of the PC-side change), without the per-record rows."""
    a = _json(ref_json)["as_recorded"]
    keep = ("events", "usage", "usage_stored", "posture_runs", "departures", "after_last_sighting_s",
            "sit_counter_while_not_sitting", "sit_episodes", "plan_windows", "kps_jitter_px", "agreement")
    out = {"as_recorded": {k: a.get(k) for k in keep}, "injected": OrderedDict()}
    for name, p in gap_jsons.items():
        inj = _json(p)["injected"]
        out["injected"][name] = {k: inj.get(k) for k in ("gaps", "events", "gap_sides", "usage")}
    return out


def _rel(path) -> str:
    """A path as the repo names it (relative to the repo root), never a machine's absolute path."""
    try:
        return str(Path(path).resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return Path(path).name


def collect(args) -> dict:
    gaps = {"empty_3s": (args.gaps_dir / "trace_empty1703.csv", args.gaps_dir / "empty1703.json"),
            "empty_5s": (args.gaps_dir / "trace_empty1705.csv", args.gaps_dir / "empty1705.json"),
            "outage_10_7s": (args.gaps_dir / "trace_outage170107.csv", args.gaps_dir / "outage170107.json")}
    pc_gaps = {"empty_3s": args.gaps_dir / "empty1703.json", "empty_5s": args.gaps_dir / "empty1705.json",
               "outage_10_7s": args.gaps_dir / "outage170107.json"}
    smoke = [(name, args.smoke_dir / f"{name}.jsonl", args.smoke_dir / f"{name}.off")
             for name in ("x3impl_smoke_se1", "x3impl_smoke_def1", "x3impl_smoke_def2")]
    return OrderedDict([
        ("collected", time.strftime("%Y-%m-%d %H:%M")),
        ("sources", {"stats": _rel(args.stats_dir), "exp5": _rel(args.exp5), "pc_side": _rel(args.gaps_dir),
                     "replay_before": _rel(args.replay_before), "replay_after": _rel(args.replay_after),
                     "replays": {k: _rel(v) for k, v in args.replays.items()}, "smoke": _rel(args.smoke_dir),
                     "annotation": _rel(args.annotation)}),
        ("stills", collect_stills(args.stats_dir)),
        ("exp5", collect_exp5(args.exp5)),
        # the baseline's hops are computed from the baseline recording (the offline copy carries latency_room1.json)
        ("latency", collect_latency({"baseline_board_wifi": args.replay_after, **args.replays}, smoke)),
        ("sit_timeline", collect_sit_timeline(args.annotation, args.replay_before, args.replay_after, gaps)),
        ("pc_side", collect_pc_side(args.gaps_dir / "ref.json", pc_gaps)),
    ])


# --------------------------------------------------------------------- draw --

class Labels:
    """Chinese when a CJK font is here, English otherwise."""

    CANDIDATES = ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC", "PingFang SC")

    def __init__(self):
        import matplotlib
        from matplotlib import font_manager
        names = {f.name for f in font_manager.fontManager.ttflist}
        self.font = next((c for c in self.CANDIDATES if c in names), None)
        self.zh = self.font is not None
        if self.font:
            matplotlib.rcParams["font.sans-serif"] = [self.font, "DejaVu Sans"]
            matplotlib.rcParams["axes.unicode_minus"] = False

    def __call__(self, zh: str, en: str) -> str:
        return zh if self.zh else en


def pct_label(hit, total):
    return f"{100.0 * hit / total:.1f}%" if total else "–"


def fig_detection_posture(ev: dict, out: Path, tr):
    import matplotlib.pyplot as plt
    st = ev["stills"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.6))
    # ---- detection against the annotation
    x = np.arange(len(SETS))
    w = 0.36
    bpu_v, gpu_v, bpu_t, gpu_t, note = [], [], [], [], []
    for s in SETS:
        d = st[s]["kps025"]["detection"]
        o = d["person_frames"]                      # the frames with a person by the annotation (the GPU's misses in)
        frames = o["frames"]
        bpu_v.append(100.0 * o["bpu"] / frames)
        gpu_v.append(100.0 * o["gpu"] / frames)
        bpu_t.append(f"{o['bpu']}/{frames}")
        gpu_t.append(f"{o['gpu']}/{frames}")
        f = st[s]["kps025"]["agreement"]["flip_self_consistency"]["detection"]
        note.append(tr(f"翻转自洽：GPU {pct_label(f['gpu']['same_answer'], f['gpu']['frames'])}，BPU {pct_label(f['bpu']['same_answer'], f['bpu']['frames'])}",
                       f"flip self-consistency: GPU {pct_label(f['gpu']['same_answer'], f['gpu']['frames'])}, BPU {pct_label(f['bpu']['same_answer'], f['bpu']['frames'])}"))
    ax1.bar(x - w / 2, bpu_v, w, color=C_BPU, label=tr("BPU（板上自检）", "BPU (board self-test)"))
    ax1.bar(x + w / 2, gpu_v, w, color=C_GPU, label=tr("GPU 参照（PC 的 YOLO11n-pose）", "GPU reference (YOLO11n-pose on the PC)"))
    for i in range(len(SETS)):
        ax1.text(x[i] - w / 2, bpu_v[i] + 1, f"{bpu_v[i]:.1f}%\n{bpu_t[i]}", ha="center", va="bottom", fontsize=9)
        ax1.text(x[i] + w / 2, gpu_v[i] + 1, f"{gpu_v[i]:.1f}%\n{gpu_t[i]}", ha="center", va="bottom", fontsize=9)
        ax1.text(x[i], -9, note[i], ha="center", va="top", fontsize=8, color="#444444")
    ax1.set_xticks(x, [tr(s, s) for s in ("room1 整帧 1280×720", "room1 课桌区裁剪放大", "room2 整帧 960×540")])
    ax1.set_ylim(0, 118)
    ax1.set_ylabel(tr("有人的帧里检出（%）", "detected, of the frames with a person (%)"))
    ax1.set_title(tr("检出，对着标注（每集 1800 帧，每 5 帧取 1）", "detection against the annotation (1800 stills a set, every 5th frame)"), fontsize=11)
    ax1.legend(loc="lower right", fontsize=8)
    ax1.grid(axis="y", alpha=0.3)
    # ---- posture agreement with the noise floor and kappa
    w = 0.2
    for i, s in enumerate(SETS):
        floors = []
        for j, tag in enumerate(KCM_TAGS):
            a = st[s][f"kps{tag}"]["agreement"]
            pa = a["bpu_vs_gpu"]["posture"]
            rows = pa["rows"]
            for jj, (posture, colour) in enumerate((("sitting", C_BPU), ("standing", C_BPU_LIGHT))):
                n = sum(rows.get(posture, {}).values())
                agree = rows.get(posture, {}).get(posture, 0)
                v = 100.0 * agree / n if n else 0.0
                xb = i + (2 * j + jj - 1.5) * w
                ax2.bar(xb, v, w, color=colour, edgecolor="white")
                ax2.text(xb, v + 0.6, f"{agree}/{n}", ha="center", va="bottom", fontsize=7.5, rotation=0 if n < 100 else 0)
            k = pa["kappa"]
            sit_n = sum(rows.get("sitting", {}).values())
            sit_v = 100.0 * rows.get("sitting", {}).get("sitting", 0) / sit_n if sit_n else 0.0
            ax2.text(i + (2 * j - 1.5) * w, sit_v / 2, f"{pa['agree_pct']} %\nκ {k:.3f}", ha="center", va="center", fontsize=8.5,
                     color="white", fontweight="bold")
            floors.append((j, a["flip_self_consistency"]["posture"]["gpu"]["agree_pct"], a["flip_self_consistency"]["posture"]["bpu"]["agree_pct"]))
        for j, g, b in floors:
            x0, x1 = i + (2 * j - 1.5) * w - w / 2, i + (2 * j - 0.5) * w + w / 2
            ax2.hlines(g, x0, x1, colors=C_GPU, linestyles="--", linewidth=1.5)
            ax2.hlines(b, x0, x1, colors=C_BPU, linestyles=":", linewidth=1.5)
    ax2.set_xticks(np.arange(len(SETS)), [tr(s, s) for s in ("room1 整帧", "room1 课桌区裁剪", "room2 整帧")])
    ax2.set_ylim(30, 112)
    ax2.set_ylabel(tr("逐帧姿态一致（BPU 对 GPU，%）", "frame-by-frame posture agreement, BPU vs GPU (%)"))
    ax2.set_title(tr("逐帧姿态一致，BPU 对 GPU（深色 0.25，浅色 0.40）", "frame-by-frame posture agreement, BPU vs GPU (dark 0.25, light 0.40)"), fontsize=11)
    ax2.grid(axis="y", alpha=0.3)
    fig.suptitle(tr("三个静帧集：检出与姿态一致率，各带参照自己的噪声底和机会修正系数 κ（desk_walk，2026-12-23 板上自检，PC 上统计）\n"
                    "姿态一致里的数字是 kps_conf_min（0.25 基线，0.40 现行默认）；坐的那根柱子里写的是 GPU 对 BPU 标签的总一致率和它的 κ；"
                    "虚线是 GPU 参照自己左右翻转后的标签一致率，点线是 BPU 自己的",
                    "Three still sets: detection and posture agreement with each side's noise floor and Cohen's kappa\n"
                    "0.25 / 0.40: kps_conf_min (baseline / current default); inside the sitting bar the overall GPU-vs-BPU label agreement and its kappa; "
                    "dashed: the GPU's own flip agreement, dotted: the BPU's"),
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_keypoints(ev: dict, out: Path, tr):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter
    a = {tag: ev["stills"]["room1_full"][f"kps{tag}"]["agreement"] for tag in KCM_TAGS}
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    groups = (("shoulders", tr("肩", "shoulders")), ("hips", tr("髋", "hips")), ("knees", tr("膝", "knees")), ("ankles", tr("踝", "ankles")))
    for ax, tag, title in ((axes[0], "025", "kps_conf_min 0.25（基线）" if tr.zh else "kps_conf_min 0.25 (baseline)"),
                           (axes[1], "040", "kps_conf_min 0.40（现行默认）" if tr.zh else "kps_conf_min 0.40 (current default)")):
        ag = a[tag]
        thr = [float(t) for t in next(iter(ag["bpu_vs_gpu"]["keypoints_pck_pct"].values()))["pck_pct"]]
        for g, lab in groups:
            y = list(ag["bpu_vs_gpu"]["keypoints_pck_pct"][g]["pck_pct"].values())
            ax.plot(thr, y, marker="o", label=f"{tr('BPU 对 GPU', 'BPU vs GPU')} · {lab}")
        for side, colour, style, lab in (("gpu", C_GPU, "--", tr("GPU 翻转自洽", "GPU flip self")), ("bpu", C_BPU, ":", tr("BPU 翻转自洽", "BPU flip self"))):
            y = list(ag["flip_self_consistency"]["keypoints_pck_pct"][side]["shoulders_hips_knees"]["pck_pct"].values())
            ax.plot(thr, y, style, color=colour, marker="s", markersize=4, label=f"{lab} · {tr('肩髋膝', 'sh/hip/knee')}")
        ax.axvline(0.1, color="gray", linewidth=0.8)
        ax.axhline(85, color="gray", linewidth=0.8, linestyle="-.")
        ax.set_xscale("log")
        ax.set_xticks(thr, [f"{t:g}" for t in thr])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_ylim(0, 103)
        ax.set_xlabel(tr("容差（框高的倍数，log 轴）", "tolerance (box heights, log)"))
        ax.set_ylabel("PCK (%)")
        ax.set_title(title, fontsize=11)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5, loc="lower right")
    # recall and precision of the gate's rule at 0.1
    ax = axes[2]
    rule_groups = (("shoulders", tr("肩", "shoulders")), ("hips", tr("髋", "hips")), ("knees", tr("膝", "knees")), ("ankles", tr("踝", "ankles")),
                   ("shoulders_hips_knees", tr("肩髋膝 6 点", "sh/hip/knee 6")), ("all17", tr("17 点", "all 17")))
    w = 0.2
    for j, tag in enumerate(KCM_TAGS):
        g = a[tag]["bpu_vs_gpu"]["gate_rule"]
        for i, (name, _lab) in enumerate(rule_groups):
            for jj, (key, colour) in enumerate((("recall_pct", C_BPU if j == 0 else C_BPU_LIGHT), ("precision_pct", C_GPU if j == 0 else C_GPU_LIGHT))):
                v = g[name][key]
                ax.bar(i + (2 * j + jj - 1.5) * w, v if v is not None else 0, w, color=colour, edgecolor="white")
    ax.axhline(85, color="gray", linewidth=0.8, linestyle="-.")
    ax.set_xticks(np.arange(len(rule_groups)), [lab for _n, lab in rule_groups], fontsize=8.5)
    ax.set_ylim(0, 108)
    ax.set_ylabel(tr("0.1 倍框高内的比例（%）", "within 0.1 box heights (%)"))
    ax.set_title(tr("门槛的规则拆开：查全率对查准率（容差 0.1）\n查全率 = 命中 / GPU 可见点（不可见算未命中）；查准率 = 命中 / 两边都可见的点",
                    "the keypoint gate's rule split at 0.1 box heights\nrecall = hits / GPU-visible (invisible = miss); precision = hits / visible on both sides"),
                 fontsize=9.5)
    ax.grid(axis="y", alpha=0.3)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=C_BPU, label=tr("查全率 0.25", "recall 0.25")), Patch(color=C_BPU_LIGHT, label=tr("查全率 0.40", "recall 0.40")),
                       Patch(color=C_GPU, label=tr("查准率 0.25", "precision 0.25")), Patch(color=C_GPU_LIGHT, label=tr("查准率 0.40", "precision 0.40"))],
              fontsize=8, loc="lower left")
    fig.suptitle(tr("room1 整帧：关键点的 PCK 曲线（BPU 对 GPU，以及各自翻转自洽的噪声底）；竖线是门槛的容差 0.1，横点线是门槛 85 %\n"
                    "BPU 对 GPU 的曲线里，被置为不可见的点算未命中；膝和踝在 0.3 倍框高以内也只到六七成，不是差几个像素",
                    "room1 full frame: PCK curves of the BPU against the GPU, and each side's flip noise floor; the vertical line is the gate's 0.1, the dash-dot its 85 %\n"
                    "an invisible BPU point is a miss in the BPU-vs-GPU curves; knees and ankles stay near 60-70 % even at 0.3 box heights -- not a few pixels off"),
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_latency(ev: dict, out: Path, tr):
    import matplotlib.pyplot as plt
    lat = ev["latency"]
    panels = ((("baseline_board_wifi", tr("基线：板载网卡（08:32 回放）", "baseline: board Wi-Fi (08:32 replay)")),
               ("R3", tr("R3：旧设置，USB 网卡", "R3: old settings, USB adapter")),
               ("R2", tr("R2：每帧发、计划时刻、0.015", "R2: every frame, planned stamps, 0.015")),
               ("R1", tr("R1：现行默认", "R1: current default"))),
              (("x3impl_smoke_se1", tr("对照：树莓派发全部 30 帧/秒", "control: Pi sends all 30 frames/s")),
               ("x3impl_smoke_def1", tr("默认，第 1 次", "default, 1st")),
               ("x3impl_smoke_def2", tr("默认，第 2 次", "default, 2nd"))))
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    for ax, runs in zip(axes, panels):
        w = 0.8 / len(runs)
        for j, (key, label) in enumerate(runs):
            d = lat[key]["latency"]
            for i, (hop, _zh, _en) in enumerate(HOPS):
                h = d[hop]
                xb = i + (j - (len(runs) - 1) / 2) * w
                ax.bar(xb, h["p50"], w, color=f"C{j}", alpha=0.75)
                ax.bar(xb, h["p95"] - h["p50"], w, bottom=h["p50"], color=f"C{j}", alpha=0.3)
                ax.plot([xb], [h["p99"]], marker="_", color=f"C{j}", markersize=10, markeredgewidth=2)
        ax.set_xticks(np.arange(len(HOPS)), [tr(zh, en) for _k, zh, en in HOPS], fontsize=9)
        ax.set_ylabel(tr("毫秒（p50 深色，p95 浅色，p99 短横）", "ms (p50 dark, p95 light, p99 tick)"))
        ax.grid(axis="y", alpha=0.3)
        handles = [plt.Rectangle((0, 0), 1, 1, color=f"C{j}") for j in range(len(runs))]
        ax.legend(handles, [label for _k, label in runs], fontsize=8)
    axes[0].set_title(tr("回放 desk_walk（300 秒；A 是 PC 顶替的）", "replay of desk_walk (300 s; A stands in for the Pi)"), fontsize=11)
    axes[1].set_title(tr("真机 smoke（树莓派 → X3 → PC，各 20 秒）", "smoke on the real chain (Pi -> X3 -> PC, 20 s each)"), fontsize=11)
    fig.suptitle(tr("端到端各段的时延：基线（板载网卡）对换了 USB 无线网卡之后（2026-12-23）",
                    "Latency of every hop: the baseline on the board's Wi-Fi against the USB adapter (2026-12-23)"), fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _sit_curves(trace):
    """``(t, sit_s)`` stepped so that a timer that resets reads as a drop, and the posture at each t."""
    t = [r[0] for r in trace]
    s = [r[1] for r in trace]
    return t, s


def _shade_annotation(ax, rows, tr):
    for t0, t1, posture in rows:
        ax.axvspan(t0, t1, color=POSTURE_COLORS.get(posture, "#eeeeee"), alpha=0.45 if posture == "out_of_view" else 0.18, linewidth=0)


def fig_sit_timeline(ev: dict, out: Path, tr):
    import matplotlib.pyplot as plt
    tl = ev["sit_timeline"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 7.6), sharex=False)
    _shade_annotation(ax1, tl["annotation"], tr)
    for key, colour, label in (("before", "#7f7f7f", tr("改前：基线回放时线上的流水线（计时穿过打断照走）", "before: the baseline replay's live pipeline")),
                               ("after", C_BPU, tr("改后：同一份记录过现在的 PC 代码（只在坐着时累计）", "after: the same records through the current PC code"))):
        t, s = _sit_curves(tl[key]["trace"])
        ax1.plot(t, s, color=colour, linewidth=1.6, label=label)
        for e in tl[key]["events"]:
            tf = e.get("clip_fired", e.get("t_fired"))
            ax1.plot([tf], [60], marker="*", color=colour, markersize=14, linestyle="none")
    tb_f = [e.get("clip_fired", e.get("t_fired")) for e in tl["before"]["events"]]
    ta_f = [e["t_fired"] for e in tl["after"]["events"]]
    if tb_f and ta_f:
        ax1.annotate(tr(f"久坐提醒：改前 {tb_f[0]:.2f} s，改后 {ta_f[0]:.2f} s，都只这一次", f"sit alert: before {tb_f[0]:.2f} s, after {ta_f[0]:.2f} s, once"),
                     (ta_f[0], 60), xytext=(-12, 12), textcoords="offset points", ha="right", fontsize=9, color=C_BPU)
    ax1.axhline(tl["sit_min_s"], color="#d62728", linestyle="--", linewidth=1)
    ax1.text(1, tl["sit_min_s"] + 1.5, tr("sit.min_s = 60 s（演示用的阈值）", "sit.min_s = 60 s (the demo threshold)"), fontsize=9, color="#d62728")
    # the 55-93 s sit: the timer stops at ~35 s after the change, ran to 56.9 s before
    ax1.annotate(tr("55–93 s 那段坐：改前计时走到 56.9 s（人站起后还走了 20 s）", "the 55-93 s sit: before, the timer ran on to 56.9 s (20 s after standing up)"),
                 xy=(113.4, 56.9), xytext=(128, 48), fontsize=9, color="#7f7f7f",
                 arrowprops=dict(arrowstyle="->", color="#7f7f7f"))
    ax1.annotate(tr("改后停在 35.0 s", "after: it stops at 35.0 s"), xy=(93.5, 35.0), xytext=(100, 26), fontsize=9, color=C_BPU,
                 arrowprops=dict(arrowstyle="->", color=C_BPU))
    ax1.set_xlim(0, 250)
    ax1.set_ylim(0, 80)
    ax1.set_ylabel(tr("已坐时长（秒）", "sit timer (s)"))
    ax1.set_title(tr("久坐计时在 desk_walk 回放里的时间线（底色是草稿标注的姿态：蓝 坐，绿 站，灰 没人）",
                     "the sit timer over the desk_walk replay (shading: the draft annotation -- blue sitting, green standing, grey nobody)"),
                  fontsize=11)
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(alpha=0.3)
    # ---- the injected gaps
    colours = {"empty_3s": "#1b9e77", "empty_5s": "#7570b3", "outage_10_7s": "#e7298a"}
    names = {"empty_3s": tr("注入 3 秒漏检", "3 s missed detection"), "empty_5s": tr("注入 5 秒漏检", "5 s missed detection"),
             "outage_10_7s": tr("注入 10.7 秒无记录（断网）", "10.7 s outage (no record)")}
    base = [r for r in tl["after"]["trace"] if 150 <= r[0] <= 250]
    t, s = _sit_curves(base)
    ax2.plot(t, s, color="#bbbbbb", linewidth=1.2, label=tr("不注入", "no gap"))
    for name, g in tl["gaps"].items():
        t, s = _sit_curves(g["trace"])
        ax2.plot(t, s, color=colours[name], linewidth=1.4, label=names[name])
        for side in g["gap_sides"]:
            ax2.axvspan(side["t0"], side["t0"] + side["gap_s"], color=colours[name], alpha=0.15, linewidth=0)
            fired = [e for e in g["events"] if e["t_start"] < side["t0"]]
            txt = tr(f"计时 {side['sit_s_before']:.2f} → {side['sit_s_after']:.2f} s；之后最多 {side['max_sit_next_60_s']:.2f} s",
                     f"timer {side['sit_s_before']:.2f} -> {side['sit_s_after']:.2f} s; at most {side['max_sit_next_60_s']:.2f} s after")
            ty = {"empty_3s": 47, "empty_5s": 41, "outage_10_7s": 25}[name]
            ax2.annotate(txt, (side["t0"] + side["gap_s"], side["sit_s_after"]), xytext=(193, ty), textcoords="data",
                         fontsize=8, color=colours[name], arrowprops=dict(arrowstyle="-", color=colours[name], linewidth=0.6))
    for e in tl["after"]["events"]:
        ax2.plot([e["t_fired"]], [60], marker="*", color="#bbbbbb", markersize=14, linestyle="none")
    ax2.axhline(60, color="#d62728", linestyle="--", linewidth=1)
    ax2.set_xlim(150, 250)
    ax2.set_ylim(0, 80)
    ax2.set_xlabel(tr("录像的秒", "clip seconds"))
    ax2.set_ylabel(tr("已坐时长（秒）", "sit timer (s)"))
    ax2.set_title(tr("漏检和断网时的久坐计时（现在的 PC 代码；都从 170 秒起注入，那时已坐 10.33 秒）：3 秒、5 秒漏检计时接得上，仍在 219.67 秒提醒；10.7 秒断网计时保住但断网期间不计时，这段坐只到 59.61 秒，没有提醒",
                     "the sit timer through a missed detection and an outage (current PC code; every gap from 170 s, 10.33 s sat): the timer carries over a 3 s and a 5 s miss and the alert still comes at 219.67 s; through a 10.7 s outage it holds but does not count, the sit reaches 59.61 s and no alert"),
                  fontsize=10)
    ax2.legend(loc="upper left", fontsize=9)
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_exp5(ev: dict, out: Path, tr):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    e = ev["exp5"]
    s = e["stills"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.6), gridspec_kw={"width_ratios": [1.25, 0.55, 1.2]})
    # ---- detection on the same clip, two chains, with what each count is made of
    ax = axes[0]
    a5, a35 = s["on_a_frames"]["person_frames"]["0.5"], s["on_a_frames"]["person_frames"]["0.35"]
    o5, o35 = s["on_originals"]["person_frames"]["0.5"], s["on_originals"]["person_frames"]["0.35"]
    three = e["three_device"][0]["detection"]
    bars = [(tr("两设备\nGPU ≥0.5\nA 发的 960 宽图", "two-device\nGPU >=0.5\nA's 960-wide frames"), a5["pct"], f"{a5['detected']}/{a5['frames']}", C_GPU),
            (tr("两设备\nGPU ≥0.35\nA 发的 960 宽图", "two-device\nGPU >=0.35\nA's 960-wide frames"), a35["pct"], f"{a35['detected']}/{a35['frames']}", C_GPU_LIGHT),
            (tr("参照\nGPU ≥0.5\n原图 1280×720", "reference\nGPU >=0.5\n1280x720 originals"), o5["pct"], f"{o5['detected']}/{o5['frames']}", "#fdbf6f"),
            (tr("参照\nGPU ≥0.35\n原图 1280×720", "reference\nGPU >=0.35\n1280x720 originals"), o35["pct"], f"{o35['detected']}/{o35['frames']}", "#ffefd5"),
            (tr("三设备\nBPU\n线上的记录", "three-device\nBPU\nlive records"), three["pct"], f"{three['with_person']}/{three['records']}", C_BPU)]
    for i, (label, v, n, colour) in enumerate(bars):
        ax.bar(i, v, color=colour, edgecolor="#333333" if i == 4 else "none", hatch="//" if i == 4 else None)
        ax.text(i, v + 1, f"{v:.1f}%\n{n}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(len(bars)), [b[0] for b in bars], fontsize=8.5)
    ax.set_ylim(0, 118)
    ax.set_ylabel(tr("检出（%）", "detected (%)"))
    ax.set_title(tr("同一段录像上检出画面里有人（room1 的人在三米外；坐姿和站姿都在分母里）",
                    "finding a person on the same clip (3 m away; sitting and standing frames both counted)"), fontsize=10.5)
    ax.grid(axis="y", alpha=0.3)
    # ---- what reaches the PC
    ax = axes[1]
    two_kb = e["two_device"]["a_to_pc_kb_per_s"]
    three_rec = e["three_device"][0]["bytes_to_pc"]["room1"]
    three_kb = three_rec["kb_per_s"]
    ax.bar([0, 1], [two_kb, three_kb], color=[C_GPU, C_BPU], width=0.6)
    ax.set_yscale("log")
    for i, v in enumerate((two_kb, three_kb)):
        ax.text(i, v * 1.25, f"{v:g} KB/s", ha="center", va="bottom", fontsize=10)
    ax.set_xticks([0, 1], [tr("两设备\nJPEG 画面到 PC", "two-device\nJPEG frames to the PC"), tr("三设备\n只有关键点到 PC", "three-device\nkeypoints only")], fontsize=9)
    ax.set_ylim(1, 3000)
    ax.set_ylabel(tr("到 PC 的码率（KB/s，log 轴）", "to the PC (KB/s, log)"))
    ax.set_title(tr(f"到 PC 的码率（{e['two_device']['a_to_pc_kb_per_frame']} KB 一帧，{three_rec['bytes_per_record_with_person']:.0f} B 一条带人的记录）",
                    f"what reaches the PC ({e['two_device']['a_to_pc_kb_per_frame']} KB a frame, {three_rec['bytes_per_record_with_person']:.0f} B a record with a person)"),
                 fontsize=10)
    ax.grid(axis="y", alpha=0.3, which="both")
    # ---- the timelines
    ax = axes[2]
    strips = [(tr("两设备 GPU ≥0.5", "two-device GPU >=0.5"), e["two_device"]["by_threshold"]["0.5"]["posture_runs"]),
              (tr("两设备 GPU ≥0.35", "two-device GPU >=0.35"), e["two_device"]["by_threshold"]["0.35"]["posture_runs"]),
              (tr("三设备 BPU（回放记录）", "three-device BPU (replay records)"), e["three_device"][0]["timeline"]["posture_runs"])]
    for i, (label, runs) in enumerate(strips):
        y = len(strips) - 1 - i
        for r in runs:
            ax.broken_barh([(r["t_start"], r["t_end"] - r["t_start"])], (y - 0.35, 0.7), color=POSTURE_COLORS.get(r["posture"], "#bbbbbb"))
    ax.set_yticks(range(len(strips)), [s_[0] for s_ in reversed(strips)], fontsize=9)
    ax.set_xlim(0, 250)
    ax.set_ylim(-0.6, len(strips) - 0.4)
    ax.set_xlabel(tr("录像的秒", "clip seconds"))
    ax.set_title(tr("三条时间线：第一段坐（0–28.5 秒，含背对）两设备只看到开头，三设备看到 31 秒",
                    "three timelines: the first sit (0-28.5 s, back turned) -- the two-device chain sees only its start, the three-device one 31 s"),
                 fontsize=10)
    ax.legend(handles=[Patch(color=POSTURE_COLORS[k], label=l) for k, l in (("sitting", tr("坐", "sitting")), ("standing", tr("站", "standing")),
                                                                           ("squat_or_bend", tr("蹲或弯腰", "squat/bend")), ("unknown", tr("未知", "unknown")))],
              fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4)
    fig.suptitle(tr("实验 5：去掉 B 的对照——两设备（A 的帧直连 PC，GPU；PC 上模拟，没有树莓派）对三设备（A → X3 → PC，BPU；板上回放，A 由 PC 顶替）",
                    "Experiment 5: the chain without B -- two devices (A's frames straight to the PC, GPU; simulated on the PC, no Raspberry Pi) "
                    "against three (A -> X3 -> PC, BPU; the board replay, A standing in for the Pi)"),
                 fontsize=11.5)
    fig.text(0.5, 0.015,
             tr("口径：GPU 的四根柱子数的是每 5 帧取 1 的静帧（标注有人的 1076 张；两根“参照”柱子按这 1076 张算，同一模型在其中 GPU 时间线给了朝向的 1045 张上是 880/1045 = 84.2 %，见 benchmarks.md 第 2 节）；"
                "“A 发的 960 宽图”是 1280×720 的相机 JPEG 缩到 960 宽、质量 75 再解码，即 B（或两设备里的 PC）收到的那张图；"
                "0.35 是这个 GPU 引擎自己的下限，再低的分它不给。BPU 那根数的是板上回放里标注有人的那几段内的记录（13.6 帧/秒），两边不是同一种数法，两列的检出率不能相减。"
                "两设备那半是 PC 上的模拟：没有网络、固定 75 毫秒延迟、每帧都喂（没有空记录节流），对它有利；三设备那半的回放里 A 由 PC 顶替。",
                "Counting: the four GPU bars are over the stills, every 5th frame (1076 with a person by the annotation; the two \"reference\" bars use all 1076 -- "
                "on the 1045 of them the GPU timeline gave a facing for, the same model scores 880/1045 = 84.2 %, benchmarks.md section 2); "
                "\"A's 960-wide frames\" are the 1280x720 camera JPEGs "
                "scaled to 960 wide at quality 75 and decoded again -- the picture B (or the two-device PC) receives; 0.35 is the GPU engine's own floor. "
                "The BPU bar counts the records inside the annotated person rows of the board replay (13.6 frames/s): not the same counting, so the two detection rates are not to be subtracted. "
                "The two-device half is a simulation on the PC: no network, a fixed 75 ms delay, every frame fed (no empty-record throttle) -- in its favour; "
                "in the three-device replay A was the PC, not the Pi."),
             ha="center", va="bottom", fontsize=8.5, color="#333333", wrap=True)
    fig.tight_layout(rect=(0, 0.09, 1, 0.95))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def draw(ev: dict, out_dir: Path) -> list[str]:
    tr = Labels()
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, fn in (("detection_posture.png", fig_detection_posture), ("keypoints_agreement.png", fig_keypoints),
                     ("latency_segments.png", fig_latency), ("sit_timeline.png", fig_sit_timeline), ("exp5_two_vs_three.png", fig_exp5)):
        fn(ev, out_dir / name, tr)
        written.append(name)
        print(f"written: {_rel(out_dir / name)}")
    if not tr.zh:
        print("no CJK font found: the labels are English")
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="the figures of docs/figures from the numbers of docs/benchmarks.md")
    ap.add_argument("--collect", action="store_true", help="rebuild docs/figures/evidence.json from data/ first")
    ap.add_argument("--stats-dir", type=Path, default=ROOT / "data" / "selftest_clips" / "_stats_20261223",
                    help="selftest_clip_stats.py outputs: <set>_kps025.json, <set>_kps040.json")
    ap.add_argument("--exp5", type=Path, default=ROOT / "data" / "exp5" / "exp5_20261223.json", help="scripts/exp5_two_vs_three.py --json")
    ap.add_argument("--gaps-dir", type=Path, default=ROOT / "data" / "pcside",
                    help="scripts/inject_gaps.py outputs: ref.json, empty1703.json, trace_empty1703.csv, ...")
    ap.add_argument("--replay-before", type=Path, default=ROOT / "data" / "e2e_replay" / "desk_walk_20261223_083244",
                    help="the baseline replay (trace.csv of its live pipeline)")
    ap.add_argument("--replay-after", type=Path, default=ROOT / "data" / "e2e_replay" / "desk_walk_20261223_083244_offline_20261223",
                    help="the same recording replayed offline (trace.csv, timeline.json, latency_room1.json)")
    ap.add_argument("--replay", action="append", default=None, metavar="NAME=DIR",
                    help="a replay run with latency_room1.json, NAME=DIR (repeatable; default: the R1, R2, R3 of section 12.1)")
    ap.add_argument("--smoke-dir", type=Path, default=ROOT / "data" / "obs_smoke", help="smoke recordings: x3impl_smoke_<name>.jsonl and .off")
    ap.add_argument("--annotation", type=Path, default=ROOT / "docs" / "dataset" / "annotations" / "desk_walk_room1.csv")
    ap.add_argument("--out-dir", type=Path, default=FIG_DIR)
    args = ap.parse_args(argv)
    if args.collect:
        default_replays = {"R1": ROOT / "data" / "e2e_replay" / "desk_walk_20261223_183628",
                           "R2": ROOT / "data" / "e2e_replay" / "desk_walk_20261223_184351",
                           "R3": ROOT / "data" / "e2e_replay" / "desk_walk_20261223_184933"}
        args.replays = default_replays if args.replay is None else {name: Path(d) for name, d in (item.split("=", 1) for item in args.replay)}
        ev = collect(args)
        EVIDENCE.parent.mkdir(parents=True, exist_ok=True)
        EVIDENCE.write_text(json.dumps(ev, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"written: {_rel(EVIDENCE)} ({EVIDENCE.stat().st_size // 1024} KB)")
    ev = _json(EVIDENCE)
    draw(ev, args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
