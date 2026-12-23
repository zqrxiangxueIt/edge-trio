"""Still-frame sets from a recorded clip, for the BPU self-test on the board
(b_edge/selftest_bpu.py) and its GPU reference (scripts/selftest_gpu_ref.py).

    python scripts/extract_clip_frames.py                  # desk_walk, every 5th frame, the three sets below
    python scripts/extract_clip_frames.py --every 15       # 2 frames a second instead of 6
    python scripts/extract_clip_frames.py --zone 480,220,800,640 --zone-long-side 960

A clip is data/clips/<room>/<clip>.mjpg (the camera's own JPEG frames, end to
end, written by v4l2-ctl), <clip>.ts (one kernel capture timestamp per frame)
and <clip>.gpu.csv (the GPU reference timeline, one row per sampled frame,
with the person's ``facing``); the draft annotation is
docs/dataset/annotations/<clip>_<room>.csv (design.md 7).  None of that is
committed; neither is what this writes.

Under <out>/ (default data/selftest_clips/):

    room1_full/   every Nth frame of room 1's clip, the camera's own JPEG bytes -- split
                  on the JPEG markers, not decoded, not re-encoded
    room2_full/   the same from room 2's clip
    room1_zone/   the frames of room1_full with the zone [<x1>, <y1>, <x2>, <y2>] of room 1's
                  full frame cropped out and enlarged until its long side is
                  <zone-long-side> px; this set alone is re-encoded (JPEG, --zone-quality)

Each set has ``manifest.json``, one entry per frame in the order of the
self-test (``file``, ``w``, ``h``, and the tags it reads: ``posture`` from the
annotation at that instant or ``out_of_view`` where the annotation has none,
``view`` from ``facing``), and ``set.json`` saying where the frames came from
and how they were made.  The posture tags are a draft (model output, design.md
7): only the 0-28.5 s of room 1 was corrected by eye, the rest was not.

Runs on the PC (numpy, opencv).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLIPS = ROOT / "data" / "clips"
DEFAULT_ANNOTATIONS = ROOT / "docs" / "dataset" / "annotations"
DEFAULT_OUT = ROOT / "data" / "selftest_clips"
DEFAULT_ZONE = (380, 150, 900, 700)      # the desk in room 1's 1280x720 frame
VIEW_OF = {"back": "back", "front": "front", "side-left": "side", "side-right": "side"}
OUT_OF_VIEW = "out_of_view"
SETS = ("room1_full", "room2_full", "room1_zone")
NOMINAL_FPS = 30.0                       # the annotation's and the GPU timeline's time: t = frame / 30

SOI, EOI, SOS, TEM = 0xD8, 0xD9, 0xDA, 0x01


# ----------------------------------------------------------------- the stream --

def marker_positions(data: np.ndarray):
    """``(pos, mark)``: the offset and the code of every real marker of a JPEG
    stream.  An FF inside entropy-coded data is never a marker: it is followed
    by 00 (a stuffed FF), by D0-D7 (a restart marker) or by more FF (fill
    bytes), so those are filtered out; what is left are markers.  The markers
    of an image embedded in a segment (a thumbnail) are in the list too;
    ``jpeg_frames`` steps over them with the segment's length."""
    ff = np.flatnonzero(data == 0xFF)
    ff = ff[ff + 1 < len(data)]                       # an FF that is the last byte codes nothing
    nxt = data[ff + 1]
    real = ~((nxt == 0x00) | (nxt == 0xFF) | ((nxt >= 0xD0) & (nxt <= 0xD7)))
    return ff[real], nxt[real]


def jpeg_frames(data: np.ndarray) -> list[tuple[int, int]]:
    """``(start, end)`` of every JPEG in ``data``, a stream of JPEGs end to end.

    Walks the structure instead of searching for the next FFD9: from an SOI,
    every segment ends where its length says, the entropy-coded data of an SOS
    ends at the next real marker, and so on up to the EOI.  An FFD9 inside a
    segment (an embedded thumbnail) is not taken for the end of a frame.  A
    stream that does not add up is a ValueError, never a guessed split."""
    pos, mark = marker_positions(data)
    n = len(pos)
    frames, k = [], 0
    while k < n:
        if mark[k] != SOI:
            raise ValueError(f"byte {pos[k]}: expected SOI (FFD8), found FF{mark[k]:02X}")
        start = int(pos[k])
        k += 1
        while True:
            if k >= n:
                raise ValueError(f"the stream ends inside the frame that starts at byte {start} (no EOI)")
            m, p = int(mark[k]), int(pos[k])
            if m == EOI:
                frames.append((start, p + 2))
                k += 1
                break
            if m == SOI:
                raise ValueError(f"byte {p}: SOI inside the frame that starts at byte {start}")
            k += 1
            if m == TEM:
                continue                                  # standalone, no length
            length = (int(data[p + 2]) << 8) | int(data[p + 3])
            if m != SOS:                                  # the next marker sits at the end of the segment
                end = p + 2 + length
                while k < n and pos[k] < end:             # markers of an image embedded in the segment
                    k += 1
                if k >= n or pos[k] != end:
                    where = "nowhere" if k >= n else f"byte {int(pos[k])}"
                    raise ValueError(f"byte {p}: segment FF{m:02X} runs to byte {end}, but the next marker is at {where}")
    if frames and frames[0][0] != 0:
        raise ValueError(f"{frames[0][0]} bytes before the first frame, which starts at byte {frames[0][0]}")
    if frames and frames[-1][1] != len(data):
        raise ValueError(f"{len(data) - frames[-1][1]} bytes after the last frame, which ends at byte {frames[-1][1]}")
    for (_, b), (c, _) in zip(frames, frames[1:]):
        if b != c:
            raise ValueError(f"{c - b} bytes between the frame that ends at {b} and the next one at {c}")
    return frames


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ------------------------------------------------------------- the side files --

def read_ts(path: Path) -> tuple[float, list[float]]:
    """``(mono_offset, stamps)`` of a clip's .ts: the first line is
    ``# mono_offset <wall - monotonic>``, then one CLOCK_MONOTONIC capture time per frame."""
    offset, stamps = None, []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                if line.startswith("# mono_offset"):
                    offset = float(line.split()[2])
                continue
            stamps.append(float(line))
    if offset is None or not stamps:
        raise ValueError(f"{path}: no '# mono_offset' header or no timestamps")
    return offset, stamps


def read_rows(path: Path) -> list[dict]:
    """CSV rows of a file whose comment lines start with ``#`` (and that may
    keep blank lines between its comment block and its header)."""
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(l for l in f if l.strip() and not l.lstrip().startswith("#")))


def read_annotations(path: Path) -> list[tuple[float, float, str, str]]:
    """``(t_start, t_end, posture, note)`` rows of an annotation (design.md 7)."""
    rows = [(float(r["t_start"]), float(r["t_end"]), r["posture"].strip(), (r.get("note") or "").strip())
            for r in read_rows(path)]
    if not rows:
        raise ValueError(f"{path}: no rows")
    return rows


def posture_at(rows, t: float) -> tuple[str, str]:
    """``(posture, note)`` of the annotation row that holds ``t``;
    (``out_of_view``, ``"unannotated"``) where no row does."""
    for t0, t1, posture, note in rows:
        if t0 <= t < t1:
            return posture, note
    return OUT_OF_VIEW, "unannotated"


def read_gpu_timeline(path: Path) -> dict[int, dict]:
    """``{frame: row}`` of the GPU reference timeline (one row per sampled frame)."""
    return {int(r["frame"]): r for r in read_rows(path)}


def parse_zone(text: str) -> tuple[int, int, int, int]:
    try:
        x1, y1, x2, y2 = (int(v) for v in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"--zone expects X1,Y1,X2,Y2, got {text!r}") from None
    if not (0 <= x1 < x2 and 0 <= y1 < y2):
        raise argparse.ArgumentTypeError(f"--zone needs 0 <= x1 < x2 and 0 <= y1 < y2, got {text!r}")
    return x1, y1, x2, y2


def zone_size(crop_w: int, crop_h: int, long_side: int) -> tuple[int, int, float]:
    """``(w, h, scale)`` of a ``crop_w x crop_h`` zone enlarged to ``long_side`` on its
    longer side; the width is kept even (NV12 needs even sizes on the board)."""
    scale = long_side / max(crop_w, crop_h)
    return int(round(crop_w * scale)) & ~1, int(round(crop_h * scale)), scale


# ------------------------------------------------------------------ the sets --

def entries_for(room: str, clip: str, indices, stamps, rows, gpu) -> list[dict]:
    """One manifest entry (before ``file``, ``w`` and ``h``) per sampled frame."""
    out = []
    for i in indices:
        posture, note = posture_at(rows, i / NOMINAL_FPS)
        g = gpu.get(int(i), {})
        facing = (g.get("facing") or "").strip()
        out.append({"clip": clip, "room": room, "frame": int(i), "t_s": round(i / NOMINAL_FPS, 4),
                    "t_capture_s": round(stamps[i] - stamps[0], 6), "posture": posture,
                    "annotation_note": note, "facing": facing, "view": VIEW_OF.get(facing),
                    "gpu_present": int(g.get("present") or 0), "gpu_posture": g.get("posture_hz") or None})
    return out


def write_full(out_dir: Path, data: np.ndarray, frames, entries, src_size) -> dict:
    """The camera's own bytes, one file per sampled frame (frames of an earlier
    run that this one does not write are removed, so the directory holds the set)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("*.jpg"):
        stale.unlink()
    for e in entries:
        s, end = frames[e["frame"]]
        name = f"f{e['frame']:05d}.jpg"
        (out_dir / name).write_bytes(data[s:end].tobytes())
        e.update({"file": name, "w": src_size[0], "h": src_size[1]})
    return {"made_of": "the camera's own JPEG frames, split on the JPEG markers, not re-encoded"}


def write_zone(out_dir: Path, data: np.ndarray, frames, entries, src_size, zone, long_side, quality) -> dict:
    """The same frames with ``zone`` cropped out and enlarged; re-encoded (frames
    of an earlier run that this one does not write are removed)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("*.jpg"):
        stale.unlink()
    x1, y1, x2, y2 = zone
    w, h, scale = zone_size(x2 - x1, y2 - y1, long_side)
    for e in entries:
        s, end = frames[e["frame"]]
        img = cv2.imdecode(data[s:end], cv2.IMREAD_COLOR)
        if img is None or (img.shape[1], img.shape[0]) != tuple(src_size):
            raise ValueError(f"frame {e['frame']} does not decode to {src_size[0]}x{src_size[1]}")
        crop = img[y1:y2, x1:x2]
        enlarged = cv2.resize(crop, (w, h), interpolation=cv2.INTER_CUBIC)
        name = f"f{e['frame']:05d}.jpg"
        cv2.imwrite(str(out_dir / name), enlarged, [cv2.IMWRITE_JPEG_QUALITY, quality])
        e.update({"file": name, "w": w, "h": h, "crop": list(zone), "scale": round(scale, 6)})
    return {"made_of": f"the same frames as room1_full: zone {list(zone)} of the {src_size[0]}x{src_size[1]} frame "
                       f"cropped out, enlarged by {scale:.4f} to {w}x{h} (cv2 INTER_CUBIC), re-encoded as JPEG q{quality}",
            "to_full_frame": "x_full = crop[0] + x_zone / scale, y_full = crop[1] + y_zone / scale"}


def load_clip(clips: Path, annotations: Path, room: str, clip: str):
    """``(data, frames, stamps, rows, gpu, src_size, info)`` of one room's clip:
    the whole .mjpg as bytes, the (start, end) of each JPEG, the capture times,
    the annotation, the GPU timeline, the frame size and a description."""
    mjpg, ts = clips / room / f"{clip}.mjpg", clips / room / f"{clip}.ts"
    gpu_csv, annot = clips / room / f"{clip}.gpu.csv", annotations / f"{clip}_{room}.csv"
    missing = [str(p) for p in (mjpg, ts, annot) if not p.is_file()]
    if missing:
        raise FileNotFoundError("missing: " + ", ".join(missing))
    data = np.fromfile(mjpg, dtype=np.uint8)
    offset, stamps = read_ts(ts)
    frames = jpeg_frames(data)
    if len(frames) != len(stamps):
        raise ValueError(f"{mjpg}: {len(frames)} JPEG frames but {len(stamps)} timestamps in {ts.name}")
    head = cv2.imdecode(data[frames[0][0]:frames[0][1]], cv2.IMREAD_COLOR)
    if head is None:
        raise ValueError(f"{mjpg}: the first frame does not decode")
    src_size = (int(head.shape[1]), int(head.shape[0]))
    info = {"file": f"{room}/{mjpg.name}", "sha256": sha256_of(mjpg), "bytes": int(data.size),
            "frames": len(frames), "frame_size": list(src_size), "mono_offset": offset,
            "capture_span_s": round(stamps[-1] - stamps[0], 3)}
    return (data, frames, stamps, read_annotations(annot), read_gpu_timeline(gpu_csv) if gpu_csv.is_file() else {},
            src_size, info)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="still-frame sets from a recorded clip for the BPU self-test")
    ap.add_argument("--clip", default="desk_walk")
    ap.add_argument("--clips", type=Path, default=DEFAULT_CLIPS, help="data/clips (default)")
    ap.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="default: data/selftest_clips (not committed)")
    ap.add_argument("--every", type=int, default=5, help="keep every Nth frame (default 5: 6 frames a second at 30)")
    ap.add_argument("--rooms", nargs="*", default=["room1", "room2"])
    ap.add_argument("--no-zone", action="store_true", help="do not make room1_zone")
    ap.add_argument("--zone", type=parse_zone, default=DEFAULT_ZONE, metavar="X1,Y1,X2,Y2",
                    help=f"the zone of room 1's full frame that room1_zone shows (default {DEFAULT_ZONE})")
    ap.add_argument("--zone-long-side", type=int, default=960, help="long side of the room1_zone frames (default 960)")
    ap.add_argument("--zone-quality", type=int, default=85, help="JPEG quality of the room1_zone frames (default 85)")
    args = ap.parse_args(argv)
    if args.every < 1:
        ap.error("--every must be >= 1")
    if args.zone_long_side < 2:
        ap.error("--zone-long-side must be >= 2")

    clips = {}
    for room in args.rooms:
        clips[room] = load_clip(args.clips, args.annotations, room, args.clip)
        info = clips[room][6]
        print(f"{info['file']}: {info['frames']} frames {info['frame_size'][0]}x{info['frame_size'][1]}, "
              f"{info['bytes'] / 1e6:.0f} MB, sha256 {info['sha256'][:12]}..., {info['capture_span_s']} s of "
              f"capture time; keeping every {args.every}th: {len(range(0, info['frames'], args.every))} frames")
    if "room1" in clips and not args.no_zone:
        x1, y1, x2, y2 = args.zone
        w, h = clips["room1"][5]
        if x2 > w or y2 > h:
            raise ValueError(f"--zone {args.zone} does not fit a {w}x{h} frame")

    sets = {}
    for name in SETS:
        if name == "room1_zone":
            if args.no_zone or "room1" not in clips:
                continue
            data, frames, stamps, rows, gpu, src_size, info = clips["room1"]
            indices = range(0, len(frames), args.every)
            entries = entries_for("room1", args.clip, indices, stamps, rows, gpu)
            how = write_zone(args.out / name, data, frames, entries, src_size, args.zone, args.zone_long_side,
                             args.zone_quality)
        else:
            room = name[:5]
            if room not in clips:
                continue
            data, frames, stamps, rows, gpu, src_size, info = clips[room]
            indices = range(0, len(frames), args.every)
            entries = entries_for(room, args.clip, indices, stamps, rows, gpu)
            how = write_full(args.out / name, data, frames, entries, src_size)
        (args.out / name / "manifest.json").write_text(json.dumps(entries, indent=1) + "\n", encoding="utf-8")
        with_person = sum(1 for e in entries if e["posture"] != OUT_OF_VIEW)
        summary = {"set": name, "clip": args.clip, "source": info, "every": args.every, "frames": len(entries),
                   "with_a_person_by_annotation": with_person, "gpu_present": sum(e["gpu_present"] for e in entries),
                   "frame_size": [entries[0]["w"], entries[0]["h"]], **how,
                   "time_base": "t_s = frame / 30 (the annotation's and the GPU timeline's time); t_capture_s is "
                                "from the kernel timestamps, relative to the first frame"}
        (args.out / name / "set.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        total = sum(p.stat().st_size for p in (args.out / name).glob("*.jpg"))
        sets[name] = summary
        print(f"{args.out / name}: {len(entries)} frames {summary['frame_size'][0]}x{summary['frame_size'][1]}, "
              f"{total / 1e6:.1f} MB, {with_person} with a person by the annotation, "
              f"{summary['gpu_present']} with the GPU seeing one")
    (args.out / "sets.json").write_text(json.dumps(sets, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
