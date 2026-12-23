"""Synthetic obs records for the two rooms (docs/design.md 3.6): no model, no board.

    python scripts/gen_synthetic.py --out data/synth/walk.jsonl
    python scripts/gen_synthetic.py --out x.jsonl --scenario sit --sit-min-demo 60
    python scripts/gen_synthetic.py --out x.jsonl --fps 1 --drop 0.1 --miss 0.2 --unknown room1:10-15
    python scripts/replay_obs.py --file x.jsonl --bind tcp://127.0.0.1:5557   # then into pc.pipeline

The stick figures of tests/synth_pose.py act out a scenario in the two rooms;
the records are what B publishes for such frames (design 3.2), written in the
recording format of scripts/record_obs.py (design 3.6, see pc/records.py): one
JSON per line with the topic, the receive time and the parts in base64.  So one
file serves twice: replayed over ZMQ at its own pace, or read directly by
``python -m pc.pipeline --file x.jsonl``.

What can be made wrong on purpose:

  --fps        record rate of each room (default 15 = target_fps)
  --drop       fraction of records lost on the way B -> PC (their seq is consumed: a gap)
  --miss       fraction of person records replaced by an empty one (a missed detection)
  --unknown    room:t0-t1 with no record at all from that room (link down, B down)

Empty records are thinned to --empty-fps (default 1/s) the way B does it
(design 3.2): the first empty record after a person goes at once, then one a
second.  With person.lost_s at 5 s (2 s before 2026-12-23) that means five
empty records already read as "nobody" (two before) -- the limitation design
3.2 names.

Times: --t0 (default: now minus the duration) is the first frame's t_cap on
B's clock; t_proc = t_cap + --proc-ms; the recorded receive time is t_proc
plus --net-ms.  A person that comes back after more than --lost-s (the
tracker's max_age_s) gets a new id, as B's tracker would give one.

The library (make_records, write_recording) is what the tests use.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import synth_pose as sp  # noqa: E402
from common.protocol import (DetObject, ObsRecord, Person, ThumbHeader, encode_obs_message,  # noqa: E402
                             encode_thumb)
from pc.records import encode_recording_line  # noqa: E402

ROOMS = ("room1", "room2")
KINDS = ("empty", "stand", "walk", "sit", "sit_desk", "lie", "squat", "bend")
B_MS = {"dec": 9.7, "pipe": 18.9, "body": 15.6, "post": 1.3, "total": 35.0}   # the measured p50s, board-notes 1.4
W, H = 960, 540


@dataclass(frozen=True)
class Beat:
    """One stretch of one room: what the camera sees from t0 to t1 (seconds)."""

    room: str
    t0: float
    t1: float
    kind: str               # empty | stand | walk | sit | sit_desk | lie | squat | bend

    def __post_init__(self) -> None:
        if self.room not in ROOMS:
            raise ValueError(f"room must be one of {ROOMS}, got {self.room!r}")
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {self.kind!r}")
        if not self.t1 > self.t0:
            raise ValueError("a beat needs t1 > t0")


# Two ready scenarios.  "walk": one person between the rooms, with a long sit
# at the end; "sit": a person at a desk in room1 from the start (a sit demo).
SCENARIOS = {
    "walk": [
        Beat("room1", 0.0, 20.0, "stand"),
        Beat("room1", 20.0, 27.0, "walk"),
        Beat("room1", 27.0, 75.0, "empty"),
        Beat("room1", 75.0, 78.0, "walk"),
        Beat("room1", 78.0, 1e9, "sit_desk"),
        Beat("room2", 0.0, 40.0, "empty"),
        Beat("room2", 40.0, 47.0, "walk"),
        Beat("room2", 47.0, 50.0, "stand"),
        Beat("room2", 50.0, 100.0, "sit"),
        Beat("room2", 100.0, 1e9, "empty"),
    ],
    "sit": [
        Beat("room1", 0.0, 1e9, "sit_desk"),
        Beat("room2", 0.0, 20.0, "empty"),
        Beat("room2", 20.0, 1e9, "stand"),
    ],
}


def beat_at(beats, room: str, t: float) -> Beat:
    """The beat of `room` that covers `t`; empty when none does."""
    covering = [b for b in beats if b.room == room and b.t0 <= t < b.t1]
    if len(covering) > 1:
        raise ValueError(f"two beats of {room} cover t={t}")
    return covering[0] if covering else Beat(room, t, t + 1.0, "empty")


def pose_at(beat: Beat, t: float, rng) -> np.ndarray:
    """The keypoint array (17, 3) of the figure at time t; empty kinds give None."""
    u = t - beat.t0
    if beat.kind == "stand":
        k = sp.standing_front(hip=(300.0, 300.0))
    elif beat.kind == "walk":
        span = W - 400.0                      # back and forth between x = 200 and x = 760, 90 px/s
        phase = (90.0 * u) % (2.0 * span)
        dx = phase if phase <= span else 2.0 * span - phase
        k = sp.shifted(sp.standing_front(hip=(200.0, 300.0)), dx=dx)
        k[sp.L_KNEE, 1] += 10.0 * math.sin(u * 2.0 * math.pi * 1.4)      # a step: one knee lifts
        k[sp.R_KNEE, 1] -= 10.0 * math.sin(u * 2.0 * math.pi * 1.4)
    elif beat.kind == "sit":
        k = sp.sitting_side(hip=(300.0, 250.0))
    elif beat.kind == "sit_desk":
        k = sp.hide(sp.sitting_front(hip=(300.0, 250.0)), sp.LOWER)   # legs behind the desk
    elif beat.kind == "lie":
        k = sp.lying_side(hip=(300.0, 400.0))
    elif beat.kind == "squat":
        k = sp.squat_side(hip=(300.0, 380.0))
    elif beat.kind == "bend":
        k = sp.bend_side(hip=(300.0, 240.0))
    else:
        return None
    return sp.jitter(k, rng, 0.5)


def box_for(kind: str, kps: np.ndarray) -> list:
    """The detector box: around the visible points, or cut at the desk edge."""
    if kind == "sit_desk":
        return sp.box_of(kps, bottom=254.0)    # the hips at the bottom of the visible body
    box = sp.box_of(kps)
    return [max(0.0, box[0]), max(0.0, box[1]), min(float(W), box[2]), min(float(H), box[3])]


def _kps_json(kps: np.ndarray) -> list:
    out = []
    for x, y, c in kps:
        if c <= 0.0 or not (math.isfinite(x) and math.isfinite(y)):
            out.append([-1.0, -1.0, 0.0])      # invisible, as on the wire (design 3.2)
        else:
            out.append([round(float(min(max(x, 0.0), W)), 2), round(float(min(max(y, 0.0), H)), 2),
                        round(float(c), 3)])
    return out


def _thumb_jpeg(kps: np.ndarray, w: int = 320):
    """A stick figure on a grey background, the size of a thumb (needs opencv)."""
    import cv2
    h = int(round(w * H / W / 2.0)) * 2
    img = np.full((h, w, 3), 200, np.uint8)
    s = w / W
    pts = [(float(kps[i, 0]) * s, float(kps[i, 1]) * s) if kps[i, 2] > 0 else None for i in range(17)]
    bones = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15),
             (12, 14), (14, 16), (0, 5), (0, 6)]
    for a, b in bones:
        if pts[a] is not None and pts[b] is not None:
            cv2.line(img, (int(pts[a][0]), int(pts[a][1])), (int(pts[b][0]), int(pts[b][1])), (30, 30, 200), 2)
    for p in pts:
        if p is not None:
            cv2.circle(img, (int(p[0]), int(p[1])), 2, (20, 20, 20), -1)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        raise RuntimeError("cv2.imencode failed")
    return buf.tobytes(), w, h


def _parse_unknown(items) -> list[tuple[str, float, float]]:
    """--unknown items, "room:t0-t1".  A malformed one is a ValueError (main
    turns it into exit code 2)."""
    out = []
    for item in items or ():
        room, sep, span = item.partition(":")
        t0, sep2, t1 = span.partition("-")
        if not (sep and sep2) or room not in ROOMS:
            raise ValueError(f"--unknown wants room:t0-t1 (rooms {ROOMS}), got {item!r}")
        try:
            a, b = float(t0), float(t1)
        except ValueError:
            raise ValueError(f"--unknown wants numbers, got {item!r}") from None
        if not b > a:
            raise ValueError(f"--unknown wants t1 > t0, got {item!r}")
        out.append((room, a, b))
    return out


def make_records(beats, duration: float, *, fps: float = 15.0, drop: float = 0.0, miss: float = 0.0,
                 unknown=(), t0: float | None = None, session: str = "9f2c1a7e", seed: int = 1,
                 proc_s: float = 0.035, net_s: float = 0.005, empty_fps: float = 1.0,
                 lost_s: float = 2.0, thumbs: bool = False, thumb_w: int = 320) -> list[dict]:
    """The recording's messages, sorted by receive time:
    ``[{"topic": "obs", "rx": float, "parts": [bytes, ...]}, ...]`` (parts
    after the topic, as ZMQ gives them).

    `beats` (see Beat) say what each room's camera sees; between t0 and
    duration every room frames at `fps`.  Records are lost with probability
    `drop`; a person record becomes an empty one with probability `miss`;
    inside an `unknown` interval (room, t0, t1) a room sends nothing and its
    seq jumps, as after a dead link.  Deterministic for a given seed.
    """
    if fps <= 0:
        raise ValueError("fps must be > 0")
    if not (0.0 <= drop < 1.0 and 0.0 <= miss < 1.0):
        raise ValueError("drop and miss are fractions in [0, 1)")
    if duration <= 0:
        raise ValueError("duration must be > 0")
    rng = np.random.default_rng(seed)
    t0 = time.time() - duration - 2.0 if t0 is None else float(t0)
    state = {room: {"seq": 0, "a_seq": 0, "id": 0, "last_seen": None, "last_empty": None,
                    "last_thumb": None, "last_objects": None} for room in ROOMS}
    out: list[dict] = []
    n_frames = int(math.ceil(duration * fps - 1e-9))
    for k in range(n_frames):
        t = t0 + k / fps
        for room in ROOMS:
            st = state[room]
            if any(r == room and a <= t - t0 < b for r, a, b in unknown):   # seconds from the first frame
                st["seq"] += 1                     # lost with the link: PC sees a gap
                st["a_seq"] += 1
                st["last_seen"] = None
                continue
            beat = beat_at(beats, room, t - t0)   # beats count from the first frame
            kps = None if beat.kind == "empty" else pose_at(beat, t, rng)
            if kps is not None and rng.random() < miss:
                kps = None                         # a missed detection
            empty = kps is None
            if empty and st["last_empty"] is not None and empty_fps > 0 \
                    and t - st["last_empty"] < 1.0 / empty_fps - 1e-9:
                continue                           # B's thinning of empty records (design 3.2)
            if rng.random() < drop:
                st["seq"] += 1                     # lost on the way: the seq is consumed
                st["a_seq"] += 1
                if empty:
                    st["last_empty"] = t
                continue
            persons = ()
            objects = None
            if empty:
                st["last_empty"] = t
            else:
                # B's tracker keeps an id through misses up to max_age_s (= person.lost_s)
                # and never reuses one: back after longer than that is a new id (design 3.2)
                if st["last_seen"] is None or t - st["last_seen"] > lost_s:
                    st["id"] += 1
                st["last_seen"] = t
                st["last_empty"] = None
                persons = (Person(id=st["id"], box=tuple(box_for(beat.kind, kps)), score=0.97,
                                  kps=_kps_json(kps)),)
                if beat.kind in ("sit", "sit_desk") and (st["last_objects"] is None or t - st["last_objects"] >= 1.0):
                    objects = (DetObject(cls="chair", box=(0.0, 300.0, 220.0, 540.0), score=0.81),)
                    st["last_objects"] = t                     # B's SSD runs about once a second (design 3.4)
            st["seq"] += 1
            st["a_seq"] += 1
            kw = dict(session=session, room=room, seq=st["seq"], t_cap=round(t, 4),
                      t_proc=round(t + proc_s, 4), w=W, h=H, producer="bpu", b_ms=dict(B_MS),
                      persons=persons)
            if room == "room1":
                kw.update(a_seq=st["a_seq"], a_mode="raw", a_gate=None)
            if objects is not None:
                kw["objects"] = objects
            rec = ObsRecord(**kw)
            rx = t + proc_s + net_s + float(rng.uniform(0.0, 0.004))   # B's work, the network, some jitter
            out.append({"topic": "obs", "rx": rx, "parts": encode_obs_message(rec)[1:]})
            if thumbs and (st["last_thumb"] is None or t - st["last_thumb"] >= 1.0):
                jpeg, tw, th = _thumb_jpeg(kps if kps is not None else sp.blank(), thumb_w)
                hdr = ThumbHeader(session=session, room=room, seq=st["seq"], t_cap=round(t, 4), w=tw, h=th)
                out.append({"topic": "thumb", "rx": rx + 0.001, "parts": encode_thumb(hdr, jpeg)[1:]})
                st["last_thumb"] = t
    out.sort(key=lambda m: m["rx"])
    return out


def write_recording(path, messages) -> dict:
    """Write make_records() output as the jsonl a recorder would have written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for m in messages:
            f.write(encode_recording_line(m["topic"], m["rx"], m["parts"]) + "\n")
            counts[m["topic"]] = counts.get(m["topic"], 0) + 1
    counts["bytes"] = path.stat().st_size
    return counts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Synthetic obs records of two rooms, in the recording format (design 3.6)")
    ap.add_argument("--out", required=True, help="output .jsonl")
    ap.add_argument("--scenario", choices=sorted(SCENARIOS), default="walk")
    ap.add_argument("--duration", type=float, default=120.0, help="seconds of recording")
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--drop", type=float, default=0.0, help="fraction of records lost B -> PC")
    ap.add_argument("--miss", type=float, default=0.0, help="fraction of person records that come out empty")
    ap.add_argument("--unknown", action="append", default=[], metavar="ROOM:T0-T1",
                    help="no record from ROOM between T0 and T1 seconds (repeatable)")
    ap.add_argument("--empty-fps", type=float, default=1.0, help="empty records per second (0: every frame)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--t0", type=float, default=None, help="t_cap of the first frame on B's clock (default: now - duration)")
    ap.add_argument("--proc-ms", type=float, default=35.0, help="B's processing time per record")
    ap.add_argument("--net-ms", type=float, default=5.0, help="B -> PC transport time")
    ap.add_argument("--thumbs", action="store_true", help="also one thumbnail per room per second (needs opencv)")
    args = ap.parse_args(argv)
    try:
        unknown = _parse_unknown(args.unknown)
        msgs = make_records(SCENARIOS[args.scenario], args.duration, fps=args.fps, drop=args.drop,
                            miss=args.miss, unknown=unknown, t0=args.t0, seed=args.seed,
                            proc_s=args.proc_ms / 1000.0, net_s=args.net_ms / 1000.0,
                            empty_fps=args.empty_fps, thumbs=args.thumbs)
        counts = write_recording(args.out, msgs)
    except (ValueError, OSError) as e:
        print(f"gen_synthetic: {e}", file=sys.stderr)
        return 2
    print(json.dumps({"out": str(args.out), **counts}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
