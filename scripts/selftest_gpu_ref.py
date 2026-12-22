"""GPU reference for the BPU self-test stills (b_edge/selftest_bpu.py, design.md 4.7).

    python scripts/selftest_gpu_ref.py            # defaults below
    python scripts/selftest_gpu_ref.py --data b_edge/selftest_data --out b_edge/selftest_data/gpu_ref.jsonl

Runs the PC's pose model (pc/reference_pose, YOLO11n-pose through ONNX Runtime
DirectML) on every still of the manifest and on its horizontal flip, and
writes one JSON line per image:

    {"key": "curl_a_03.jpg" | "curl_a_03.jpg#flip", "posture": "standing", "view": "side",
     "w": 960, "h": 540,
     "persons": [{"box": [l, t, r, b], "score": 0.97, "kps17": [[x, y, c], ... 17]}, ...]}

Coordinates are pixels of that image (of the flipped one for ``#flip`` keys),
COCO order, left/right being the person's own, boxes clipped to the image.
This is the reference for the self-test's GPU gates on these stills only; the
project-wide reference of design.md 7 comes from scripts/gen_records.py.

Runs on the PC.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pc.reference_pose.pose_engine import PoseEngine  # noqa: E402


def entry_for(key, img, engine, tags):
    h, w = img.shape[:2]
    persons = []
    for r in engine.detect(img):
        box = [float(min(max(v, 0.0), w if i % 2 == 0 else h)) for i, v in enumerate(r.box)]
        persons.append({"box": [round(v, 2) for v in box], "score": round(float(r.score), 4),
                        "kps17": [[round(float(x), 2), round(float(y), 2), round(float(c), 4)]
                                  for x, y, c in r.keypoints]})
    persons.sort(key=lambda p: -p["score"])
    return {"key": key, "w": w, "h": h, "posture": tags.get("posture"), "view": tags.get("view"),
            "persons": persons}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="GPU reference for the BPU self-test stills")
    ap.add_argument("--data", type=Path, default=ROOT / "b_edge" / "selftest_data")
    ap.add_argument("--out", type=Path, default=None, help="default: <data>/gpu_ref.jsonl")
    ap.add_argument("--model", default=str(ROOT / "models" / "yolo11n-pose.onnx"))
    args = ap.parse_args(argv)
    out = args.out or args.data / "gpu_ref.jsonl"
    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    engine = PoseEngine(args.model, "dml")
    lines, t_all = [], 0.0
    for e in manifest:
        img = cv2.imread(str(args.data / e["file"]), cv2.IMREAD_COLOR)
        if img is None:
            print(f"cannot read {e['file']}", file=sys.stderr)
            return 1
        t0 = time.perf_counter()
        lines.append(entry_for(e["file"], img, engine, e))
        lines.append(entry_for(e["file"] + "#flip", img[:, ::-1], engine, e))
        t_all += time.perf_counter() - t0
        print(f"{e['file']}: {len(lines[-2]['persons'])} persons, flipped {len(lines[-1]['persons'])}")
    with open(out, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(json.dumps(line, separators=(",", ":")) + "\n")
    print(f"{len(lines)} entries in {out} ({t_all * 1000 / len(lines):.1f} ms per image on the GPU)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
