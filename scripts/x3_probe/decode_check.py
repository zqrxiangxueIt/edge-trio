"""Board-only: the "解码自洽" check of design.md 4.7 as a standalone script.

    python3 scripts/x3_probe/decode_check.py [--frame b_edge/selftest_data/curl_a_03.jpg] [--model PATH]

Loads the body model on BPU core 0 through b_edge/bpu.py, runs one inference
twice on the same NV12 frame -- once decoded inside bpu_server, once as raw
tensors decoded here in Python with ``decoders.decode_body_kps`` (the formula
of board-notes.md 1.2) -- and prints the largest difference.  Exit code 0 only
when a person was detected and every coordinate is within 0.5 px; 1 when they
differ or when nothing was compared (no person in the frame); 2 when the frame
cannot be read or the server cannot start.  b_edge/selftest_bpu.py runs the
same check over all its frames; this is for one frame by hand.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from b_edge import bpu, decoders, nv12  # noqa: E402

TOL_PX = 0.5


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="C++ vs Python decode of the body model (design.md 4.7)")
    ap.add_argument("--frame", type=Path, default=ROOT / "b_edge" / "selftest_data" / "curl_a_03.jpg")
    ap.add_argument("--model", default=None, help="default: config x3_models.body_kps")
    ap.add_argument("--core", type=int, default=0)
    args = ap.parse_args(argv)
    img = cv2.imread(str(args.frame), cv2.IMREAD_COLOR)
    if img is None:
        print(f"cannot read {args.frame}", file=sys.stderr)
        return 2
    srv = bpu.BpuServer(args.core, model=args.model or None)
    srv.start()
    try:
        shifts = srv.info["outputs"][srv.kps_output]["shift"]
        frame, _, _, _ = nv12.to_nv12(img, srv.input_w, srv.input_h)
        boxes, kps = srv.infer_body(frame)
        _, tensors = srv.infer_raw(frame)
        py_boxes, py_kps = decoders.decode_body_kps(tensors[srv.box_output], tensors[srv.kps_output], shifts)
        print(f"{args.frame.name}: {len(boxes)} boxes from bpu_server, {len(py_boxes)} from the Python decode")
        if len(boxes) != len(py_boxes):
            print("FAIL: different box counts")
            return 1
        if len(boxes) == 0:
            # nothing compared is no pass: the check has not happened
            print("FAIL: no person in this frame, so nothing was compared; use a frame with a person")
            return 1
        d_box = float(np.abs(py_boxes[:, :4] - boxes[:, :4]).max())
        d_kps = float(np.abs(py_kps[:, :, :2] - kps[:, :, :2]).max())
        d_conf = float(np.abs(py_kps[:, :, 2] - kps[:, :, 2]).max())
        worst = max(d_box, d_kps)
        print(f"largest difference: boxes {d_box:.4f} px, keypoints {d_kps:.4f} px, scores {d_conf:.5f}; "
              f"tolerance {TOL_PX} px -> {'PASS' if worst <= TOL_PX else 'FAIL'}")
        return 0 if worst <= TOL_PX else 1
    finally:
        srv.close()


if __name__ == "__main__":
    sys.exit(main())
