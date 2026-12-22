"""Probe: frame rate of the X3 camera against the V4L2 buffer count.

CAP_PROP_BUFFERSIZE = 1 (what a_edge/sources.py asks for) leaves the driver a
single buffer: between DQBUF and the next QBUF the camera has nothing to fill,
so a reader that takes longer than a frame period sees every other frame.
Measured on the board 2026-12-22 (camera_raw.py): 960x540 MJPG @30 delivered
18.0 fps raw / 14.8 fps converted with BUFFERSIZE = 1.  This script repeats the
measurement with the driver default (4) and with 1, raw and converted.

    python3 scripts/x3_probe/camera_bufsize.py [--node /dev/video8] [--frames 300]
"""

from __future__ import annotations

import argparse
import time

import cv2
import numpy as np


def open_camera(node: str, convert: bool, bufsize):
    cap = cv2.VideoCapture(node, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {node}")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
    cap.set(cv2.CAP_PROP_FPS, 30)
    if bufsize is not None:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, bufsize)
    if not convert:
        cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
    return cap


def measure(cap, n: int, label: str):
    stamps, work = [], []
    for i in range(n):
        t0 = time.perf_counter()
        ok, frame = cap.read()
        t1 = time.perf_counter()
        if not ok:
            print(f"  read {i} failed")
            continue
        stamps.append(t1)
        work.append(t1 - t0)
    stamps = np.asarray(stamps)
    work = np.asarray(work) * 1000.0
    gaps = np.diff(stamps) * 1000.0
    print(f"{label}: {len(stamps)} frames in {stamps[-1] - stamps[0]:.2f} s = {(len(stamps) - 1) / (stamps[-1] - stamps[0]):.1f} fps; "
          f"read() p50 {np.percentile(work, 50):.1f} ms; gap p50 {np.percentile(gaps, 50):.1f} ms "
          f"p95 {np.percentile(gaps, 95):.1f} ms, gaps < 40 ms: {int((gaps < 40).sum())}, 40-70 ms: {int((gaps >= 40).sum())}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--node", default="/dev/video8")
    ap.add_argument("--frames", type=int, default=300)
    args = ap.parse_args()
    for convert in (False, True):
        for bufsize in (None, 1, 2):
            cap = open_camera(args.node, convert, bufsize)
            try:
                cap.read()                      # let the stream settle
                measure(cap, args.frames, f"{'converted' if convert else 'raw      '} bufsize={bufsize}")
            finally:
                cap.release()
            time.sleep(0.5)


if __name__ == "__main__":
    main()
