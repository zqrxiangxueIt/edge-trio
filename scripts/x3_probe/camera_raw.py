"""Probe: can OpenCV's V4L2 backend hand out the camera's MJPEG frames
unconverted (CAP_PROP_CONVERT_RGB = 0)?  If it can, the bridge reads room2 as
compressed bytes (``rx_kb_per_s`` is then real bytes) and decodes them with the
same cv2.imdecode room1 goes through.  Run on the board:

    ssh ... 'cd /root/edge_trio && python3 scripts/x3_probe/camera_raw.py'
    ... camera_raw.py --node /dev/video8 --width 960 --height 540 --fps 30 --frames 200

Prints what the driver negotiated, the raw frame size / SOI / EOI markers and
the frame rate of raw versus converted reads.
"""

from __future__ import annotations

import argparse
import time

import cv2
import numpy as np


def fourcc_text(value: int) -> str:
    return "".join(chr((value >> 8 * i) & 0xFF) for i in range(4))


def open_camera(node: str, width: int, height: int, fps: int, convert: bool):
    cap = cv2.VideoCapture(node, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {node}")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception as e:          # noqa: BLE001 - a probe reports, it does not hide
        print("BUFFERSIZE not set:", e)
    if not convert:
        cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
    got = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
           fourcc_text(int(cap.get(cv2.CAP_PROP_FOURCC))), cap.get(cv2.CAP_PROP_FPS))
    print(f"convert={convert}: requested {width}x{height} MJPG {fps} fps, negotiated "
          f"{got[0]}x{got[1]} {got[2]} {got[3]} fps, CONVERT_RGB={cap.get(cv2.CAP_PROP_CONVERT_RGB)}, "
          f"BUFFERSIZE={cap.get(cv2.CAP_PROP_BUFFERSIZE)}")
    return cap


def measure(cap, n: int, label: str):
    sizes, gaps = [], []
    t_prev = None
    t0 = time.perf_counter()
    for i in range(n):
        ok, frame = cap.read()
        if not ok:
            print(f"  read {i} failed")
            continue
        now = time.perf_counter()
        if t_prev is not None:
            gaps.append(now - t_prev)
        t_prev = now
        if i < 3 or i == n - 1:
            if frame.ndim == 2 and frame.shape[0] == 1:      # raw compressed bytes
                raw = frame.reshape(-1)
                sov, eoi = np.flatnonzero(raw[:2] == 0xD8), None
                tail = np.flatnonzero(raw[-4:] == 0xD9)
                print(f"  [{label} #{i}] raw shape {frame.shape} {frame.dtype}, SOI {raw[:2].tobytes().hex()}, "
                      f"FFD9 in last 4 bytes: {bool(tail.size)}, last bytes {raw[-4:].tobytes().hex()}, "
                      f"nonzero bytes {int(np.count_nonzero(raw))}")
                sizes.append(int(frame.nbytes))
            else:
                print(f"  [{label} #{i}] decoded shape {frame.shape} {frame.dtype}")
    dt = time.perf_counter() - t0
    g = np.asarray(gaps) * 1000.0
    print(f"{label}: {n} reads in {dt:.2f} s = {n / dt:.1f} fps; gap p50 {np.percentile(g, 50):.1f} ms, "
          f"p95 {np.percentile(g, 95):.1f} ms, max {g.max():.1f} ms"
          + (f"; raw size mean {np.mean(sizes) / 1024:.1f} KB" if sizes else ""))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--node", default="/dev/video8")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--frames", type=int, default=200)
    args = ap.parse_args()
    for convert in (False, True):
        cap = open_camera(args.node, args.width, args.height, args.fps, convert)
        try:
            measure(cap, args.frames, "raw" if not convert else "converted")
        finally:
            cap.release()


if __name__ == "__main__":
    main()
