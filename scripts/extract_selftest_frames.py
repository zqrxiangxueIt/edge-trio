"""Extract still frames for the BPU self-test (b_edge/selftest_bpu.py, design.md 4.7).

    python scripts/extract_selftest_frames.py                 # defaults below
    python scripts/extract_selftest_frames.py --n 12 --width 960 --quality 85

Takes ``--n`` frames evenly spread over each clip in ``--videos`` (default:
videos/curl_a.mp4, videos/curl_b.mp4 -- a person doing bicep curls; curl_a is
1920x1080, curl_b is 2160x3840 portrait), resizes them to ``--width`` wide and
writes them as JPEG into ``--out`` (default: b_edge/selftest_data/), plus
manifest.json.  The frames are what B really receives: 960 pixels wide like
A's frames and the X3 camera (design.md 4.4), so the self-test runs the
``scale = 1.0, pad_y = 2`` path on the landscape frames and the letterbox path
(``pad_x`` > 0) on the portrait ones.

Every manifest entry carries two tags the self-test's gates read:

- ``posture``: standing | sitting | lying | ... of the main person (design.md
  7).  The curl clips are ``standing`` throughout.
- ``view``: how the main person faces the camera: ``side`` (profile), ``front``,
  ``back``.  "Left" and "right" of a person can only be told apart on ``back``
  frames: from the front and from these profiles the person's left side is
  always on the image right, so the two hypotheses ("the person's own
  left/right" and "the image's left/right") predict the same picture.

Single stills can be added with ``--extra name=PATH:posture:view``; they are
resized like the frames.  ``bus_full.jpg`` (Ultralytics' ``bus.jpg`` sample
photo, AGPL-3.0 like the YOLO model in models/) is such an extra: two people
seen full length from the front, which the curl clips do not have.  A fourth
field ``:native`` keeps a still at its own size when it is narrower than
``--width`` (no upscaling): ``--extra name=PATH:lying:side:native``.  The
COCO stills (SOURCES.md next to the frames) use it; they are full-body,
sitting, lying and back-view samples, which the curl clips lack.

Runs on the PC (opencv).  The deploy script copies b_edge/ to the board.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VIDEOS = [ROOT / "videos" / "curl_a.mp4", ROOT / "videos" / "curl_b.mp4"]
# What the two clips show: a standing person in profile (curl_a facing right, curl_b left)
DEFAULT_TAGS = {"posture": "standing", "view": "side"}


def parse_extra(spec: str):
    """``name=PATH:posture:view[:native]`` -> (name, path, posture, view, native).

    The fourth field is optional.  A path may contain colons (``C:/x.jpg``), so
    the four-field form is only taken when the last field is ``native``."""
    try:
        name, rest = spec.split("=", 1)
    except ValueError:
        raise argparse.ArgumentTypeError(f"--extra expects name=PATH:posture:view, got {spec!r}") from None
    native = False
    parts = rest.rsplit(":", 3)
    if len(parts) == 4 and parts[3] == "native":
        path_s, posture, view = parts[0], parts[1], parts[2]
        native = True
    else:
        try:
            path_s, posture, view = rest.rsplit(":", 2)
        except ValueError:
            raise argparse.ArgumentTypeError(f"--extra expects name=PATH:posture:view, got {spec!r}") from None
    return name, Path(path_s), posture, view, native


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--videos", nargs="*", type=Path, default=DEFAULT_VIDEOS)
    ap.add_argument("--out", type=Path, default=ROOT / "b_edge" / "selftest_data")
    ap.add_argument("--n", type=int, default=12, help="frames per clip")
    ap.add_argument("--width", type=int, default=960, help="JPEG width (height keeps the aspect)")
    ap.add_argument("--quality", type=int, default=80)
    ap.add_argument("--full-every", type=int, default=0,
                    help="also keep every k-th frame at the clip's native resolution (0: none)")
    ap.add_argument("--extra", action="append", type=parse_extra, default=[], metavar="name=PATH:posture:view",
                    help="add one still (may be repeated)")
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    for old in args.out.glob("*.jpg"):
        old.unlink()
    manifest = []

    def write(name, img, entry):
        cv2.imwrite(str(args.out / name), img, [cv2.IMWRITE_JPEG_QUALITY, args.quality])
        entry.update({"file": name, "w": img.shape[1], "h": img.shape[0]})
        manifest.append(entry)

    for video in args.videos:
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            print(f"cannot open {video}", file=sys.stderr)
            return 1
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        src_w, src_h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        clip = video.stem
        print(f"{clip}: {src_w}x{src_h}, {fps:.3f} fps, {count} frames, {count / fps:.2f} s")
        for k in range(args.n):
            t = (k + 0.5) * (count / fps) / args.n
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, frame = cap.read()
            if not ok:
                print(f"  frame at {t:.2f} s not decoded", file=sys.stderr)
                continue
            scale = args.width / src_w
            size = (args.width, int(round(src_h * scale)) & ~1)
            small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            entry = {"clip": clip, "t_s": round(t, 3), "src_w": src_w, "src_h": src_h, **DEFAULT_TAGS}
            if args.full_every and k % args.full_every == 0:
                full_name = f"{clip}_{k:02d}_full.jpg"
                cv2.imwrite(str(args.out / full_name), frame, [cv2.IMWRITE_JPEG_QUALITY, args.quality])
                entry["full_file"] = full_name
            write(f"{clip}_{k:02d}.jpg", small, entry)
            print(f"  {clip}_{k:02d}.jpg  t={t:.2f} s")
        cap.release()

    for name, path, posture, view, native in args.extra:
        img = cv2.imread(str(path))
        if img is None:
            print(f"cannot read {path}", file=sys.stderr)
            return 1
        src_h, src_w = img.shape[:2]
        scale = args.width / src_w
        if native:
            scale = min(scale, 1.0)        # never upscale: a 640 px still stays 640 px
        size = (max(1, int(round(src_w * scale))), max(1, int(round(src_h * scale)) & ~1))
        small = cv2.resize(img, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC) \
            if size != (src_w, src_h) else img
        name = name[:-4] if name.lower().endswith(".jpg") else name
        write(f"{name}.jpg", small, {"clip": path.name, "src_w": src_w, "src_h": src_h,
                                     "posture": posture, "view": view})
        print(f"  {name}.jpg  from {path}")

    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    total = sum(p.stat().st_size for p in args.out.glob("*.jpg"))
    print(f"{len(manifest)} frames, {total / 1e6:.1f} MB of JPEG in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
