"""Board-only: the vendor's mono2d_body_detection node on the self-test stills.

    python3 scripts/x3_probe/vendor_body_kps.py [--data b_edge/selftest_data]
        [--out b_edge/selftest_data/vendor_ref.jsonl] [--frames N] [--topic /vendor_mono2d]

Re-executes itself under bash with the TROS environment sourced, then runs the
vendor's chain for local images (CAM_TYPE=fb in mono2d_body_detection.launch.py):
hobot_image_publisher hands the JPEGs on as CompressedImage (/image),
hobot_codec decodes them into zero-copy HbmMsg1080P (/hbmem_img), and
mono2d_body_detection consumes those with its default is_shared_mem_sub and
publishes ``ai_msgs/msg/PerceptionTargets``.  This script records those
messages and writes one JSON line per frame for the self-test's "解码对厂商"
gate (design.md 4.7):

    {"key": "curl_a_03.jpg", "w": 960, "h": 540,
     "model": ".../multitask_body_head_face_hand_kps_960x544.hbm",
     "persons": [{"type": "body", "box": [l, t, r, b], "score": 0.97,
                  "kps19": [[x, y, c], ... 19]}, ...]}

Coordinates are pixels of that frame; the node uses the 9-output model and the
vendor's own parser, so this is the vendor's answer, not ours.  The codec
renames every frame to a running number, so one frame is published at a time:
the publisher is started on a folder holding just that frame, ``--settle``
answers are awaited, the last one is kept, and the publisher is stopped again.

The nodes use BPU core "any": run this while no bpu_server is running.  The
ROS processes are stopped at the end whatever happens.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SETUP_BASH = "/opt/tros/humble/setup.bash"
DET_DIR = "/opt/tros/humble/lib/mono2d_body_detection"
DET_MODEL = DET_DIR + "/config/multitask_body_head_face_hand_kps_960x544.hbm"


def under_tros() -> bool:
    return "tros" in os.environ.get("AMENT_PREFIX_PATH", "") and "ROS_DISTRO" in os.environ


def reexec_under_tros() -> None:
    """Start this script again through bash with the TROS environment sourced
    (``$0`` is this file, ``"$@"`` the original arguments)."""
    cmd = ["bash", "-c", f'source {SETUP_BASH} && exec python3 "$0" "$@"', os.path.abspath(__file__)]
    os.execvp("bash", cmd + sys.argv[1:])


def parse_bodies(msg):
    """The body_kps targets of a PerceptionTargets message as the reference sees them."""
    persons = []
    for t in msg.targets:
        kps = [p for p in t.points if p.type == "body_kps" and len(p.point) == 19]
        bodies = [r for r in t.rois if r.type == "body"]
        if not kps or not bodies:
            continue
        r = bodies[0].rect
        conf = [float(c) for c in kps[0].confidence] if len(kps[0].confidence) == 19 else [0.0] * 19
        persons.append({"type": "body",
                        "box": [float(r.x_offset), float(r.y_offset),
                                float(r.x_offset + r.width), float(r.y_offset + r.height)],
                        "score": max(conf),          # the roi's own confidence field is left at 0
                        "kps19": [[float(q.x), float(q.y), conf[i]] for i, q in enumerate(kps[0].point)]})
    return persons


def stop(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGINT)
        except ProcessLookupError:
            pass
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        proc.wait(timeout=15)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="vendor mono2d_body_detection on the self-test stills")
    ap.add_argument("--data", type=Path, default=ROOT / "b_edge" / "selftest_data")
    ap.add_argument("--out", type=Path, default=ROOT / "b_edge" / "selftest_data" / "vendor_ref.jsonl")
    ap.add_argument("--frames", type=int, default=0, help="only the first N frames (0: all)")
    ap.add_argument("--topic", default="/vendor_mono2d")
    ap.add_argument("--fps", type=int, default=2, help="image publisher rate")
    ap.add_argument("--warmup", type=float, default=10.0,
                    help="seconds the codec and the detection node get to discover each other first")
    ap.add_argument("--settle", type=int, default=4, help="answers per frame before the last one is kept")
    ap.add_argument("--timeout", type=float, default=60.0, help="seconds to wait for one frame's answers")
    ap.add_argument("--keep-log", action="store_true", help="keep the nodes' log (a temp dir) for debugging")
    args = ap.parse_args(argv)
    if not under_tros():
        reexec_under_tros()

    import rclpy
    from ai_msgs.msg import PerceptionTargets

    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    frames = manifest[:args.frames] if args.frames else manifest
    tmp = Path(tempfile.mkdtemp(prefix="vendor_kps_"))
    # The publisher takes one image, a folder of images of one format, or a
    # list of videos; a folder holding one copy is the way to feed it a frame
    # (a list of .jpg paths is refused: "image with format jpg cannot be found").
    folder = tmp / "frames"
    folder.mkdir()
    log = open(tmp / "nodes.log", "wb")
    # `ros2 launch` leaves a /tmp/launch_params_* file behind every time it is
    # interrupted; this run starts one per frame, so remember what was there and
    # take the new ones away at the end.
    import glob
    params_before = set(glob.glob("/tmp/launch_params_*"))
    # The codec and the detection node start first.  The detection node opens
    # its model and configs by relative path, so it runs from its own directory.
    codec = subprocess.Popen(["ros2", "launch", "hobot_codec", "hobot_codec_decode.launch.py",
                              "codec_in_mode:=ros", "codec_out_mode:=shared_mem",
                              "codec_sub_topic:=/image", "codec_pub_topic:=/hbmem_img"],
                             stdout=log, stderr=log, start_new_session=True)
    det = subprocess.Popen(["ros2", "run", "mono2d_body_detection", "mono2d_body_detection", "--ros-args",
                            "-p", f"ai_msg_pub_topic_name:={args.topic}", "--log-level", "warn"],
                           stdout=log, stderr=log, start_new_session=True, cwd=DET_DIR)
    procs = [codec, det]
    seen: dict = {}
    n_msgs = [0]
    latest = {"msg": None}
    debug = bool(os.environ.get("VENDOR_DEBUG"))

    def on_targets(msg):
        n_msgs[0] += 1
        latest["msg"] = msg
        if debug:
            print(f"  msg {n_msgs[0]}: {[(t.type, [r.type for r in t.rois], [p.type for p in t.points]) for t in msg.targets]}",
                  flush=True)

    rclpy.init()
    node = rclpy.create_node("vendor_body_kps_recorder")
    node.create_subscription(PerceptionTargets, args.topic, on_targets, 10)
    try:
        time.sleep(args.warmup)
        for e in frames:
            for f in folder.iterdir():
                f.unlink()
            shutil.copy2(args.data / e["file"], folder / e["file"])
            base = n_msgs[0]
            latest["msg"] = None
            # The publisher goes through its launch file: it brings up the hobot_shm
            # zero-copy environment node the publisher expects (run bare it dies with
            # "the given context is not valid").
            pub = subprocess.Popen(["ros2", "launch", "hobot_image_publisher", "hobot_image_publisher.launch.py",
                                    f"publish_image_source:={folder}", "publish_image_format:=jpg",
                                    "publish_is_loop:=True", "publish_is_shared_mem:=False",
                                    "publish_is_compressed_img_pub:=True", "publish_message_topic_name:=/image",
                                    "publish_name_mode:=1", f"publish_fps:={args.fps}"],
                                   stdout=log, stderr=log, start_new_session=True)
            procs.append(pub)
            deadline = time.monotonic() + args.timeout
            while time.monotonic() < deadline and n_msgs[0] < base + args.settle:
                if det.poll() is not None:
                    raise RuntimeError(f"the vendor detection node exited with {det.returncode}")
                rclpy.spin_once(node, timeout_sec=1.0)
            stop(pub)
            procs.remove(pub)
            msg = latest["msg"]
            if n_msgs[0] == base:
                print(f"{e['file']}: no answer from the vendor node within {args.timeout:.0f} s", flush=True)
                continue
            seen[e["file"]] = {"key": e["file"], "w": int(e["w"]), "h": int(e["h"]), "model": DET_MODEL,
                               "persons": parse_bodies(msg)}
            print(f"{e['file']}: {len(seen[e['file']]['persons'])} bodies from the vendor node "
                  f"({n_msgs[0] - base} answers)", flush=True)
        if det.poll() is not None:
            raise RuntimeError(f"the vendor detection node exited with {det.returncode}")
    except RuntimeError as e:
        print(f"{e}; last lines of the nodes' log:", file=sys.stderr)
        log.flush()
        for line in (tmp / "nodes.log").read_text(errors="replace").splitlines()[-15:]:
            print("  " + line, file=sys.stderr)
    finally:
        node.destroy_node()
        rclpy.shutdown()
        for p in procs:
            stop(p)
        log.close()
        for stale in set(glob.glob("/tmp/launch_params_*")) - params_before:
            try:
                os.unlink(stale)
            except OSError:
                pass
        if args.keep_log:
            print(f"node log kept in {tmp / 'nodes.log'}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)

    missing = [e["file"] for e in frames if e["file"] not in seen]
    with open(args.out, "w", encoding="utf-8") as f:
        for e in frames:
            if e["file"] in seen:
                f.write(json.dumps(seen[e["file"]], separators=(",", ":")) + "\n")
    n_bodies = sum(len(v["persons"]) for v in seen.values())
    print(f"{len(seen)}/{len(frames)} frames, {n_bodies} bodies in all, written to {args.out}"
          + (f"; missing: {missing}" if missing else ""))
    return 0 if not missing else 1


if __name__ == "__main__":
    sys.exit(main())
