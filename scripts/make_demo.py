"""Cut a screen recording of the dashboard into the demo clips the README shows.

    python scripts/make_demo.py <recording.mp4> --out docs/demo [--mp4 <file.mp4>]

The recording itself is not published: its power card shows the X3's tailnet
address.  Every output frame has that line replaced by a fixed sentence, and a
caption band under the picture names the step; the long stretch of sitting is
sped up.  The moments that matter (power on, the sedentary alert, the person
showing up in room 2, back in room 1) are found in the picture, not typed in.

Outputs in ``--out``: one animated WebP per step (10 frames/s, 1000 px wide)
plus ``demo.webp`` (all steps in one) for the README, and
``demo_timeline.json`` with the times that were detected and used.  With
``--mp4`` the same cut is also written as an MP4 (30 frames/s, half the
recording's width); OpenCV's encoder cannot set a bit rate, so that file is
large (about 15 MB a minute) and is meant for a submission outside the repo.

Layout constants are for the 2548x1262 capture of this dashboard (2026-12-23);
the script refuses to run on a recording of another size.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SIZE = (2548, 1262)                         # width, height of the recording these constants are for
POWER_CARD_LINE = (2024, 203, 2482, 230)    # x0, y0, x1, y1: the line with the address where the page is not scrolled
SEARCH_X0 = 1900                            # the right-hand column is searched for that line in every frame
POWER_CARD_BG = (34, 26, 21)                # BGR of the card
POWER_TEXT = "已开机：流水线已订阅 X3 发来的记录"
MATCH_THR = 0.6                             # normalized correlation above which the line counts as found
POWER_BUTTON = (2400, 150, 2530, 205)       # the "关机" button: outlined red while the system runs
PANELS = {"room1": (40, 200, 960, 740), "room2": (1040, 200, 1960, 740)}   # picture areas, x0, y0, x1, y1
BANNER = (60, 60, 2400, 100)                # x0, y0, x1, y1: the alert banner's background
FONT = next((p for p in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf",
                         "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
             if Path(p).exists()), None)

OUT_W, FPS_OUT = 1274, 30                   # the picture: half the recording's width
BAND_H = 96                                 # caption band under the picture
WEBP_W, FPS_WEBP = 1000, 10


def skeleton_pixels(frame: np.ndarray, box: tuple[int, int, int, int]) -> int:
    """How many pixels of the green stick figure are inside ``box``."""
    x0, y0, x1, y1 = box
    b, g, r = (frame[y0:y1, x0:x1, i] for i in range(3))
    return int(((g > 170) & (r < 150) & (b < 170)).sum())


def banner_on(frame: np.ndarray) -> bool:
    """The sedentary alert banner: a dark amber strip where the page is otherwise near-black."""
    x0, y0, x1, y1 = BANNER
    med = np.median(frame[y0:y1, x0:x1].reshape(-1, 3), axis=0)
    return bool(med[2] >= 40 and med[0] <= 22)


def running(frame: np.ndarray) -> bool:
    """The red "关机" button is on screen only while the system is powered on."""
    x0, y0, x1, y1 = POWER_BUTTON
    reg = frame[y0:y1, x0:x1].astype(np.int16)
    return bool(((reg[:, :, 2] > reg[:, :, 1] + 40) & (reg[:, :, 2] > reg[:, :, 0] + 40)).sum() > 200)


def find_line(gray: np.ndarray, template: np.ndarray) -> tuple[int, int, float]:
    """Where (x, y, score) the template of the address line is in a grayscale frame."""
    region = gray[:, SEARCH_X0:]
    res = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(res)
    return SEARCH_X0 + loc[0], loc[1], float(score)


def scan(path: Path, fps: float) -> tuple[dict, int]:
    """Read the recording once and note when each thing happens (six looks a second)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        sys.exit(f"cannot open {path}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if (w, h) != SIZE:
        sys.exit(f"the recording is {w}x{h}; this script's layout constants are for {SIZE[0]}x{SIZE[1]}")
    print(f"recording: {n} frames, {fps:.2f} frames/s, {w}x{h}, {n / fps:.1f} s")
    ev = {"power_on": None, "power_off": None, "alert": None, "alert_off": None,
          "room1_present": [], "room2_present": []}
    step = max(1, int(round(fps / 6)))
    run = ban = False
    inside = {"room1": False, "room2": False}
    need = {"room1": 60, "room2": 150}
    for i in range(n):
        if not cap.grab():
            break
        if i % step:
            continue
        ok, fr = cap.retrieve()
        if not ok:
            break
        t = round(i / fps, 2)
        r = running(fr)
        if r and not run and ev["power_on"] is None:
            ev["power_on"] = t
        if not r and run and ev["power_on"] is not None and ev["power_off"] is None:
            ev["power_off"] = t
        run = r
        b = banner_on(fr)
        if b and not ban and ev["alert"] is None:
            ev["alert"] = t
        if not b and ban and ev["alert"] is not None and ev["alert_off"] is None:
            ev["alert_off"] = t
        ban = b
        for room, box in PANELS.items():
            present = skeleton_pixels(fr, box) > need[room]
            if present and not inside[room]:
                ev[f"{room}_present"].append([t, None])
            if not present and inside[room] and ev[f"{room}_present"]:
                ev[f"{room}_present"][-1][1] = t
            inside[room] = present
    for room in PANELS:
        if ev[f"{room}_present"] and ev[f"{room}_present"][-1][1] is None:
            ev[f"{room}_present"][-1][1] = round(n / fps, 2)
    cap.release()
    return ev, n


def build_timeline(ev: dict, duration: float) -> list[dict]:
    """The steps: [start, end) in the recording, the speed-up, and the captions."""
    on = ev["power_on"] if ev["power_on"] is not None else 10.0
    if ev["room1_present"]:
        # the first record with a person in room 1 is the first sure sign that the system
        # is up; the power-on was clicked a few seconds before it
        first = ev["room1_present"][0][0]
        on = first + 9.0
        start = max(0.0, first - 7.0)
    else:
        first = on
        start = max(0.0, on - 2.5)
    alert = ev["alert"] if ev["alert"] is not None else on + 60.0
    longest = lambda room: max(ev[f"{room}_present"], key=lambda ab: ab[1] - ab[0]) if ev[f"{room}_present"] else None
    room2 = longest("room2")
    back = next((a for a, b in ev["room1_present"] if room2 and a > room2[1]), None)
    if back is None:
        back = min(duration - 6.0, alert + 45.0)
    stand = alert + 12.0                       # the banner is up for a while after the person stands
    to_room2 = max(stand + 4.0, room2[0] - 1.5) if room2 else stand + 20.0
    in_room2_end = min(back - 0.5, room2[1] + 1.0) if room2 else back - 0.5
    return [
        {"start": start, "end": on, "speed": 1.0, "clip": "power-on",
         "caption": "① 开机：树莓派只采集和发帧，X3 的 BPU 推理，PC 只凭关键点画出火柴人",
         "sub": "画面里没有视频：房间卡片是静态背景，加上 17 个关键点连成的火柴人"},
        {"start": on, "end": alert - 2.5, "speed": 6.0, "clip": "sitting",
         "caption": "② 坐在书桌前（三米外，各种朝向）：右边的环是已坐时长（6 倍速）",
         "sub": "姿态一直是“坐”；漏检几秒时按保持继续计时"},
        {"start": alert - 2.5, "end": stand, "speed": 1.0, "clip": "alert",
         "caption": "③ 坐满 60 秒：久坐提醒（演示时阈值调成 60 秒，默认 1800 秒）",
         "sub": "事件列表里记下触发时刻和已坐时长；点“知道了”收起横幅"},
        {"start": stand, "end": to_room2, "speed": 2.0, "clip": "stand-up",
         "caption": "④ 起身：已坐时长停住、不清零，“站”的用时开始涨（2 倍速）",
         "sub": "短于 sit.break_s 就坐回来接着算；起身更久才清零"},
        {"start": to_room2, "end": in_room2_end, "speed": 1.5, "clip": "room2",
         "caption": "⑤ 走到房间 2：约 5 秒后房间 1 判为没人，房间 2 的相机看到人（1.5 倍速）",
         "sub": "两个房间的停留时间分别记在右边的用时里"},
        {"start": in_room2_end, "end": min(duration, back + 8.0), "speed": 1.0, "clip": "back",
         "caption": "⑥ 回到书桌前：新的一段坐下，计时从 0 开始",
         "sub": "右下角是链路状况：两个房间的帧率和延迟；“丢帧（按序号）”全程为 0"},
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("recording")
    ap.add_argument("--out", default="docs/demo")
    ap.add_argument("--mp4", help="also write the whole cut as this MP4 (large: see the module docstring)")
    args = ap.parse_args()
    src, out = Path(args.recording), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    cap.release()
    if FONT is None:
        sys.exit("no font with Chinese glyphs found (msyh.ttc / simhei.ttf / Noto Sans CJK)")

    ev, n = scan(src, fps)
    duration = n / fps
    steps = build_timeline(ev, duration)
    print("events:", json.dumps(ev, ensure_ascii=False))
    for s in steps:
        print(f"  {s['clip']:9s} {s['start']:6.1f}-{s['end']:6.1f} s  x{s['speed']}  -> {(s['end'] - s['start']) / s['speed']:5.1f} s")

    # The page was scrolled during the recording, so the line with the address is not always
    # at the same place.  Its picture is taken from a frame with the usual layout (kept in
    # memory only) and looked for in every output frame.
    cap = cv2.VideoCapture(str(src))
    ref_t = ev["alert"] if ev["alert"] is not None else (ev["room1_present"][0][0] + 5.0 if ev["room1_present"] else 20.0)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(ref_t * fps))
    ok, ref = cap.read()
    cap.release()
    rx0, ry0, rx1, ry1 = POWER_CARD_LINE
    template = cv2.cvtColor(ref[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2GRAY) if ok else None
    if template is None or int((template > 120).sum()) < 300:
        sys.exit("could not take the picture of the address line from the reference frame")
    print(f"address line: template {template.shape[1]}x{template.shape[0]} from the frame at {ref_t:.1f} s")

    # which source frame each output frame shows; the list only grows, so one pass through the recording
    plan: list[tuple[int, dict, int]] = []          # source frame index, step, index within the step
    for s in steps:
        s["n_out"] = int(round((s["end"] - s["start"]) / s["speed"] * FPS_OUT))
        for k in range(s["n_out"]):
            plan.append((min(n - 1, int(round((s["start"] + k * s["speed"] / FPS_OUT) * fps))), s, k))
    f_caption, f_sub = ImageFont.truetype(FONT, 30), ImageFont.truetype(FONT, 20)
    f_card = ImageFont.truetype(FONT, 16)     # the recording's own size for that line, written before the downscale

    cap = cv2.VideoCapture(str(src))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_h = round(h * OUT_W / w)
    video = None
    if args.mp4:
        video = cv2.VideoWriter(args.mp4, cv2.VideoWriter_fourcc(*"mp4v"), FPS_OUT, (OUT_W, out_h + BAND_H))
        if not video.isOpened():
            sys.exit(f"could not open {args.mp4} for writing (mp4v)")
    clips: dict[str, list[Image.Image]] = {s["clip"]: [] for s in steps}
    whole: list[Image.Image] = []
    masked = leftover = faint = 0
    i = pos = 0
    while pos < len(plan):
        if not cap.grab():
            break
        want = plan[pos][0]
        if i < want:
            i += 1
            continue
        ok, fr = cap.retrieve()
        if not ok:
            break
        _, s, k = plan[pos]
        pos += 1
        fr = fr.copy()
        gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        tx, ty, score = find_line(gray, template)
        if score >= MATCH_THR:
            th, tw = template.shape
            x0, y0, x1, y1 = tx - 8, ty - 6, tx + 470, ty + th + 6          # to the card's inner right edge
            card = Image.fromarray(cv2.cvtColor(fr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB))
            d = ImageDraw.Draw(card)
            d.rectangle((0, 0, x1 - x0, y1 - y0), fill=POWER_CARD_BG[::-1])
            d.text((6, (y1 - y0) // 2), POWER_TEXT, font=f_card, fill=(176, 176, 176), anchor="lm")
            fr[y0:y1, x0:x1] = cv2.cvtColor(np.asarray(card), cv2.COLOR_RGB2BGR)
            masked += 1
            # and it must be gone: the same picture must not be found anywhere in the right column any more
            if find_line(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), template)[2] >= MATCH_THR:
                leftover += 1
        elif find_line(gray, template)[2] >= 0.45:
            faint += 1          # something similar is on screen, but not the line itself
        im = Image.fromarray(cv2.cvtColor(cv2.resize(fr, (OUT_W, out_h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
        band = Image.new("RGB", (OUT_W, BAND_H), (15, 17, 21))
        d = ImageDraw.Draw(band)
        d.rectangle((0, 0, 6, BAND_H), fill=(216, 160, 48))
        d.text((22, 14), s["caption"], font=f_caption, fill=(236, 238, 241))
        d.text((22, 58), s["sub"], font=f_sub, fill=(160, 166, 174))
        canvas = Image.new("RGB", (OUT_W, out_h + BAND_H))
        canvas.paste(im, (0, 0))
        canvas.paste(band, (0, out_h))
        if video is not None:
            video.write(cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR))
        if k % (FPS_OUT // FPS_WEBP) == 0:
            small = canvas.resize((WEBP_W, round(canvas.height * WEBP_W / OUT_W)), Image.LANCZOS)
            clips[s["clip"]].append(small)
            whole.append(small)
        i += 1
    cap.release()
    if video is not None:
        video.release()
    print(f"address line: masked in {masked} of {len(plan)} frames; still findable afterwards in {leftover}; "
          f"something similar but not it in {faint}")
    if leftover:
        # the files were written, but they must not be published
        sys.exit("the address is still visible in some frames: do not publish these files")

    used = [{"clip": s["clip"], "recording_s": [round(s["start"], 2), round(s["end"], 2)], "speed": s["speed"],
             "out_s": round(s["n_out"] / FPS_OUT, 2), "caption": s["caption"]} for s in steps]
    sizes = {}
    for name, frames in [*clips.items(), ("demo", whole)]:
        p = out / f"{name}.webp"
        frames[0].save(p, save_all=True, append_images=frames[1:], duration=int(1000 / FPS_WEBP), loop=0,
                       quality=76, method=4)
        sizes[p.name] = (p.stat().st_size, len(frames))
    # power_on / power_off come from the button's colour and were wrong for this recording
    # (the card shows other buttons while the system comes up); the cut does not use them
    events = {k: v for k, v in ev.items() if k in ("alert", "alert_off", "room1_present", "room2_present")}
    (out / "demo_timeline.json").write_text(json.dumps({"recording": src.name, "events": events, "steps": used,
                                                       "address_line_masked_frames": masked},
                                                      ensure_ascii=False, indent=1), encoding="utf-8")
    if args.mp4:
        print(f"{args.mp4}: {len(plan)} frames = {len(plan) / FPS_OUT:.1f} s, {Path(args.mp4).stat().st_size / 1e6:.1f} MB")
    for name, (size, count) in sizes.items():
        print(f"  {name}: {count} frames = {count / FPS_WEBP:.1f} s, {size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
