"""scripts/extract_clip_frames.py: splitting a clip's .mjpg on the JPEG markers
(not on the first FFD9), reading the .ts / annotation / GPU timeline side
files, and the three still-frame sets it writes for the BPU self-test."""

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture()
def tmp_path():
    """pytest's own tmp_path is not writable on this machine (its base dir is C:\temp)."""
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


def load():
    spec = importlib.util.spec_from_file_location("extract_clip_frames", REPO / "scripts" / "extract_clip_frames.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["extract_clip_frames"] = mod
    spec.loader.exec_module(mod)
    return mod


X = load()


def jpeg(w, h, seed):
    """A JPEG of a smooth, detailed picture (a low-resolution noise field, enlarged)."""
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, (max(h // 8, 2), max(w // 8, 2), 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR))
    assert ok
    return buf.tobytes()


# ------------------------------------------------------------ the JPEG stream --

def test_a_stream_of_jpegs_is_split_into_exactly_its_frames():
    parts = [jpeg(64, 48, 1), jpeg(80, 60, 2), jpeg(64, 48, 3)]
    data = np.frombuffer(b"".join(parts), np.uint8)
    frames = X.jpeg_frames(data)
    assert [bytes(data[s:e]) for s, e in frames] == parts
    assert frames[0][0] == 0 and frames[-1][1] == len(data)
    assert all(b == c for (_, b), (c, _) in zip(frames, frames[1:]))


def test_an_ffd9_inside_a_segment_is_not_the_end_of_the_frame():
    """An embedded thumbnail (an FFD9 ... FFD8 pair inside an APPn segment) must not
    cut the frame short: the split follows the segment lengths, not the first FFD9."""
    img = jpeg(64, 48, 4)
    payload = b"\xff\xd9\xff\xd8" + b"\x00" * 20 + b"\xff\xda\x01\x02" + b"\x00" * 10
    app3 = b"\xff\xe3" + (len(payload) + 2).to_bytes(2, "big") + payload
    with_thumb = img[:2] + app3 + img[2:]
    assert cv2.imdecode(np.frombuffer(with_thumb, np.uint8), cv2.IMREAD_COLOR) is not None
    assert with_thumb.find(b"\xff\xd9", 2) < len(with_thumb) - 2          # a naive split would stop here
    stream = np.frombuffer(with_thumb + jpeg(64, 48, 5), np.uint8)
    assert X.jpeg_frames(stream) == [(0, len(with_thumb)), (len(with_thumb), len(stream))]


def test_entropy_coded_ff_bytes_and_restart_markers_are_not_markers():
    noise = np.random.default_rng(8).integers(0, 255, (240, 320, 3), dtype=np.uint8)   # noise: many a stuffed FF
    ok, buf = cv2.imencode(".jpg", noise, [cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_RST_INTERVAL, 4])
    assert ok
    data = buf.tobytes()
    assert data.count(b"\xff\x00") > 10 and any(data.count(bytes([0xFF, 0xD0 + r])) for r in range(8))
    frames = X.jpeg_frames(np.frombuffer(data + data, np.uint8))
    assert frames == [(0, len(data)), (len(data), 2 * len(data))]


@pytest.mark.parametrize("what", ["junk", "truncated", "no_soi", "cut_in_a_segment"])
def test_a_stream_that_does_not_add_up_is_an_error(what):
    a, b = jpeg(64, 48, 6), jpeg(64, 48, 7)
    stream = {"junk": a + b"\x00\x00" + b, "truncated": a + b[:-5], "no_soi": b"\x00\x01" + a,
              "cut_in_a_segment": a + b[:40]}[what]
    with pytest.raises(ValueError):
        X.jpeg_frames(np.frombuffer(stream, np.uint8))


# ------------------------------------------------------------- the side files --

def test_ts_annotation_and_gpu_timeline(tmp_path):
    ts = tmp_path / "clip.ts"
    ts.write_text("# mono_offset 1797038837.535224\n913978.384834\n913979.018201\n\n", encoding="utf-8")
    assert X.read_ts(ts) == (1797038837.535224, [913978.384834, 913979.018201])
    bare = tmp_path / "bare.ts"
    bare.write_text("1.0\n2.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mono_offset"):
        X.read_ts(bare)                                                    # no header: the times could not be placed
    annot = tmp_path / "clip_room1.csv"
    annot.write_text("# a comment\n# another one, then a blank line as in the real files\n\nt_start,t_end,posture,motion,location,event,note\n"
                     "0.00,1.00,sitting,still,desk,,gpu_draft\n1.00,2.00,out_of_view,,out_of_view,,\n", encoding="utf-8")
    rows = X.read_annotations(annot)
    assert X.posture_at(rows, 0.5) == ("sitting", "gpu_draft")
    assert X.posture_at(rows, 1.5) == ("out_of_view", "")
    assert X.posture_at(rows, 2.0) == ("out_of_view", "unannotated")       # past the last row
    gpu = tmp_path / "clip.gpu.csv"
    gpu.write_text("frame,t,present,score,facing,posture_hz\n0,0.0,1,0.7,side-left,sitting\n5,0.167,0,0,,out_of_view\n")
    tl = X.read_gpu_timeline(gpu)
    assert tl[0]["facing"] == "side-left" and tl[5]["present"] == "0"


def test_zone_size_keeps_the_long_side_and_an_even_width():
    assert X.zone_size(520, 550, 960) == (908, 960, 960 / 550)            # the desk zone of the 1280x720 frame
    assert X.zone_size(100, 50, 960) == (960, 480, 9.6)                      # the long side is the width here
    with pytest.raises(Exception):
        X.parse_zone("1,2,3")
    with pytest.raises(Exception):
        X.parse_zone("10,0,5,20")


# ------------------------------------------------------------- the whole run --

def test_the_three_sets_and_their_manifests(tmp_path):
    clips, annot, out = tmp_path / "clips", tmp_path / "annot", tmp_path / "out"
    (clips / "room1").mkdir(parents=True)
    (clips / "room2").mkdir(parents=True)
    annot.mkdir()
    n, every = 40, 5
    room1 = b"".join(jpeg(64, 48, 100 + i) for i in range(n))              # 64x48 for the test; the real one is 1280x720
    room2 = b"".join(jpeg(64, 36, 200 + i) for i in range(n))
    (clips / "room1" / "take.mjpg").write_bytes(room1)
    (clips / "room2" / "take.mjpg").write_bytes(room2)
    stamps = "".join(f"{1000.0 + i * 0.033333:.6f}\n" for i in range(n))
    (clips / "room1" / "take.ts").write_text("# mono_offset 5.5\n" + stamps, encoding="utf-8")
    (clips / "room2" / "take.ts").write_text("# mono_offset 5.5\n" + stamps, encoding="utf-8")
    for room in ("room1", "room2"):
        (annot / f"take_{room}.csv").write_text(
            "t_start,t_end,posture,motion,location,event,note\n"
            "0.00,0.50,sitting,still,desk,,gpu_draft\n0.50,1.20,out_of_view,,out_of_view,,gpu_draft\n", encoding="utf-8")
    (clips / "room1" / "take.gpu.csv").write_text(
        "frame,t,present,score,facing,posture_hz\n" + "".join(
            f"{i},{i / 30:.3f},{1 if i < 15 else 0},0.7,{ 'back' if i < 15 else ''},sitting\n"
            for i in range(0, n, every)), encoding="utf-8")

    rc = X.main(["--clip", "take", "--clips", str(clips), "--annotations", str(annot), "--out", str(out),
                 "--zone", "8,6,40,42", "--zone-long-side", "60", "--zone-quality", "80"])
    assert rc == 0

    full = out / "room1_full"
    files = sorted(p.name for p in full.glob("*.jpg"))
    assert files == [f"f{i:05d}.jpg" for i in range(0, n, every)]            # every 5th frame, 8 of 40
    assert (full / "f00000.jpg").read_bytes() == room1[:len(jpeg(64, 48, 100))]   # the camera's own bytes
    m1 = json.loads((full / "manifest.json").read_text(encoding="utf-8"))
    assert len(m1) == 8 and [e["file"] for e in m1] == files
    assert all((e["w"], e["h"]) == (64, 48) for e in m1)
    assert [e["posture"] for e in m1] == ["sitting"] * 3 + ["out_of_view"] * 5    # frames 0-10 sit, 15-35 are out
    assert [e["facing"] for e in m1] == ["back"] * 3 + [""] * 5
    assert [e["view"] for e in m1] == ["back"] * 3 + [None] * 5
    assert [e["gpu_present"] for e in m1] == [1] * 3 + [0] * 5
    assert [e["t_s"] for e in m1] == [0.0, 0.1667, 0.3333, 0.5, 0.6667, 0.8333, 1.0, 1.1667]
    assert m1[1]["t_capture_s"] == pytest.approx(5 / 30.0, abs=1e-5)
    m2 = json.loads((out / "room2_full" / "manifest.json").read_text(encoding="utf-8"))
    assert len(m2) == 8 and all((e["w"], e["h"]) == (64, 36) and e["gpu_present"] == 0 for e in m2)

    zone = out / "room1_zone"
    mz = json.loads((zone / "manifest.json").read_text(encoding="utf-8"))
    assert [e["file"] for e in mz] == files                                   # the same frames, another picture
    assert all((e["w"], e["h"]) == (52, 60) and e["crop"] == [8, 6, 40, 42] for e in mz)
    img = cv2.imread(str(zone / "f00000.jpg"))
    assert img.shape[:2] == (60, 52)
    # the zone picture is the crop, enlarged: compare against doing it by hand
    src = cv2.imdecode(np.frombuffer(room1[:len(jpeg(64, 48, 100))], np.uint8), cv2.IMREAD_COLOR)
    by_hand = cv2.resize(src[6:42, 8:40], (52, 60), interpolation=cv2.INTER_CUBIC)
    assert np.abs(img.astype(int) - by_hand.astype(int)).mean() < 3          # the difference is the JPEG re-encode
    sets = json.loads((out / "sets.json").read_text(encoding="utf-8"))
    assert set(sets) == {"room1_full", "room2_full", "room1_zone"}
    assert sets["room1_full"]["frames"] == 8 and sets["room1_full"]["with_a_person_by_annotation"] == 3
    assert sets["room1_full"]["source"]["frames"] == n
    assert "not re-encoded" in sets["room1_full"]["made_of"] and "re-encoded" in sets["room1_zone"]["made_of"]
    assert X.main(["--clip", "take", "--clips", str(clips), "--annotations", str(annot), "--out", str(out),
                   "--no-zone", "--rooms", "room2", "--every", "15"]) == 0
    assert sorted(p.name for p in (out / "room2_full").glob("*.jpg")) == ["f00000.jpg", "f00015.jpg", "f00030.jpg"]
    assert "room1_zone" not in json.loads((out / "sets.json").read_text(encoding="utf-8"))


def test_a_timestamp_count_that_does_not_match_the_frames_is_an_error(tmp_path):
    clips, annot = tmp_path / "clips", tmp_path / "annot"
    (clips / "room1").mkdir(parents=True)
    annot.mkdir()
    (clips / "room1" / "take.mjpg").write_bytes(jpeg(64, 48, 1) + jpeg(64, 48, 2))
    (clips / "room1" / "take.ts").write_text("# mono_offset 5.5\n1.0\n", encoding="utf-8")
    (annot / "take_room1.csv").write_text("t_start,t_end,posture\n0,1,sitting\n", encoding="utf-8")
    with pytest.raises(ValueError, match="2 JPEG frames but 1 timestamps"):
        X.main(["--clip", "take", "--clips", str(clips), "--annotations", str(annot), "--out", str(tmp_path / "out"),
                "--rooms", "room1", "--no-zone"])
