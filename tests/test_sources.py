"""a_edge/sources.py without a camera: CameraSource negotiates MJPG, never asks
for a single V4L2 buffer (that halves the frame rate, measured on both boards),
warns when the driver gives something else, and retries a failing read.
VideoFileSource paces a file by its metadata, by --fps or by a clip's capture
timestamps (OpenCV reports 25 fps for a raw .mjpg the camera wrote at 30)."""

import tempfile
import time
from collections import Counter
from pathlib import Path

import cv2
import pytest

from a_edge import edge_main, sources


class FakeCap:
    """cv2.VideoCapture stand-in driven by a class-level script."""
    script = {}

    def __init__(self, index=0):
        self.props = {}
        self.opens = 1
        self.reads = 0
        self.ok_reads = 0
        self.released = 0

    def isOpened(self):
        return FakeCap.script.get("open", True)

    def open(self, index):
        self.opens += 1

    def set(self, prop, value):
        self.props[prop] = value
        return True

    def get(self, prop):
        got = FakeCap.script.get("got", {})
        return got.get(prop, {cv2.CAP_PROP_FRAME_WIDTH: 1280.0, cv2.CAP_PROP_FRAME_HEIGHT: 720.0,
                              cv2.CAP_PROP_FPS: 30.0}.get(prop, 0.0))

    def read(self):
        self.reads += 1
        if self.reads <= FakeCap.script.get("fail_for", 0):
            return False, None
        if self.ok_reads >= FakeCap.script.get("frames", 10 ** 9):
            return False, None
        self.ok_reads += 1
        return True, "frame"

    def release(self):
        self.released += 1


@pytest.fixture()
def fake_camera(monkeypatch):
    FakeCap.script = {}
    monkeypatch.setattr(sources.cv2, "VideoCapture", FakeCap)
    return FakeCap


def test_camera_source_sets_mjpg_and_no_single_buffer(fake_camera):
    src = sources.CameraSource(0, 1280, 720, 30)
    props = src.cap.props
    assert props[cv2.CAP_PROP_FOURCC] == cv2.VideoWriter_fourcc(*"MJPG")
    assert (props[cv2.CAP_PROP_FRAME_WIDTH], props[cv2.CAP_PROP_FRAME_HEIGHT], props[cv2.CAP_PROP_FPS]) == (1280, 720, 30)
    assert cv2.CAP_PROP_BUFFERSIZE not in props      # 1 halves the frame rate (Pi: 15 instead of 30 fps, measured)
    assert src.fps == 30


def test_camera_source_warns_when_the_driver_negotiated_something_else(fake_camera, capsys):
    fourcc = cv2.VideoWriter_fourcc(*"YUYV")
    FakeCap.script["got"] = {cv2.CAP_PROP_FRAME_WIDTH: 640.0, cv2.CAP_PROP_FRAME_HEIGHT: 480.0,
                             cv2.CAP_PROP_FOURCC: float(fourcc)}
    sources.CameraSource(0, 1280, 720, 30)
    out = capsys.readouterr().out
    assert "negotiated 640x480 YUYV, requested 1280x720 MJPG" in out


def test_camera_source_retries_a_failed_read_and_reopens(fake_camera):
    FakeCap.script["fail_for"] = 12
    src = sources.CameraSource(0)
    frame, t = src.read()
    assert frame == "frame" and t <= time.time() and src.cap.reads == 13
    assert src.cap.opens == 2                              # half the budget gone: a fresh handle


def test_camera_source_gives_up_after_20_failures(fake_camera):
    FakeCap.script["fail_for"] = 99
    src = sources.CameraSource(0)
    assert src.read() is None
    assert src.cap.reads == 20


# ---------------------------------------------------------- the file source --

class FakeClock:
    """time for VideoFileSource: monotonic(), time() and sleep() on one virtual clock."""

    def __init__(self):
        self.now = 1000.0

    def monotonic(self):
        return self.now

    def time(self):
        return 5000.0 + self.now

    def sleep(self, s):
        assert s > 0
        self.now += s


@pytest.fixture()
def file_source(monkeypatch):
    FakeCap.script = {}
    monkeypatch.setattr(sources.cv2, "VideoCapture", FakeCap)
    clock = FakeClock()
    monkeypatch.setattr(sources, "time", clock)
    return clock


def hand_out_times(src, n, clock, advance_before=None):
    """The virtual times, relative to the first read, at which the next ``n`` frames go
    out; ``advance_before`` (a function of the frame index) may stall the reader
    before a frame.  Every stamp is the clock's time at the hand-out unless the
    source plans its stamps (then ``stamped_times`` says what they are)."""
    out, t0 = [], clock.now
    for i in range(n):
        if advance_before is not None:
            clock.now += advance_before(i)
        item = src.read()
        assert item is not None and item[0] == "frame"
        if src.planned_capture(src._n - 1) is None:
            assert item[1] == clock.time()                     # stamped with the hand-out
        else:
            assert item[1] <= clock.time() + 1e-9              # planned: never after the hand-out
        out.append(round(clock.now - t0, 6))
    return out


def stamped_times(src, n, clock, advance_before=None):
    """``t_capture`` of the next ``n`` frames relative to the clock at the first read."""
    out, t0 = [], clock.now
    for i in range(n):
        if advance_before is not None:
            clock.now += advance_before(i)
        _frame, t = src.read()
        out.append(round(t - clock.time() + clock.now - t0, 9))
    return out


def test_a_file_is_replayed_at_its_metadata_rate_or_at_the_given_fps(file_source):
    FakeCap.script["got"] = {cv2.CAP_PROP_FPS: 25.0}                     # what OpenCV makes of a raw .mjpg
    src = sources.VideoFileSource("clip.mjpg")
    assert src.fps == 25.0 and src.metadata_fps == 25.0 and src.stamps is None
    assert hand_out_times(src, 4, file_source) == [0.0, 0.04, 0.08, 0.12]  # 25 fps: a 30 fps clip runs 1.2x long
    over = sources.VideoFileSource("clip.mjpg", fps=30)                  # --fps: the clip's real rate
    assert over.fps == 30.0 and over.metadata_fps == 25.0
    assert hand_out_times(over, 4, file_source) == [0.0, round(1 / 30, 6), round(2 / 30, 6), 0.1]


def test_capture_timestamps_set_the_pace_frame_by_frame(file_source):
    """A clip's .ts: the 32 / 32 / 36 ms beat of the camera is replayed as it was
    recorded, not smoothed into a fixed rate."""
    stamps = [913978.384834, 913978.416834, 913978.448834, 913978.484834, 913978.516834]
    src = sources.VideoFileSource("clip.mjpg", stamps=stamps)
    assert hand_out_times(src, 5, file_source) == [0.0, 0.032, 0.064, 0.1, 0.132]
    assert src.due_in(5) == pytest.approx(0.132 + 0.032)                # past the last stamp: its step goes on
    assert hand_out_times(src, 1, file_source) == [0.032]               # 0.164 s after frame 0: one more step
    assert sources.VideoFileSource("clip.mjpg", stamps=stamps).due_in(3) == pytest.approx(0.1)
    assert sources.VideoFileSource("clip.mjpg").due_in(3) is None       # a fixed rate has no per-frame schedule


FIXTURE_TS = Path(__file__).resolve().parent / "fixtures" / "desk_walk_capture.ts"


def test_a_replay_is_stamped_with_each_frame_s_planned_time(file_source):
    """Since 2026-12-23 (design.md 7, docs/benchmarks.md): a replay paced by a .ts
    stamps frame n with the planned time ``t0_wall + (stamps[n] - stamps[0])`` -- the
    camera's capture beat, without the replay's own lateness.  The fixture is the
    .ts of desk_walk: 9000 kernel timestamps in the 32 / 32 / 36 ms beat (a 144 ms
    step where the recorder lost a frame, the first one here)."""
    stamps = sources.read_capture_stamps(FIXTURE_TS)
    assert len(stamps) == 9000 and stamps[-1] - stamps[0] == pytest.approx(300.051, abs=0.001)
    assert Counter(round((b - a) * 1000) for a, b in zip(stamps, stamps[1:])) == {32: 6009, 36: 2989, 144: 1}
    src = sources.VideoFileSource("clip.mjpg", stamps=stamps)
    assert src.planned_ts and src.planned_capture(0) is None           # frame 0 is not out yet: no plan
    rel = [round(s - stamps[0], 6) for s in stamps[:6]]
    assert rel == [0.0, 0.144035, 0.180011, 0.212025, 0.244041, 0.280016]
    assert hand_out_times(src, 6, file_source) == rel                  # paced as recorded
    assert src.planned_capture(5) == pytest.approx(5000.0 + file_source.now)   # the last one handed out: now
    got = stamped_times(sources.VideoFileSource("clip.mjpg", stamps=stamps), 6, file_source)
    assert got == pytest.approx(rel)                                    # and stamped as planned


def test_a_late_frame_keeps_its_planned_stamp_until_the_replay_re_anchors(file_source):
    """The stamp is the plan, not the hand-out.  A stall of 40 ms before frame 2
    (due at 64 ms, so it goes out 8 ms late; less than a frame period past due,
    so no re-anchor): frame 2 is stamped 64 ms and handed out at 72 ms, frame 3
    is on time again.  A stall of a second re-anchors the replay (it jumps to
    "now"), the plan moves with it, and the stamp is the hand-out again."""
    stamps = [0.0, 0.032, 0.064, 0.1, 0.133, 0.165, 0.2]
    stall = lambda i: 0.040 if i == 2 else 0.0                           # noqa: E731
    assert hand_out_times(sources.VideoFileSource("clip.mjpg", stamps=stamps), 4, file_source, stall) \
        == [0.0, 0.032, 0.072, 0.1]
    assert stamped_times(sources.VideoFileSource("clip.mjpg", stamps=stamps), 4, file_source, stall) \
        == pytest.approx([0.0, 0.032, 0.064, 0.1])
    long = lambda i: 1.0 if i == 2 else 0.0                              # noqa: E731
    times = hand_out_times(sources.VideoFileSource("clip.mjpg", stamps=stamps), 6, file_source, long)
    assert times == [0.0, 0.032, 1.032, 1.068, 1.101, 1.133]
    assert stamped_times(sources.VideoFileSource("clip.mjpg", stamps=stamps), 6, file_source, long) \
        == pytest.approx(times)                                         # after the re-anchor the stamps are the hand-outs


def test_the_hand_out_stamp_is_still_available(file_source):
    """``planned_ts=False`` (``a_edge.edge_main --handout-ts``): what every replay
    did until 2026-12-23 -- the stamp is the moment the frame is handed out, its
    lateness included.  A fixed-rate replay has no plan either way."""
    stamps = [0.0, 0.032, 0.064, 0.1]
    stall = lambda i: 0.040 if i == 2 else 0.0                           # noqa: E731
    src = sources.VideoFileSource("clip.mjpg", stamps=stamps, planned_ts=False)
    assert not src.planned_ts and src.planned_capture(0) is None
    times = hand_out_times(src, 4, file_source, stall)
    assert times == [0.0, 0.032, 0.072, 0.1]
    assert stamped_times(sources.VideoFileSource("clip.mjpg", stamps=stamps, planned_ts=False), 4, file_source, stall) \
        == pytest.approx(times)                                         # stamped when it went out: the late one late
    fixed = sources.VideoFileSource("clip.mjpg", fps=25.0)
    assert fixed.planned_ts and fixed.planned_capture(0) is None
    assert hand_out_times(fixed, 3, file_source) == [0.0, 0.04, 0.08]


def test_a_stall_reanchors_instead_of_bursting_through_the_backlog(file_source):
    stamps = [0.0, 0.032, 0.064, 0.1, 0.133, 0.165]
    src = sources.VideoFileSource("clip.mjpg", stamps=stamps)
    times = hand_out_times(src, 6, file_source, advance_before=lambda i: 1.0 if i == 2 else 0.0)
    assert times == [0.0, 0.032, 1.032, 1.068, 1.101, 1.133]            # frame 2 at once, the rest keep their steps
    src = sources.VideoFileSource("clip.mjpg", fps=25.0)
    times = hand_out_times(src, 4, file_source, advance_before=lambda i: 1.0 if i == 2 else 0.0)
    assert times == [0.0, 0.04, 1.04, 1.08]


def test_the_file_source_edge_cases(file_source):
    src = sources.VideoFileSource("clip.mjpg", realtime=False, fps=30)
    assert hand_out_times(src, 3, file_source) == [0.0, 0.0, 0.0]        # as fast as it parses
    with pytest.raises(ValueError, match="at least two"):
        sources.VideoFileSource("clip.mjpg", stamps=[1.0])
    with pytest.raises(ValueError, match="increase"):
        sources.VideoFileSource("clip.mjpg", stamps=[1.0, 1.0, 1.1])
    FakeCap.script["frames"] = 2
    src = sources.VideoFileSource("clip.mjpg", stamps=[0.0, 0.03, 0.06, 0.09])
    assert hand_out_times(src, 2, file_source) == [0.0, 0.03] and src.read() is None
    FakeCap.script["open"] = False
    with pytest.raises(FileNotFoundError):
        sources.VideoFileSource("missing.mjpg")


def test_read_capture_stamps():
    with tempfile.TemporaryDirectory() as d:
        ts = Path(d) / "clip.ts"
        ts.write_text("# mono_offset 1797038837.535224\n913978.384834\n913978.528869\n\n913978.564845\n")
        assert sources.read_capture_stamps(ts) == [913978.384834, 913978.528869, 913978.564845]
        (Path(d) / "one.ts").write_text("# mono_offset 1.0\n5.0\n")
        with pytest.raises(ValueError, match="1 capture timestamps"):
            sources.read_capture_stamps(Path(d) / "one.ts")


def test_edge_main_picks_the_ts_and_the_fps(monkeypatch, capsys):
    with tempfile.TemporaryDirectory() as d:
        video = Path(d) / "desk_walk.mjpg"
        video.write_bytes(b"")
        (Path(d) / "desk_walk.ts").write_text("# mono_offset 1.0\n0.0\n0.032\n0.064\n")
        made = {}

        class Recorder:                                                       # stands in for VideoFileSource
            def __init__(self, path, realtime=True, fps=None, stamps=None, planned_ts=True):
                made.update(path=str(path), realtime=realtime, fps=fps, stamps=stamps, planned_ts=planned_ts)
                self.stamps, self.fps, self.metadata_fps = stamps, fps or 25.0, 25.0
                self.planned_ts = planned_ts

        monkeypatch.setattr(edge_main, "VideoFileSource", Recorder)
        base = ["--source", "file", "--video", str(video), "--mode", "raw"]
        edge_main.build_source(edge_main.parse_args(base))                  # auto: the .ts next to the video
        assert made == {"path": str(video), "realtime": True, "fps": None, "stamps": [0.0, 0.032, 0.064],
                        "planned_ts": True}                                 # stamped with the planned time (default)
        out = capsys.readouterr().out
        assert "paced by the capture timestamps" in out and "stamped with its planned time" in out
        edge_main.build_source(edge_main.parse_args(base + ["--handout-ts"]))
        assert made["stamps"] == [0.0, 0.032, 0.064] and made["planned_ts"] is False
        assert "stamped with the time it is handed out (--handout-ts)" in capsys.readouterr().out
        edge_main.build_source(edge_main.parse_args(base + ["--fps", "30", "--no-ts"]))
        assert made["stamps"] is None and made["fps"] == 30.0
        assert "paced at 30 fps (--fps); the metadata says 25 fps" in capsys.readouterr().out
        edge_main.build_source(edge_main.parse_args(base + ["--no-ts"]))
        assert made["stamps"] is None and made["fps"] is None
        assert "paced at 25 fps (the file's metadata)" in capsys.readouterr().out
        other = Path(d) / "other.ts"
        other.write_text("# mono_offset 1.0\n0.0\n0.05\n")
        edge_main.build_source(edge_main.parse_args(base + ["--ts", str(other)]))
        assert made["stamps"] == [0.0, 0.05]
        with pytest.raises(FileNotFoundError, match="--ts"):
            edge_main.build_source(edge_main.parse_args(base + ["--ts", str(Path(d) / "nope.ts")]))
        (Path(d) / "take.mjpg").write_bytes(b"")
        (Path(d) / "take.mjpg.ts").write_text("# mono_offset 1.0\n0.0\n0.05\n")   # the recorder's own name
        take = edge_main.ts_path_for(edge_main.parse_args(["--video", str(Path(d) / "take.mjpg")]))
        assert take.name == "take.mjpg.ts"
        assert edge_main.ts_path_for(edge_main.parse_args(["--video", str(Path(d) / "none.mjpg")])) is None
        assert edge_main.ts_path_for(edge_main.parse_args(["--source", "camera"])) is None   # a camera has no .ts
        monkeypatch.setattr(edge_main, "CameraSource",
                            lambda index, w, h, fps: made.update(camera_fps=fps) or "camera")
        edge_main.build_source(edge_main.parse_args(["--source", "camera"]))
        assert made["camera_fps"] == 30                                       # the camera's default, unchanged
        edge_main.build_source(edge_main.parse_args(["--source", "camera", "--fps", "24"]))
        assert made["camera_fps"] == 24
