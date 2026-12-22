"""a_edge/sources.py without a camera: CameraSource negotiates MJPG, never asks
for a single V4L2 buffer (that halves the frame rate, measured on both boards),
warns when the driver gives something else, and retries a failing read."""

import time

import cv2
import pytest

from a_edge import sources


class FakeCap:
    """cv2.VideoCapture stand-in driven by a class-level script."""
    script = {}

    def __init__(self, index=0):
        self.props = {}
        self.opens = 1
        self.reads = 0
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
