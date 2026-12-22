"""Letterbox and colour conversion for the BPU models (design.md 4.4).

``to_nv12(bgr, width, height) -> (nv12, scale, pad_x, pad_y)``

- the source is scaled by one factor into a ``width x height`` canvas, centred,
  borders black;
- BGR -> NV12 with ``cv2.COLOR_BGR2YUV_I420``, the conversion the vendor
  benchmark uses (``image_utils.cpp:289`` of ``dnn_benchmark_example``), Y
  plane first, then the UV plane with U and V interleaved per 2x2 block;
- every row is padded to a multiple of 16 bytes (``STRIDE_ALIGN``); with a
  300-pixel-wide SSD input the stride becomes 304, and without that padding the
  model still runs but returns rubbish (board-notes.md 1.1).

The buffer is one block: ``height`` rows of Y, then ``height / 2`` rows of UV,
each row ``stride`` bytes.  That is exactly what ``INFER`` expects.
``scale``, ``pad_x`` and ``pad_y`` are what ``decoders.to_source`` needs to map
model-input coordinates back to the source image.  For a 960x540 source into
960x544: ``scale = 1.0``, ``pad_x = 0``, ``pad_y = 2``.

Runs on the board (Python 3.10, numpy, opencv) and on the PC.
"""

from __future__ import annotations

import cv2
import numpy as np

STRIDE_ALIGN = 16
# Border value in BGR before the conversion.  Black comes out of OpenCV's
# BGR2YUV_I420 as Y=16 / UV=128 (studio range), not Y=0.
BORDER_BGR = (0, 0, 0)


def align_stride(width: int, multiple: int = STRIDE_ALIGN) -> int:
    """Row stride for a plane ``width`` pixels wide."""
    return (width + multiple - 1) // multiple * multiple


def letterbox(src_w: int, src_h: int, dst_w: int, dst_h: int):
    """Placement of a ``src_w x src_h`` image in a ``dst_w x dst_h`` canvas.

    Returns ``(scale, new_w, new_h, pad_x, pad_y)``: the source is resized by
    ``scale`` to ``new_w x new_h`` (both even, NV12 needs that) and its top-left
    corner sits at ``(pad_x, pad_y)``.  ``scale`` is the number to divide by in
    ``decoders.to_source``.
    """
    if src_w <= 0 or src_h <= 0 or dst_w <= 0 or dst_h <= 0:
        raise ValueError(f"bad sizes: src {src_w}x{src_h}, dst {dst_w}x{dst_h}")
    scale = min(dst_w / src_w, dst_h / src_h)
    new_w = int(round(src_w * scale)) & ~1
    new_h = int(round(src_h * scale)) & ~1
    # keep the picture even-sized and inside the canvas
    new_w = min(new_w, dst_w)
    new_h = min(new_h, dst_h)
    pad_x = ((dst_w - new_w) // 2) & ~1
    pad_y = ((dst_h - new_h) // 2) & ~1
    return scale, new_w, new_h, pad_x, pad_y


def bgr_to_nv12_planes(bgr: np.ndarray, stride: int = 0) -> np.ndarray:
    """BGR image -> one NV12 block with rows padded to ``stride`` bytes."""
    height, width = bgr.shape[:2]
    if height % 2 or width % 2:
        raise ValueError(f"NV12 needs even sizes, got {width}x{height}")
    stride = stride or align_stride(width)
    i420 = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)
    nv12 = np.empty((height * 3 // 2, stride), np.uint8)
    nv12[:height, :width] = i420[:height]
    nv12[:height, width:] = nv12[:height, width - 1:width]   # extend the edge
    u = i420[height:height + height // 4].reshape(height // 2, width // 2)
    v = i420[height + height // 4:].reshape(height // 2, width // 2)
    nv12[height:, 0:width:2] = u
    nv12[height:, 1:width:2] = v
    nv12[height:, width:] = 128
    return nv12


def resize_interpolation(src_w: int, src_h: int, dst_w: int, dst_h: int) -> int:
    """cv2 interpolation for a downscale.

    INTER_AREA averages whole pixel blocks only when the factor is an integer;
    otherwise it falls on a generic path that costs 18 ms for 960x540 -> 300x168
    on the X3 (measured, 56 ms from 1080p), where INTER_LINEAR takes 3 ms.  So:
    integer factor, INTER_AREA; anything else, INTER_LINEAR (what the vendor
    benchmark uses too).
    """
    if dst_w < src_w and dst_h < src_h and src_w % dst_w == 0 and src_h % dst_h == 0:
        return cv2.INTER_AREA
    return cv2.INTER_LINEAR


def to_nv12(bgr: np.ndarray, width: int, height: int):
    """Letterbox ``bgr`` into ``width x height`` and convert it to NV12.

    Returns ``(nv12, scale, pad_x, pad_y)``, see the module docstring.
    """
    src_h, src_w = bgr.shape[:2]
    if bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError(f"expected an HxWx3 uint8 BGR image, got {bgr.shape} {bgr.dtype}")
    scale, new_w, new_h, pad_x, pad_y = letterbox(src_w, src_h, width, height)
    if all(c == 0 for c in BORDER_BGR):
        canvas = np.zeros((height, width, 3), np.uint8)
    else:
        canvas = np.empty((height, width, 3), np.uint8)
        canvas[:] = BORDER_BGR
    # NB a tuple assignment (canvas[:] = (0, 0, 0)) took 23 ms on the X3 where
    # a scalar fill takes 0.2 ms, hence the special case above.
    if (new_w, new_h) == (src_w, src_h):
        canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = bgr
    else:
        interp = resize_interpolation(src_w, src_h, new_w, new_h)
        canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = cv2.resize(bgr, (new_w, new_h), interpolation=interp)
    nv12 = bgr_to_nv12_planes(canvas)
    return nv12, scale, pad_x, pad_y


def nv12_bytes(nv12: np.ndarray) -> int:
    """Number of bytes ``INFER`` will read for this buffer."""
    return int(nv12.nbytes)
