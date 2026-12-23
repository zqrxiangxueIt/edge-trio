"""Wire protocol shared by the three devices (docs/design.md section 3).

ZMQ multipart message layouts (PUB/SUB):

    A -> B, topic "frame"   3 parts: topic, JSON header, JPEG
    B -> PC, topic "obs"    2 parts: topic, JSON (an ObsRecord)
    B -> PC, topic "thumb"  3 parts: topic, JSON header, JPEG
    B -> PC, topic "crop"   3 parts: topic, JSON header, JPEG

Control channels carry JSON requests and replies over REQ/REP: B -> A on the
Pi (5556, the previous version's ControlMessage) and PC -> B on the X3 (5558,
the *Request / *Reply classes in the last section of this file).

A -> B frame header fields
--------------------------
seq         int     monotonic frame id assigned by A
ts_capture  float   A-side capture timestamp, seconds on A's clock
mode        str     raw | event | cascade | privacy
w, h        int     source resolution in pixels. NOTE: the payload may be
                    smaller than w x h -- privacy mode sends a person-ROI
                    crop (see extra.roi for its source-pixel coords) and its
                    no-person keepalive is a 64x64 black marker frame.
jpeg_q      int     encoder quality actually used for this frame
motion      float   normalized motion score of the frame, 0..1
a_proc_ms   float   milliseconds A spent on this frame (preprocess + encode)
extra       dict    mode-specific payload, e.g. cascade: {"persons": [[x1,y1,x2,y2,conf], ...]}

Rules
-----
* Every JSON document is UTF-8, compact, and written in a fixed key order.
* B -> PC messages and PC -> B requests carry an integer version ``v`` (now 1);
  replies carry none. A decoder that meets another ``v`` raises
  UnsupportedVersion (``version`` is the number seen): the caller drops the
  message and counts it. On B's REP socket it must still answer, or the PC's
  REQ socket stalls -- decode_error_reply() gives that answer.
* Decoding a B -> PC message keeps keys it does not know in the dataclass's
  ``extra`` and writes them back unchanged (forward compatibility); anything
  json would parse but not write back (1e999, a lone surrogate, nesting past
  _MAX_DEPTH) is rejected.
  A missing key or a wrong type raises ValueError. The A -> B frame header is
  the opposite (unknown key = error, see decode_frame): it can only grow,
  never change, and A and B must be updated together.
* Every dataclass checks its values when it is constructed and again when it
  is encoded, so a malformed record fails where it is made.
* Decoders take bytes-like objects (a zmq.Frame from recv_multipart(copy=False)
  included) or str, and refuse anything over a size cap before parsing it:
  MAX_RECORD_BYTES for obs / thumb / crop headers and requests, MAX_REPLY_BYTES
  for replies (a capture reply carries a base64 JPEG). Encoders refuse the
  same, so a record is never sent only to be dropped by the other side.
* Coordinates are clipped to the image by the producer (design.md 3.2). Up to
  _XY_TOL of overshoot is float noise and is clipped silently; more is an
  error and fails the record.
* JPEG payloads (thumb, crop, capture) must be structurally complete: SOI,
  well-formed segments, a scan and an EOI after it. A truncated stream is
  rejected instead of being handed to cv2.imdecode.
* b_ms.total must cover dec + pipe + post and body; _b_ms says why body may
  sit inside pipe.
* A's ``ts_capture`` is on A's clock. B converts it to its own clock with the
  measured offset ``off_ab`` (design.md section 6) before it becomes ``t_cap``
  in an obs record; when the offset has not been measured ``t_cap`` is null.
  It is never assumed to be 0.
"""

from __future__ import annotations

import base64
import binascii
import json
import math
import numbers
import secrets
import time
from dataclasses import dataclass, field, asdict, fields
from typing import Optional, Union

TOPIC_FRAME = "frame"

VALID_MODES = ("raw", "event", "cascade", "privacy")
VALID_CMDS = ("set_mode", "set_rate_limit", "ping")


@dataclass
class FrameHeader:
    seq: int
    ts_capture: float
    mode: str
    w: int
    h: int
    jpeg_q: int = 75
    motion: float = 0.0
    a_proc_ms: float = 0.0
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mode not in VALID_MODES:
            raise ValueError(f"unknown mode {self.mode!r}, expected one of {VALID_MODES}")
        if not isinstance(self.extra, dict):
            raise ValueError(f"extra must be a dict, got {type(self.extra).__name__}")


def encode_frame(header: FrameHeader, payload: bytes = b"") -> list[bytes]:
    """Build the 3-part ZMQ message to publish on TOPIC_FRAME."""
    return [
        TOPIC_FRAME.encode("utf-8"),
        json.dumps(asdict(header), separators=(",", ":")).encode("utf-8"),
        payload,
    ]


def decode_frame(parts: list[bytes]) -> tuple[FrameHeader, bytes]:
    """Parse a received multipart message. Raises ValueError on malformed input."""
    if len(parts) != 3:
        raise ValueError(f"expected 3 parts, got {len(parts)}")
    topic, raw_header, payload = parts
    if topic.decode("utf-8", "replace") != TOPIC_FRAME:
        raise ValueError(f"unexpected topic {topic!r}")
    try:
        header = FrameHeader(**json.loads(raw_header.decode("utf-8")))
    except TypeError as e:          # unknown JSON field -> uniform ValueError
        raise ValueError(f"malformed frame header: {e}") from e
    return header, payload


# ---------------------------------------------------------------- control --
# A's control channel: a REP socket (port + 1, 5556).  B sends these requests
# (set_mode / set_rate_limit / ping), A answers with JSON
# {"t_reply", "mode", "seq", "echo", "result"} (a_edge/edge_main.py).

@dataclass
class ControlMessage:
    """B -> A command for A's REP socket (small JSON, no payload part)."""
    cmd: str                       # "set_mode" | "set_rate_limit" | "ping"
    arg: Optional[dict] = None
    ts: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        if self.arg is not None and not isinstance(self.arg, dict):
            raise ValueError(f"arg must be a dict or None, got {type(self.arg).__name__}")


def encode_control(msg: ControlMessage) -> bytes:
    return json.dumps(asdict(msg), separators=(",", ":")).encode("utf-8")


def decode_control(raw: bytes) -> ControlMessage:
    try:
        msg = ControlMessage(**json.loads(raw.decode("utf-8")))
    except TypeError as e:
        raise ValueError(f"malformed control message: {e}") from e
    if msg.cmd not in VALID_CMDS:
        raise ValueError(f"unknown cmd {msg.cmd!r}, expected one of {VALID_CMDS}")
    return msg


# ============================================================================
# B -> PC records and PC -> B control (design.md 3.2 - 3.4)
# ============================================================================

PROTOCOL_VERSION = 1
TOPIC_OBS = "obs"
TOPIC_THUMB = "thumb"
TOPIC_CROP = "crop"

ROOMS = ("room1", "room2")
# obs.producer.  "gpu_ref" is only produced offline by scripts/gen_records.py;
# set_config accepts the other three (SETTABLE_PRODUCERS).
PRODUCERS = ("bpu", "gpu", "gpu_frame", "gpu_ref")
SETTABLE_PRODUCERS = ("bpu", "gpu", "gpu_frame")
# set_a_mode forwards only these to A (design.md 3.1, 3.4)
A_MODES_ALLOWED = ("cascade", "raw")

N_KPS = 17
KPS_UNSEEN = (-1.0, -1.0, 0.0)      # how an invisible keypoint is written
B_MS_STAGES = ("dec", "pipe", "body", "post")
# Stage times are usually rounded to 0.1 ms: allow that much slack before a
# total is called too small.
_MS_TOL = 0.5
# Pixel overshoot at an image border that is float noise rather than a box
# that was never clipped (a float32 pipeline is good to ~1e-4 px at 1000).
_XY_TOL = 1e-3
# Size caps: anything larger is refused before it is parsed.  An obs with six
# persons at full float precision is 6.5 KB; a capture reply carries a
# base64 JPEG (about 300 KB for 960x540 at quality 85).
MAX_RECORD_BYTES = 64 * 1024        # obs, thumb and crop JSON
MAX_REQUEST_BYTES = 64 * 1024       # PC -> B request
MAX_REPLY_BYTES = 8 * 1024 * 1024   # B -> PC reply
# Nesting allowed in unknown keys.  json's own limit differs between Python
# versions (about 990 on 3.10, about 3000 on 3.12); one cap keeps "what decodes
# can be encoded again" true on both.
_MAX_DEPTH = 64

CTRL_CMDS = ("ping", "status", "set_config", "set_a_mode", "set_rate_limit", "capture")
UNKNOWN_CMD = "unknown cmd"

_SESSION_HEX = frozenset("0123456789abcdefABCDEF")
_MAX_SHOW = 60                      # bound on the repr of a value in an error message


class ProtocolError(ValueError):
    """A wire message that cannot be decoded (or a value that cannot be encoded).

    Everything below derives from ValueError, the exception design.md 3 asks
    for; the subclasses let a receiver tell the cases apart.
    """


class UnsupportedVersion(ProtocolError):
    """``v`` is not PROTOCOL_VERSION: drop the message and count it.

    ``version`` is the number seen."""

    def __init__(self, message: str, version: Optional[int] = None):
        super().__init__(message)
        self.version = version


class UnknownCommand(ProtocolError):
    """Control request whose ``cmd`` is not one of CTRL_CMDS: answer UNKNOWN_CMD."""


class RequestRejected(ProtocolError):
    """A well-formed request that design.md 3.4 answers with an error text it
    spells out (``error``): answer exactly that."""

    def __init__(self, error: str):
        super().__init__(error)
        self.error = error


# ------------------------------------------------------------------ JSON --

def _show(v) -> str:
    """Type and a bounded repr of a value for error messages: a huge value
    must not turn into a huge exception text."""
    return f"{type(v).__name__} {_repr_bounded(v)}"


def _repr_bounded(v) -> str:
    try:
        text = repr(v)
    except Exception:
        text = "<no repr>"
    if len(text) > _MAX_SHOW:
        text = text[:_MAX_SHOW] + "..."
    return text


def _dumps(obj, what: str, limit: int) -> bytes:
    """Compact JSON, UTF-8, keys in the order the dict was built.  ``limit`` is
    what the other side's decoder accepts: more is refused here already."""
    try:
        text = json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        raw = text.encode("utf-8")
    except (TypeError, ValueError) as e:      # unserialisable value, NaN, lone surrogate
        raise ProtocolError(f"cannot encode {what}: {e}") from e
    except RecursionError:
        raise ProtocolError(f"cannot encode {what}: nested too deeply") from None
    if len(raw) > limit:
        raise ProtocolError(f"{what} is {len(raw)} bytes, over the {limit} the other side decodes")
    return raw


def _reject_constant(name: str):
    raise ValueError(f"{name} is not valid JSON")


def _pairs_no_dup(pairs: list) -> dict:
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate key {k!r}")
        out[k] = v
    return out


def _loads(raw, limit: int) -> object:
    """Parse one JSON document: bytes-like (a zmq.Frame included) or str.

    Anything malformed raises ProtocolError: not UTF-8, bad JSON, a duplicate
    key, the NaN / Infinity literals, nesting too deep -- or more than
    ``limit`` bytes, which is refused before any parsing.
    """
    if isinstance(raw, str):
        if len(raw) > limit:
            raise ProtocolError(f"message too large: {len(raw)} characters (max {limit})")
        text = raw
    else:
        if isinstance(raw, numbers.Integral):        # bytes(5) would be five NULs
            raise ProtocolError(f"expected bytes or str, got {type(raw).__name__}")
        try:
            data = bytes(raw)
        except (TypeError, ValueError):
            raise ProtocolError(f"expected bytes or str, got {type(raw).__name__}") from None
        if len(data) > limit:
            raise ProtocolError(f"message too large: {len(data)} bytes (max {limit})")
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as e:
            raise ProtocolError(f"not UTF-8: {e}") from e
    try:
        return json.loads(text, parse_constant=_reject_constant, object_pairs_hook=_pairs_no_dup)
    except RecursionError:
        raise ProtocolError("malformed JSON: nested too deeply") from None
    except ValueError as e:           # JSONDecodeError, duplicate key, NaN / Infinity
        raise ProtocolError(f"malformed JSON: {e}") from e


def _json_safe(v, where: str) -> None:
    """Reject what json parses but cannot write back unchanged -- 1e999 (parsed
    as inf), a lone surrogate -- and nesting past _MAX_DEPTH.  Applied to
    unknown keys, so that whatever decodes can be encoded again.  Iterative on
    purpose: json itself parses deeper than a recursive walk could follow."""
    stack = [(v, 0)]
    while stack:
        x, depth = stack.pop()
        if isinstance(x, float):
            if not math.isfinite(x):
                raise ProtocolError(f"{where}: 1e999 is not a finite number")
        elif isinstance(x, str):
            try:
                x.encode("utf-8")
            except UnicodeEncodeError:
                raise ProtocolError(f"{where}: lone surrogate in a string") from None
        elif isinstance(x, dict):
            if depth >= _MAX_DEPTH:
                raise ProtocolError(f"{where}: nested too deeply (more than {_MAX_DEPTH} levels)")
            for k, y in x.items():
                if not isinstance(k, str):
                    raise ProtocolError(f"{where}: keys must be strings, got {type(k).__name__}")
                stack.append((k, depth + 1))
                stack.append((y, depth + 1))
        elif isinstance(x, list):
            if depth >= _MAX_DEPTH:
                raise ProtocolError(f"{where}: nested too deeply (more than {_MAX_DEPTH} levels)")
            stack.extend((y, depth + 1) for y in x)


def _obj(v, where: str) -> dict:
    if not isinstance(v, dict):
        raise ProtocolError(f"{where}: expected a JSON object, got {type(v).__name__}")
    return v


def _get(d, key: str):
    """A required key of a decoded object."""
    if not isinstance(d, dict):
        raise ProtocolError(f"{key}: expected a JSON object, got {type(d).__name__}")
    if key not in d:
        raise ProtocolError(f"missing key {key!r}")
    return d[key]


def _rest(d: dict, known, where: str = "unknown key") -> dict:
    """The keys a decoder does not know: kept verbatim (forward compatibility)."""
    out = {k: v for k, v in d.items() if k not in known}
    _json_safe(out, where)
    return out


def _keys(cls) -> frozenset:
    """JSON keys a dataclass owns = its field names; ``extra`` carries the rest."""
    return frozenset(f.name for f in fields(cls)) - {"extra"}


def _no_extra(d: dict, allowed, where: str) -> None:
    """Requests are strict: a key outside the contract is an error, not ignored."""
    for k in d:
        if k not in allowed:
            raise ProtocolError(f"{where}: unexpected key {_show(k)}")


def _get_v(d: dict, what: str) -> int:
    """``v`` of a decoded message.  A missing one is an error, not version 1:
    every B -> PC message and PC -> B request carries it (design.md 3)."""
    if "v" not in d:
        raise ProtocolError(f"missing key 'v' (every {what} carries it, design.md 3)")
    return _version(d["v"])


# ------------------------------------------------------------ validators --
# Every validator takes a Python-level value (JSON scalars, or numpy scalars
# and 0-d arrays when B builds a record), raises ProtocolError and returns the
# normalised value (plain int / float / bool, tuple instead of list).

def _py_scalar(v):
    """numpy scalars and 0-d arrays as Python scalars; anything else unchanged.

    numpy's numbers pass the numbers ABCs anyway; its bool does not, and plain
    scalars give honest reprs in error messages (numpy 1.26 prints
    np.bool_(True) as True).
    """
    if isinstance(v, (bool, int, float, str)) or v is None:
        return v
    kind = getattr(getattr(v, "dtype", None), "kind", None)
    if kind is not None and kind in "biuf" and getattr(v, "ndim", 0) == 0 and hasattr(v, "item"):
        return v.item()
    return v


def _num(v, where: str, lo: Optional[float] = None, hi: Optional[float] = None) -> float:
    """A finite number (a bool is not one), coerced to float."""
    v = _py_scalar(v)
    if isinstance(v, bool) or not isinstance(v, numbers.Real):
        raise ProtocolError(f"{where}: expected a number, got {_show(v)}")
    try:
        f = float(v)
    except OverflowError:
        raise ProtocolError(f"{where}: number too large") from None
    if not math.isfinite(f):                 # 1e999 parses as inf
        raise ProtocolError(f"{where}: not a finite number")
    if (lo is not None and f < lo) or (hi is not None and f > hi):
        raise ProtocolError(f"{where}: {f} is outside [{lo}, {hi}]")
    return f


def _pos(v, where: str) -> float:
    f = _num(v, where)
    if f <= 0.0:
        raise ProtocolError(f"{where}: must be > 0, got {f}")
    return f


def _int(v, where: str, lo: Optional[int] = None, hi: Optional[int] = None) -> int:
    """An integer (a bool or 3.0 is not one)."""
    v = _py_scalar(v)
    if isinstance(v, bool) or not isinstance(v, numbers.Integral):
        raise ProtocolError(f"{where}: expected an int, got {_show(v)}")
    v = int(v)
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        raise ProtocolError(f"{where}: {v} is outside [{lo}, {hi}]")
    return v


def _str(v, where: str, enum=None) -> str:
    if not isinstance(v, str):
        raise ProtocolError(f"{where}: expected a string, got {_show(v)}")
    try:
        v.encode("utf-8")                    # a lone surrogate (from a \ud800 escape) cannot be sent again
    except UnicodeEncodeError:
        raise ProtocolError(f"{where}: lone surrogate in a string") from None
    if enum is not None and v not in enum:
        raise ProtocolError(f"{where}: expected one of {enum}, got {_show(v)}")
    return v


def _bool(v, where: str) -> bool:
    v = _py_scalar(v)
    if not isinstance(v, bool):
        raise ProtocolError(f"{where}: expected true or false, got {_show(v)}")
    return v


def _version(v, where: str = "v") -> int:
    n = _int(v, where)
    if n != PROTOCOL_VERSION:
        raise UnsupportedVersion(
            f"{where}: unsupported protocol version {n} (this code speaks {PROTOCOL_VERSION})",
            version=n)
    return n


def _session(v) -> str:
    ok = isinstance(v, str) and len(v) == 8 and all(c in _SESSION_HEX for c in v)
    if not ok:
        raise ProtocolError(f"session: expected 8 hex characters, got {_show(v)}")
    return v


def _room(v) -> str:
    return _str(v, "room", ROOMS)


def _t_cap(v, room: str) -> Optional[float]:
    """Capture time on B's clock.  null means B has no off_ab, which can only
    happen for room1 (room2 is B's own camera)."""
    if v is None:
        if room == "room2":
            raise ProtocolError("t_cap: null is only allowed for room1 (no off_ab)")
        return None
    return _num(v, "t_cap")


def _clip_lo(x: float, where: str) -> float:
    """A coordinate just below 0 is float noise: clip it.  More is an error."""
    if x < 0.0:
        if x < -_XY_TOL:
            raise ProtocolError(f"{where}: {x} is outside the image (negative)")
        return 0.0
    return x


def _clip_hi(x: float, limit: float, where: str) -> float:
    """A coordinate just past ``limit`` (w or h) is float noise: clip it."""
    if x > limit:
        if x > limit + _XY_TOL:
            raise ProtocolError(f"{where}: {x} is outside the image (past {limit})")
        return float(limit)
    return x


def _box(v, where: str) -> tuple:
    """[x1, y1, x2, y2] with 0 <= x1 < x2 and 0 <= y1 < y2.  The upper bounds
    (x2 <= w, y2 <= h) need the image size: _in_image."""
    try:
        items = list(v)
    except TypeError:
        raise ProtocolError(f"{where}: expected [x1, y1, x2, y2], got {_show(v)}") from None
    if len(items) != 4:
        raise ProtocolError(f"{where}: expected 4 numbers [x1, y1, x2, y2], got {len(items)}")
    x1, y1, x2, y2 = (_num(x, f"{where}[{i}]") for i, x in enumerate(items))
    x1 = _clip_lo(x1, f"{where}[0]")
    y1 = _clip_lo(y1, f"{where}[1]")
    if not (x1 < x2 and y1 < y2):
        got = ", ".join(_show(x) for x in items)
        raise ProtocolError(f"{where}: need 0 <= x1 < x2 and 0 <= y1 < y2, got [{got}]")
    return x1, y1, x2, y2


def _kps(v, where: str) -> tuple:
    """17 [x, y, c] keypoints.  c == 0 means invisible and must be KPS_UNSEEN;
    a visible point is inside the image (x, y >= 0; the upper bounds are
    checked with the image size by _in_image)."""
    try:
        pts = list(v)
    except TypeError:
        raise ProtocolError(f"{where}: expected a list of {N_KPS} keypoints") from None
    if len(pts) != N_KPS:
        raise ProtocolError(f"{where}: expected {N_KPS} keypoints, got {len(pts)}")
    out = []
    for i, p in enumerate(pts):
        try:
            xyz = list(p)
        except TypeError:
            raise ProtocolError(f"{where}[{i}]: expected [x, y, c]") from None
        if len(xyz) != 3:
            raise ProtocolError(f"{where}[{i}]: expected [x, y, c], got {len(xyz)} numbers")
        x, y, c = (_num(t, f"{where}[{i}]") for t in xyz)
        if c < 0.0 or c > 1.0:
            raise ProtocolError(f"{where}[{i}]: confidence {c} is outside [0, 1]")
        if c == 0.0:
            if (x, y) != (-1.0, -1.0):
                raise ProtocolError(f"{where}[{i}]: an invisible keypoint (c == 0) is written {list(KPS_UNSEEN)}, got {xyz}")
        else:
            x = _clip_lo(x, f"{where}[{i}]")
            y = _clip_lo(y, f"{where}[{i}]")
        out.append((x, y, c))
    return tuple(out)


def _in_image(box: tuple, kps, w: int, h: int, where: str) -> tuple:
    """Clip float noise at the far edges (at most _XY_TOL past w or h) and
    reject a real overshoot.  Returns the (box, kps) to keep."""
    x1, y1, x2, y2 = box
    x2 = _clip_hi(x2, w, f"{where}.box")
    y2 = _clip_hi(y2, h, f"{where}.box")
    if kps:
        pts = []
        for i, (x, y, c) in enumerate(kps):
            if c > 0.0:
                x = _clip_hi(x, w, f"{where}.kps[{i}]")
                y = _clip_hi(y, h, f"{where}.kps[{i}]")
            pts.append((x, y, c))
        kps = tuple(pts)
    return (x1, y1, x2, y2), kps


def _class_name(v, where: str) -> str:
    """A canonical class name (design.md 3.2): lower-case words separated by
    single spaces, e.g. "dining table"."""
    _str(v, where)
    if not v or v != v.strip() or "_" in v or v != v.lower() or "  " in v:
        raise ProtocolError(f"{where}: {_show(v)} is not a canonical class name (lower-case, single-spaced)")
    return v


def _ms(v, where: str) -> dict:
    """stage -> milliseconds (finite, >= 0), or None for a stage that did not run."""
    if not isinstance(v, dict):
        raise ProtocolError(f"{where}: expected an object {{stage: ms}}, got {type(v).__name__}")
    out = {}
    for k, x in v.items():
        out[_str(k, f"{where}: stage name")] = None if x is None else _num(x, f"{where}.{k}", lo=0.0)
    return out


def _stages(v, where: str) -> dict:
    """A stage map with dec / pipe / body / post and total present (null when a
    stage did not run): the shape of obs.b_ms and of status.ms_p50 / ms_p95."""
    out = _ms(v, where)
    for k in B_MS_STAGES + ("total",):
        if k not in out:
            raise ProtocolError(f"{where}: missing stage {k!r} (write null when it did not run)")
    return out


def _b_ms(v, where: str = "b_ms") -> dict:
    """obs.b_ms: total is the worker thread's measured time for the frame and
    must cover dec + pipe + post, and body.

    design.md 3.2 says total is "not below the sum of the four", which takes
    the four as disjoint intervals. But it also defines pipe as the round trip
    that hands the input to bpu_server and takes the answer back, and that
    round trip contains the server's inference; b_edge's timing
    (selftest_bpu.py) reports it that way, with body = the server's own "ms".
    Read like that, body sits inside pipe and the four add up to more than
    total. Both readings are accepted here; b_ms_additive() tells the
    disjoint one apart.
    """
    out = _stages(v, where)
    total = out["total"]
    if total is None:
        raise ProtocolError(f"{where}.total: required")
    outer = sum(out[k] for k in ("dec", "pipe", "post") if out[k] is not None)
    body = out["body"] or 0.0
    if total + _MS_TOL < max(outer, body):
        raise ProtocolError(f"{where}: total {total} is below dec+pipe+post ({outer}) or body ({body})")
    return out


def b_ms_additive(ms: dict) -> bool:
    """True when the four stages are disjoint parts of total (dec + pipe +
    body + post <= total): the convention design.md 3.2 assumes, and the one
    a latency breakdown on the PC needs."""
    try:
        out = _stages(ms, "b_ms")
    except ProtocolError:
        return False
    if out["total"] is None:
        return False
    return out["total"] + _MS_TOL >= sum(out[k] or 0.0 for k in B_MS_STAGES)


def _ms_json(ms: dict) -> dict:
    """Stage maps in a fixed order: the known stages first, then any others."""
    order = B_MS_STAGES + ("total", "ssd")
    known = {k: ms[k] for k in order if k in ms}
    known.update({k: v for k, v in ms.items() if k not in order})
    return known


def _extra(v, where: str, known) -> dict:
    if not isinstance(v, dict):
        raise ProtocolError(f"{where}: extra must be a dict of unknown keys, got {type(v).__name__}")
    for k in v:
        _str(k, f"{where}: extra key")
        if k in known:
            raise ProtocolError(f"{where}: {k!r} is a known key, set it as a field")
    _json_safe(v, where)                  # must survive encode() unchanged too
    return v


def _per_room(v, where: str, check, complete: bool) -> dict:
    """{room: value}.  A patch may name a subset of the rooms (the others keep
    their value); a complete config names both.  Any other key is an error."""
    if not isinstance(v, dict):
        raise ProtocolError(f"{where}: expected an object with room1 / room2 keys")
    for room in v:
        _room(room)
    if complete and set(v) != set(ROOMS):
        raise ProtocolError(f"{where}: both rooms are required, got {_repr_bounded(sorted(v))}")
    if not complete and not v:
        raise ProtocolError(f"{where}: empty, name at least one room")
    return {room: check(v[room], f"{where}.{room}") for room in ROOMS if room in v}


def _producer(x, where: str) -> str:
    return _str(x, where, SETTABLE_PRODUCERS)


def _jpeg_problem(data: bytes) -> Optional[str]:
    """None for a structurally complete JPEG, else what is wrong with it.

    Walks the segments: SOI, well-formed segments up to the first SOS, then
    entropy-coded data (ignoring stuffed FF00 and restart markers) up to the
    next marker; the image ends at EOI (anything after it is padding).  A
    stream cut off anywhere fails, so a half-received picture is rejected
    here rather than by cv2.imdecode on the PC.
    """
    n = len(data)
    if not data.startswith(b"\xff\xd8"):
        return "no SOI marker"
    i, scanned = 2, False
    while True:
        if i >= n:
            return "truncated: no EOI"
        if data[i] != 0xFF:
            return f"expected a marker at byte {i}"
        while i < n and data[i] == 0xFF:            # fill bytes before a marker
            i += 1
        if i >= n:
            return "truncated: no EOI"
        marker = data[i]
        i += 1
        if marker == 0xD9:                          # EOI ends the image
            return None if scanned else "no scan before EOI"
        if marker in (0x00, 0x01, 0xD8) or 0xD0 <= marker <= 0xD7:
            return f"unexpected marker 0xFF{marker:02X} at byte {i - 2}"
        if i + 2 > n:
            return "truncated: no EOI"
        seg_len = int.from_bytes(data[i:i + 2], "big")
        if seg_len < 2 or i + seg_len > n:
            return f"bad segment length at byte {i}"
        i += seg_len
        if marker == 0xDA:                          # SOS: scan data up to the next marker
            scanned = True
            j = i
            while j + 1 < n:
                if data[j] == 0xFF and not (data[j + 1] == 0x00 or 0xD0 <= data[j + 1] <= 0xD7):
                    break
                j += 1
            if j + 1 >= n:
                return "truncated: no EOI after the scan"
            i = j


def _jpeg_payload(p, where: str) -> bytes:
    try:
        p = bytes(p)
    except (TypeError, ValueError):
        raise ProtocolError(f"{where}: payload must be bytes, got {type(p).__name__}") from None
    problem = _jpeg_problem(p)
    if problem:
        raise ProtocolError(f"{where}: not a complete JPEG ({problem})")
    return p


def _jpeg_b64(v, where: str) -> bytes:
    _str(v, where)
    try:
        raw = base64.b64decode(v, validate=True)
    except (binascii.Error, ValueError) as e:
        raise ProtocolError(f"{where}: not valid base64 ({e})") from None
    problem = _jpeg_problem(raw)
    if problem:
        raise ProtocolError(f"{where}: not a complete JPEG ({problem})")
    return raw


def _tuple_of(v, what: str, cls, where: str) -> tuple:
    """A list of dataclass instances of one class; a str, bytes or dict in the
    place of the list, or an item of another type, is an error."""
    if isinstance(v, (str, bytes, dict)):
        raise ProtocolError(f"{where}: expected a list of {what}")
    try:
        items = tuple(v)
    except TypeError:
        raise ProtocolError(f"{where}: expected a list of {what}") from None
    for x in items:
        if not isinstance(x, cls):
            raise ProtocolError(f"{where}: expected a list of {what}, got {type(x).__name__}")
    return items


def new_session() -> str:
    """A fresh B session id: 8 hex characters (design.md 3.2)."""
    return secrets.token_hex(4)


# -------------------------------------------------------- obs (3.2) --

@dataclass
class Person:
    """One detected person in an obs record (design.md 3.2).

    Field names are the JSON keys.  ``kps`` is None (no key on the wire) when
    the producer gives boxes only (producer gpu / gpu_frame); when present it
    is exactly N_KPS [x, y, c] points.  ``extra`` holds unknown keys.
    """
    id: int
    box: tuple
    score: float
    kps: Optional[tuple] = None
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.id = _int(self.id, "persons[].id", lo=1)
        self.box = _box(self.box, "persons[].box")
        self.score = _num(self.score, "persons[].score", 0.0, 1.0)
        if self.kps is not None:
            self.kps = _kps(self.kps, "persons[].kps")
        self.extra = _extra(self.extra, "persons[]", _keys(Person))

    @classmethod
    def from_json(cls, d) -> Person:
        return cls(id=_get(d, "id"), box=_get(d, "box"), score=_get(d, "score"),
                   kps=d.get("kps"), extra=_rest(d, _keys(cls), "persons[]"))

    def to_json(self) -> dict:
        self.__post_init__()
        d = {"id": self.id, "box": list(self.box), "score": self.score}
        if self.kps is not None:
            d["kps"] = [list(p) for p in self.kps]
        d.update(self.extra)
        return d


@dataclass
class DetObject:
    """One detected object in an obs record (the ``Object`` of design.md 3.6).

    ``cls`` is a canonical class name (common/classes.py); boxes and scores
    follow the same rules as Person.
    """
    cls: str
    box: tuple
    score: float
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.cls = _class_name(self.cls, "objects[].cls")
        self.box = _box(self.box, "objects[].box")
        self.score = _num(self.score, "objects[].score", 0.0, 1.0)
        self.extra = _extra(self.extra, "objects[]", _keys(DetObject))

    @classmethod
    def from_json(cls, d) -> DetObject:
        return cls(cls=_get(d, "cls"), box=_get(d, "box"), score=_get(d, "score"),
                   extra=_rest(d, _keys(cls), "objects[]"))

    def to_json(self) -> dict:
        self.__post_init__()
        d = {"cls": self.cls, "box": list(self.box), "score": self.score}
        d.update(self.extra)
        return d


@dataclass
class ObsRecord:
    """A perception record B -> PC (design.md 3.2).  Build it with keywords.

    Field names are the JSON keys, in wire order except that the optional
    ones come last.  Rules checked here and again by encode_obs:

    * ``persons`` is a tuple of Person; ids are unique; boxes and visible
      keypoints lie inside the ``w`` x ``h`` image (up to _XY_TOL past an
      edge is clipped).  An empty tuple is an explicit "looked at the frame,
      saw nobody".
    * ``objects`` None -> the key is omitted (SSD did not run on this frame);
      an empty tuple -> it ran and found nothing.
    * room1: ``a_seq`` / ``a_mode`` / ``a_gate`` describe A's frame (null when
      unknown; ``a_gate`` is null in ``raw`` mode).  room2: all three null
      and ``t_cap`` is a number.
    * ``producer`` gpu_ref is for offline reference records only.
    * ``extra`` holds keys this version does not know; they are sent again.
    """
    session: str
    room: str
    seq: int
    t_proc: float
    w: int
    h: int
    producer: str
    b_ms: dict
    persons: tuple
    a_seq: Optional[int] = None
    t_cap: Optional[float] = None
    a_mode: Optional[str] = None
    a_gate: Optional[bool] = None
    objects: Optional[tuple] = None
    v: int = PROTOCOL_VERSION
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.v = _version(self.v)
        self.session = _session(self.session)
        self.room = _room(self.room)
        self.seq = _int(self.seq, "seq", lo=0)
        self.w = _int(self.w, "w", lo=1)
        self.h = _int(self.h, "h", lo=1)
        self.producer = _str(self.producer, "producer", PRODUCERS)
        self.t_proc = _num(self.t_proc, "t_proc")
        self.t_cap = _t_cap(self.t_cap, self.room)
        if self.room == "room2":
            if self.a_seq is not None or self.a_mode is not None or self.a_gate is not None:
                raise ProtocolError("a_seq, a_mode and a_gate must be null for room2")
        else:
            if self.a_seq is not None:
                self.a_seq = _int(self.a_seq, "a_seq", lo=0)
            if self.a_mode is not None:
                self.a_mode = _str(self.a_mode, "a_mode", VALID_MODES)
            if self.a_gate is not None:
                self.a_gate = _bool(self.a_gate, "a_gate")
            if self.a_mode == "raw" and self.a_gate is not None:
                raise ProtocolError('a_gate must be null when a_mode is "raw" (raw mode has no gate)')
        self.b_ms = _b_ms(self.b_ms)
        self.persons = _tuple_of(self.persons, "Person", Person, "persons")
        seen = set()
        for p in self.persons:
            p.__post_init__()
            if p.id in seen:
                raise ProtocolError(f"persons: id {p.id} appears twice in one record")
            seen.add(p.id)
            p.box, p.kps = _in_image(p.box, p.kps, self.w, self.h, f"persons[id={p.id}]")
        if self.objects is not None:
            self.objects = _tuple_of(self.objects, "DetObject", DetObject, "objects")
            for o in self.objects:
                o.__post_init__()
                o.box, _ = _in_image(o.box, None, self.w, self.h, "objects[]")
        self.extra = _extra(self.extra, "obs", _keys(ObsRecord))

    @classmethod
    def from_json(cls, d) -> ObsRecord:
        d = _obj(d, "obs")
        persons = _get(d, "persons")
        objs = d.get("objects")
        if not isinstance(persons, list):
            raise ProtocolError(f"persons: expected an array, got {type(persons).__name__}")
        if objs is not None and not isinstance(objs, list):
            raise ProtocolError(f"objects: expected an array or no key, got {type(objs).__name__}")
        return cls(
            v=_get_v(d, "obs record"), session=_get(d, "session"), room=_get(d, "room"),
            seq=_get(d, "seq"), a_seq=_get(d, "a_seq"), t_cap=_get(d, "t_cap"), t_proc=_get(d, "t_proc"),
            w=_get(d, "w"), h=_get(d, "h"), producer=_get(d, "producer"),
            a_mode=_get(d, "a_mode"), a_gate=_get(d, "a_gate"), b_ms=_get(d, "b_ms"),
            persons=tuple(Person.from_json(p) for p in persons),
            objects=None if objs is None else tuple(DetObject.from_json(o) for o in objs),
            extra=_rest(d, _keys(cls), "obs"),
        )

    def to_json(self) -> dict:
        self.__post_init__()
        d = {"v": self.v, "session": self.session, "room": self.room, "seq": self.seq,
             "a_seq": self.a_seq, "t_cap": self.t_cap, "t_proc": self.t_proc,
             "w": self.w, "h": self.h, "producer": self.producer,
             "a_mode": self.a_mode, "a_gate": self.a_gate, "b_ms": _ms_json(self.b_ms),
             "persons": [p.to_json() for p in self.persons]}
        if self.objects is not None:
            d["objects"] = [o.to_json() for o in self.objects]
        d.update(self.extra)
        return d


def encode_obs(rec: ObsRecord) -> bytes:
    """The compact JSON of one record: part 1 of [TOPIC_OBS, json]."""
    if not isinstance(rec, ObsRecord):
        raise ProtocolError(f"encode_obs: expected an ObsRecord, got {type(rec).__name__}")
    return _dumps(rec.to_json(), "obs", MAX_RECORD_BYTES)


def decode_obs(raw) -> ObsRecord:
    """Parse the JSON part of an obs message.  Raises ValueError on any
    malformed input (ProtocolError; UnsupportedVersion for another ``v``)."""
    return ObsRecord.from_json(_obj(_loads(raw, MAX_RECORD_BYTES), "obs"))


def encode_obs_message(rec: ObsRecord) -> list[bytes]:
    """[TOPIC_OBS, json]: the whole message for send_multipart."""
    return [TOPIC_OBS.encode("utf-8"), encode_obs(rec)]


def decode_obs_message(parts) -> ObsRecord:
    """Parse a whole obs message [TOPIC_OBS, json]: two parts, that topic."""
    try:
        if isinstance(parts, (str, bytes, bytearray, memoryview)):
            raise TypeError
        topic_bytes, raw = parts
        got = bytes(topic_bytes)
    except (TypeError, ValueError):
        raise ProtocolError(f"{TOPIC_OBS}: expected 2 parts [topic, json]") from None
    if got != TOPIC_OBS.encode("utf-8"):
        raise ProtocolError(f"expected topic {TOPIC_OBS!r}, got {_show(topic_bytes)}")
    return decode_obs(raw)


# ------------------------------------------- thumb and crop (3.3) --

def _parts(parts, topic: str) -> tuple:
    """Split a 3-part [topic, JSON, JPEG] message: returns (JSON object, JPEG)."""
    try:
        if isinstance(parts, (str, bytes, bytearray, memoryview)):
            raise TypeError
        topic_bytes, raw, payload = parts
        got = bytes(topic_bytes)
    except (TypeError, ValueError):
        raise ProtocolError(f"{topic}: expected 3 parts [topic, json, jpeg]") from None
    if got != topic.encode("utf-8"):
        raise ProtocolError(f"expected topic {topic!r}, got {_show(topic_bytes)}")
    return _obj(_loads(raw, MAX_RECORD_BYTES), topic), _jpeg_payload(payload, f"{topic} payload")


@dataclass
class ThumbHeader:
    """Header of a thumb message: {v, session, room, seq, t_cap, w, h}.

    ``w`` and ``h`` are the thumbnail's own size (design.md 3.3).
    """
    session: str
    room: str
    seq: int
    t_cap: Optional[float]
    w: int
    h: int
    v: int = PROTOCOL_VERSION
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.v = _version(self.v)
        self.session = _session(self.session)
        self.room = _room(self.room)
        self.seq = _int(self.seq, "seq", lo=0)
        self.t_cap = _t_cap(self.t_cap, self.room)
        self.w = _int(self.w, "w", lo=1)
        self.h = _int(self.h, "h", lo=1)
        self.extra = _extra(self.extra, "thumb", _keys(ThumbHeader))

    @classmethod
    def from_json(cls, d) -> ThumbHeader:
        return cls(session=_get(d, "session"), room=_get(d, "room"), seq=_get(d, "seq"),
                   t_cap=_get(d, "t_cap"), w=_get(d, "w"), h=_get(d, "h"),
                   v=_get_v(d, "thumb"), extra=_rest(d, _keys(cls), "thumb"))

    def to_json(self) -> dict:
        self.__post_init__()
        d = {"v": self.v, "session": self.session, "room": self.room, "seq": self.seq,
             "t_cap": self.t_cap, "w": self.w, "h": self.h}
        d.update(self.extra)
        return d


@dataclass
class CropHeader:
    """Header of a crop message (design.md 3.3).

    ``crop`` is the rectangle this JPEG covers in obs coordinates (the upper
    bounds cannot be checked here: the header does not carry the obs size).
    ``id`` is None for a whole-frame crop (gpu_frame route).  ``w`` and ``h``
    are the JPEG's own size, both even.
    """
    session: str
    room: str
    seq: int
    t_cap: Optional[float]
    id: Optional[int]
    crop: tuple
    w: int
    h: int
    jpeg_q: int
    v: int = PROTOCOL_VERSION
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.v = _version(self.v)
        self.session = _session(self.session)
        self.room = _room(self.room)
        self.seq = _int(self.seq, "seq", lo=0)
        self.t_cap = _t_cap(self.t_cap, self.room)
        if self.id is not None:
            self.id = _int(self.id, "id", lo=1)
        self.crop = _box(self.crop, "crop")
        self.w = _int(self.w, "w", lo=2)
        self.h = _int(self.h, "h", lo=2)
        if self.w % 2 or self.h % 2:
            raise ProtocolError(f"crop image size must be even, got {self.w}x{self.h}")
        self.jpeg_q = _int(self.jpeg_q, "jpeg_q", lo=1, hi=100)
        self.extra = _extra(self.extra, "crop", _keys(CropHeader))

    @classmethod
    def from_json(cls, d) -> CropHeader:
        return cls(session=_get(d, "session"), room=_get(d, "room"), seq=_get(d, "seq"),
                   t_cap=_get(d, "t_cap"), id=_get(d, "id"), crop=_get(d, "crop"),
                   w=_get(d, "w"), h=_get(d, "h"), jpeg_q=_get(d, "jpeg_q"),
                   v=_get_v(d, "crop"), extra=_rest(d, _keys(cls), "crop"))

    def to_json(self) -> dict:
        self.__post_init__()
        d = {"v": self.v, "session": self.session, "room": self.room, "seq": self.seq,
             "t_cap": self.t_cap, "id": self.id, "crop": list(self.crop),
             "w": self.w, "h": self.h, "jpeg_q": self.jpeg_q}
        d.update(self.extra)
        return d


def encode_thumb(thumb: ThumbHeader, jpeg: bytes) -> list[bytes]:
    """[TOPIC_THUMB, json, jpeg]."""
    return [TOPIC_THUMB.encode("utf-8"),
            _dumps(_header(thumb, ThumbHeader, "thumb"), "thumb", MAX_RECORD_BYTES),
            _jpeg_payload(jpeg, "thumb payload")]


def decode_thumb(parts) -> tuple:
    """Parse [TOPIC_THUMB, json, jpeg] -> (ThumbHeader, jpeg)."""
    d, jpeg = _parts(parts, TOPIC_THUMB)
    return ThumbHeader.from_json(d), jpeg


def encode_crop(crop: CropHeader, jpeg: bytes) -> list[bytes]:
    """[TOPIC_CROP, json, jpeg]; sent before the obs of the same (room, seq)."""
    return [TOPIC_CROP.encode("utf-8"),
            _dumps(_header(crop, CropHeader, "crop"), "crop", MAX_RECORD_BYTES),
            _jpeg_payload(jpeg, "crop payload")]


def decode_crop(parts) -> tuple:
    """Parse [TOPIC_CROP, json, jpeg] -> (CropHeader, jpeg)."""
    d, jpeg = _parts(parts, TOPIC_CROP)
    return CropHeader.from_json(d), jpeg


def _header(obj, cls, what: str) -> dict:
    if not isinstance(obj, cls):
        raise ProtocolError(f"encode_{what}: expected {cls.__name__}, got {type(obj).__name__}")
    return obj.to_json()


# ------------------------------------------------------- config (3.4) --

@dataclass
class ConfigPatch:
    """The argument of set_config: only the keys to change, the rest stay.

    ``producer`` and ``target_fps`` may name a subset of the rooms (design.md
    shows both).  An all-None patch is ``{}``: a no-op.
    """
    producer: Optional[dict] = None
    objects: Optional[bool] = None
    objects_every_s: Optional[float] = None
    thumbs: Optional[bool] = None
    thumb_fps: Optional[float] = None
    thumb_w: Optional[int] = None
    max_persons: Optional[int] = None
    target_fps: Optional[dict] = None
    gpu_frame_fps: Optional[float] = None
    frame_long_side: Optional[int] = None
    crop_long_side: Optional[int] = None
    crop_pad_frac: Optional[float] = None
    kps_conf_min: Optional[float] = None

    def __post_init__(self) -> None:
        _check_config_values(self, complete=False)

    @classmethod
    def from_json(cls, d) -> ConfigPatch:
        d = _obj(d, "set_config.arg")
        _no_extra(d, _keys(cls), "set_config.arg")
        return cls(**d)

    def to_json(self) -> dict:
        self.__post_init__()
        return _config_json(self)


KPS_CONF_MIN_DEFAULT = 0.40   # B's kps_conf_min (design.md 3.2, 3.4).  Chosen by the posture agreement between
                              # BPU and GPU keypoints on the desk_walk still sets, not by the pass rate of
                              # 关键点对 GPU (design.md 4.7, 2026-12-23; the numbers of 0.25 and 0.40 side by
                              # side are there).  The old rule rewards the lowest threshold: that gate counts
                              # an invisible point as a miss, so lowering the threshold can only raise it.


@dataclass
class BConfig:
    """B's complete runtime config: the set_config reply and status.config.
    ``BConfig()`` is the default column of the table in design.md 3.4.
    """
    producer: dict = field(default_factory=lambda: {"room1": "bpu", "room2": "bpu"})
    objects: bool = True
    objects_every_s: float = 1.0
    thumbs: bool = False
    thumb_fps: float = 1.0
    thumb_w: int = 320
    max_persons: int = 6
    target_fps: dict = field(default_factory=lambda: {"room1": 15.0, "room2": 15.0})
    gpu_frame_fps: float = 5.0
    frame_long_side: int = 640
    crop_long_side: int = 320
    crop_pad_frac: float = 0.25
    kps_conf_min: float = KPS_CONF_MIN_DEFAULT
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        _check_config_values(self, complete=True)
        self.extra = _extra(self.extra, "config", _keys(BConfig))

    @classmethod
    def from_json(cls, d) -> BConfig:
        d = _obj(d, "config")
        return cls(**{k: _get(d, k) for k in _keys(cls)}, extra=_rest(d, _keys(cls), "config"))

    def to_json(self) -> dict:
        self.__post_init__()
        return _config_json(self)


def default_config() -> BConfig:
    """A fresh BConfig with the defaults of design.md 3.4 (a new object every
    time: BConfig is mutable, so do not share one instance)."""
    return BConfig()


def _check_config_values(cfg, complete: bool) -> None:
    """Shared by ConfigPatch (every key optional) and BConfig (every key set)."""
    if complete:
        missing = sorted(f.name for f in fields(cfg) if f.name != "extra" and getattr(cfg, f.name) is None)
        if missing:
            raise ProtocolError(f"config: a complete config has every key, missing {missing}")
    if cfg.producer is not None:
        cfg.producer = _per_room(cfg.producer, "config.producer", _producer, complete)
    if cfg.target_fps is not None:
        cfg.target_fps = _per_room(cfg.target_fps, "config.target_fps", _pos, complete)
    for name in ("objects", "thumbs"):
        if getattr(cfg, name) is not None:
            setattr(cfg, name, _bool(getattr(cfg, name), f"config.{name}"))
    for name in ("objects_every_s", "thumb_fps", "gpu_frame_fps"):
        if getattr(cfg, name) is not None:
            setattr(cfg, name, _pos(getattr(cfg, name), f"config.{name}"))
    for name in ("thumb_w", "max_persons", "frame_long_side", "crop_long_side"):
        if getattr(cfg, name) is not None:
            setattr(cfg, name, _int(getattr(cfg, name), f"config.{name}", lo=1))
    if cfg.crop_pad_frac is not None:
        cfg.crop_pad_frac = _num(cfg.crop_pad_frac, "config.crop_pad_frac", lo=0.0)
    if cfg.kps_conf_min is not None:
        cfg.kps_conf_min = _num(cfg.kps_conf_min, "config.kps_conf_min", 0.0, 1.0)


def _config_json(cfg) -> dict:
    """Keys in the order of the table in design.md 3.4; None keys are left out
    (a patch), ``extra`` keys go last."""
    d = {}
    for f in fields(cfg):
        value = getattr(cfg, f.name)
        if f.name != "extra" and value is not None:
            d[f.name] = value
    d.update(getattr(cfg, "extra", {}))       # only BConfig keeps unknown keys
    return d


# ------------------------------------------------- requests, PC -> B --

@dataclass
class PingRequest:
    """{"cmd":"ping","v":1,"t0":<PC clock>} -> PongReply.  NTP-style offset."""
    t0: float

    def __post_init__(self) -> None:
        self.t0 = _num(self.t0, "t0")


@dataclass
class StatusRequest:
    """{"cmd":"status","v":1} -> StatusReply."""


@dataclass
class SetConfigRequest:
    """{"cmd":"set_config","v":1,"arg":{...}} -> ConfigReply (the whole config)."""
    config: ConfigPatch

    def __post_init__(self) -> None:
        if not isinstance(self.config, ConfigPatch):
            raise ProtocolError("set_config: arg must be a ConfigPatch")
        self.config.__post_init__()


@dataclass
class SetAModeRequest:
    """{"cmd":"set_a_mode","v":1,"arg":{"mode":...}}, forwarded to A.

    A mode outside A_MODES_ALLOWED can be built and encoded here (so that the
    rejection can be exercised), but decode_ctrl_request refuses it with
    RequestRejected("mode not allowed: <mode>"), the reply design.md 3.4
    specifies.
    """
    mode: str

    def __post_init__(self) -> None:
        self.mode = _str(self.mode, "set_a_mode.arg.mode")


@dataclass
class SetRateLimitRequest:
    """{"cmd":"set_rate_limit","v":1,"arg":{"kb_per_s":...}}, forwarded to A
    as ``kbps`` unchanged (KB/s, 1024 bytes; 0 = unlimited)."""
    kb_per_s: float

    def __post_init__(self) -> None:
        self.kb_per_s = _num(self.kb_per_s, "set_rate_limit.arg.kb_per_s", lo=0.0)


@dataclass
class CaptureRequest:
    """{"cmd":"capture","v":1,"arg":{"room":...}} -> CaptureReply."""
    room: str

    def __post_init__(self) -> None:
        self.room = _room(self.room)


CtrlRequest = Union[PingRequest, StatusRequest, SetConfigRequest, SetAModeRequest,
                    SetRateLimitRequest, CaptureRequest]

_REQUEST_KEYS = {
    "ping": frozenset(("cmd", "v", "t0")),
    "status": frozenset(("cmd", "v")),
    "set_config": frozenset(("cmd", "v", "arg")),
    "set_a_mode": frozenset(("cmd", "v", "arg")),
    "set_rate_limit": frozenset(("cmd", "v", "arg")),
    "capture": frozenset(("cmd", "v", "arg")),
}


def encode_ctrl_request(req) -> bytes:
    """Compact JSON of a request; ``v`` is always written (design.md 3)."""
    if isinstance(req, PingRequest):
        cmd, body = "ping", {"t0": _num(req.t0, "t0")}
    elif isinstance(req, StatusRequest):
        cmd, body = "status", {}
    elif isinstance(req, SetConfigRequest):
        cmd, body = "set_config", {"arg": req.config.to_json()}
    elif isinstance(req, SetAModeRequest):
        cmd, body = "set_a_mode", {"arg": {"mode": _str(req.mode, "set_a_mode.arg.mode")}}
    elif isinstance(req, SetRateLimitRequest):
        cmd, body = "set_rate_limit", {"arg": {"kb_per_s": _num(req.kb_per_s, "set_rate_limit.arg.kb_per_s", lo=0.0)}}
    elif isinstance(req, CaptureRequest):
        cmd, body = "capture", {"arg": {"room": _room(req.room)}}
    else:
        raise ProtocolError(f"encode_ctrl_request: not a control request ({type(req).__name__})")
    return _dumps({"cmd": cmd, "v": PROTOCOL_VERSION, **body}, f"{cmd} request", MAX_REQUEST_BYTES)


def _arg(d: dict, cmd: str, keys) -> dict:
    """The ``arg`` object of a request: required, an object, with exactly ``keys``."""
    arg = _obj(_get(d, "arg"), f"{cmd}.arg")
    _no_extra(arg, keys, f"{cmd}.arg")
    return arg


def decode_ctrl_request(raw) -> CtrlRequest:
    """Parse a PC -> B request.

    Raises UnsupportedVersion (drop and count; ``v`` is checked first, a
    message of an unknown version cannot be read at all), UnknownCommand
    (answer UNKNOWN_CMD), RequestRejected (answer its ``error`` text) or
    ProtocolError for anything else that is not exactly one of the six
    requests in design.md 3.4.  Whatever it is, B's REP socket has to answer:
    decode_error_reply() turns the exception into that answer.
    """
    d = _obj(_loads(raw, MAX_REQUEST_BYTES), "control request")
    _get_v(d, "PC -> B request")
    cmd = _get(d, "cmd")
    if not isinstance(cmd, str) or cmd not in CTRL_CMDS:      # anything else gets "unknown cmd"
        raise UnknownCommand(f"{UNKNOWN_CMD}: {_show(cmd)}")
    _no_extra(d, _REQUEST_KEYS[cmd], cmd)
    if cmd == "ping":
        return PingRequest(t0=_get(d, "t0"))
    if cmd == "status":
        return StatusRequest()
    if cmd == "set_config":
        return SetConfigRequest(config=ConfigPatch.from_json(_get(d, "arg")))
    if cmd == "set_a_mode":
        arg = _arg(d, cmd, frozenset(("mode",)))
        mode = _str(_get(arg, "mode"), "set_a_mode.arg.mode")
        if mode not in A_MODES_ALLOWED:
            raise RequestRejected(f"mode not allowed: {mode}")
        return SetAModeRequest(mode=mode)
    if cmd == "set_rate_limit":
        arg = _arg(d, cmd, frozenset(("kb_per_s",)))
        return SetRateLimitRequest(kb_per_s=_get(arg, "kb_per_s"))
    arg = _arg(d, cmd, frozenset(("room",)))
    return CaptureRequest(room=_get(arg, "room"))


# --------------------------------------------------- replies, B -> PC --
# Replies carry no ``v``.  They do not name their command either, so
# decode_ctrl_reply takes the ``cmd`` the request had.

@dataclass
class ErrorReply:
    """{"ok":false,"error":"..."} -- any command may be answered with this."""
    error: str
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.error = _nonempty(self.error, "error")
        self.extra = _extra(self.extra, "error reply", frozenset(("ok", "error")))

    @classmethod
    def from_json(cls, d) -> ErrorReply:
        return cls(error=_get(d, "error"), extra=_rest(d, frozenset(("ok", "error")), "error reply"))

    def to_json(self) -> dict:
        self.__post_init__()
        return {"ok": False, "error": self.error, **self.extra}


def error_reply(message: str) -> ErrorReply:
    return ErrorReply(error=message)


def unknown_cmd_reply() -> ErrorReply:
    """The answer to a request whose ``cmd`` is not one of CTRL_CMDS."""
    return ErrorReply(error=UNKNOWN_CMD)


def unsupported_version_reply(version=None) -> ErrorReply:
    """The answer to a request with another ``v``: it is dropped and counted,
    and this keeps the PC's REQ socket from waiting forever.  design.md 3
    says "drop and count" but not what to answer; this text is the
    implementation's choice."""
    return ErrorReply(error=f"unsupported v: {version}")


def decode_error_reply(exc: ValueError) -> ErrorReply:
    """The reply B must send after decode_ctrl_request raised: a REP socket
    answers every request or the REQ on the other end stalls.

    UnknownCommand -> "unknown cmd"; RequestRejected -> the text design.md
    3.4 spells out; UnsupportedVersion -> "unsupported v: N"; any other
    ProtocolError -> "bad request: <reason>".
    """
    if not isinstance(exc, ValueError):
        raise TypeError(f"decode_error_reply: expected the ValueError decode_ctrl_request raised, "
                        f"got {type(exc).__name__}")
    if isinstance(exc, RequestRejected):
        return error_reply(exc.error)
    if isinstance(exc, UnknownCommand):
        return unknown_cmd_reply()
    if isinstance(exc, UnsupportedVersion):
        return unsupported_version_reply(exc.version)
    return error_reply(f"bad request: {exc}")


@dataclass
class PongReply:
    """{"ok":true,"t_reply":<B clock>} -- the answer to ping."""
    t_reply: float
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.t_reply = _num(self.t_reply, "t_reply")
        self.extra = _extra(self.extra, "ping reply", frozenset(("ok", "t_reply")))

    @classmethod
    def from_json(cls, d) -> PongReply:
        return cls(t_reply=_get(d, "t_reply"), extra=_rest(d, frozenset(("ok", "t_reply")), "ping reply"))

    def to_json(self) -> dict:
        self.__post_init__()
        return {"ok": True, "t_reply": self.t_reply, **self.extra}


@dataclass
class ModeReply:
    """{"ok":true,"result":...,"mode":...} -- set_a_mode succeeded; ``result``
    is A's own result string, ``mode`` the mode A reports."""
    result: str
    mode: str
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        _nonempty(self.result, "result")
        self.mode = _str(self.mode, "mode", VALID_MODES)
        self.extra = _extra(self.extra, "set_a_mode reply", frozenset(("ok", "result", "mode")))

    @classmethod
    def from_json(cls, d) -> ModeReply:
        return cls(result=_get(d, "result"), mode=_get(d, "mode"),
                   extra=_rest(d, frozenset(("ok", "result", "mode")), "set_a_mode reply"))

    def to_json(self) -> dict:
        self.__post_init__()
        return {"ok": True, "result": self.result, "mode": self.mode, **self.extra}


@dataclass
class RateLimitReply:
    """{"ok":true,"result":...} -- set_rate_limit succeeded.

    design.md 3.4 does not give the success reply of set_rate_limit; this is
    the set_a_mode shape without ``mode`` (``result`` is A's own string).
    """
    result: str
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        _nonempty(self.result, "result")
        self.extra = _extra(self.extra, "set_rate_limit reply", frozenset(("ok", "result")))

    @classmethod
    def from_json(cls, d) -> RateLimitReply:
        return cls(result=_get(d, "result"),
                   extra=_rest(d, frozenset(("ok", "result")), "set_rate_limit reply"))

    def to_json(self) -> dict:
        self.__post_init__()
        return {"ok": True, "result": self.result, **self.extra}


def _nonempty(v, where: str) -> str:
    _str(v, where)
    if not v:
        raise ProtocolError(f"{where}: must not be empty")
    return v


@dataclass
class ConfigReply:
    """{"ok":true,"config":{...}} -- the whole config after a set_config."""
    config: BConfig
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.config, BConfig):
            raise ProtocolError("config: expected a BConfig")
        self.config.__post_init__()
        self.extra = _extra(self.extra, "set_config reply", frozenset(("ok", "config")))

    @classmethod
    def from_json(cls, d) -> ConfigReply:
        return cls(config=BConfig.from_json(_get(d, "config")),
                   extra=_rest(d, frozenset(("ok", "config")), "set_config reply"))

    def to_json(self) -> dict:
        self.__post_init__()
        return {"ok": True, "config": self.config.to_json(), **self.extra}


@dataclass
class CaptureReply:
    """{"ok":true,"room","w","h","t_cap","jpeg_b64"} -- the answer to capture:
    the room's latest decoded frame as JPEG in ``jpeg_b64`` (``jpeg`` gives
    the bytes)."""
    room: str
    w: int
    h: int
    t_cap: Optional[float]
    jpeg_b64: str
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.room = _room(self.room)
        self.w = _int(self.w, "w", lo=1)
        self.h = _int(self.h, "h", lo=1)
        self.t_cap = None if self.t_cap is None else _num(self.t_cap, "t_cap")
        _jpeg_b64(self.jpeg_b64, "jpeg_b64")
        self.extra = _extra(self.extra, "capture reply", _CAPTURE_KEYS)

    @classmethod
    def from_json(cls, d) -> CaptureReply:
        return cls(room=_get(d, "room"), w=_get(d, "w"), h=_get(d, "h"), t_cap=_get(d, "t_cap"),
                   jpeg_b64=_get(d, "jpeg_b64"), extra=_rest(d, _CAPTURE_KEYS, "capture reply"))

    def to_json(self) -> dict:
        self.__post_init__()
        return {"ok": True, "room": self.room, "w": self.w, "h": self.h,
                "t_cap": self.t_cap, "jpeg_b64": self.jpeg_b64, **self.extra}

    @property
    def jpeg(self) -> bytes:
        return base64.b64decode(self.jpeg_b64)


_CAPTURE_KEYS = frozenset(("ok",)) | _keys(CaptureReply)


@dataclass
class RoomStatus:
    """status.rooms.<room> (design.md 3.4).  ``room`` is the key it sits under.
    ``a_last_frame_age_s`` exists for room1 only (null: A never sent a frame).
    ``ms_p50`` / ``ms_p95`` have the stages of obs.b_ms (dec, pipe, body, post,
    total), each null when there is nothing to take a percentile of.

    Since 2026-12-23 (design.md 3.4): ``dropped`` is every frame that was
    overwritten in the slot or lost while the BPU was down; ``dropped_due`` is
    the part of it that the throttle would have let through -- the frames a
    worker that kept up would have processed, so the overload signal.
    ``frames`` and ``frames_with_person`` are the frames the worker processed in
    the window and how many of them showed a person (records are not a fair
    sample: an empty record goes out at most ``empty_fps`` times a second).
    The three are null when the bridge that answered does not send them."""
    room: str
    producer: str
    fps: float
    dropped: int
    seq: int
    rx_kb_per_s: float
    ms_p50: dict
    ms_p95: dict
    a_last_frame_age_s: Optional[float] = None
    extra: dict = field(default_factory=dict)
    dropped_due: Optional[int] = None
    frames: Optional[int] = None
    frames_with_person: Optional[int] = None

    def __post_init__(self) -> None:
        self.room = _room(self.room)
        self.producer = _str(self.producer, "rooms.producer", SETTABLE_PRODUCERS)
        self.fps = _num(self.fps, "rooms.fps", lo=0.0)
        self.dropped = _int(self.dropped, "rooms.dropped", lo=0)
        for name in ("dropped_due", "frames", "frames_with_person"):
            if getattr(self, name) is not None:
                setattr(self, name, _int(getattr(self, name), f"rooms.{name}", lo=0))
        if self.dropped_due is not None and self.dropped_due > self.dropped:
            raise ProtocolError("rooms.dropped_due: more due frames lost than frames dropped")
        if self.frames is not None and self.frames_with_person is not None and self.frames_with_person > self.frames:
            raise ProtocolError("rooms.frames_with_person: more frames with a person than frames processed")
        self.seq = _int(self.seq, "rooms.seq", lo=0)
        self.rx_kb_per_s = _num(self.rx_kb_per_s, "rooms.rx_kb_per_s", lo=0.0)
        self.ms_p50 = _stages(self.ms_p50, "rooms.ms_p50")
        self.ms_p95 = _stages(self.ms_p95, "rooms.ms_p95")
        if self.room != "room1" and self.a_last_frame_age_s is not None:
            raise ProtocolError("rooms.a_last_frame_age_s only exists for room1")
        if self.a_last_frame_age_s is not None:
            self.a_last_frame_age_s = _num(self.a_last_frame_age_s, "rooms.a_last_frame_age_s", lo=0.0)
        self.extra = _extra(self.extra, f"rooms.{self.room}", _keys(RoomStatus))

    @classmethod
    def from_json(cls, room: str, d) -> RoomStatus:
        d = _obj(d, f"rooms.{room}")
        if room == "room1":
            age = _get(d, "a_last_frame_age_s")          # present: a number or null
        else:
            if "a_last_frame_age_s" in d:
                raise ProtocolError(f"rooms.{room}: a_last_frame_age_s only exists for room1")
            age = None
        return cls(room=room, producer=_get(d, "producer"), fps=_get(d, "fps"),
                   dropped=_get(d, "dropped"), seq=_get(d, "seq"), rx_kb_per_s=_get(d, "rx_kb_per_s"),
                   ms_p50=_get(d, "ms_p50"), ms_p95=_get(d, "ms_p95"),
                   a_last_frame_age_s=age,
                   dropped_due=d.get("dropped_due"), frames=d.get("frames"),      # absent on an older bridge
                   frames_with_person=d.get("frames_with_person"), extra=_rest(d, _keys(cls), f"rooms.{room}"))

    def to_json(self) -> dict:
        self.__post_init__()
        d = {"producer": self.producer, "fps": self.fps, "dropped": self.dropped,
             "seq": self.seq, "rx_kb_per_s": self.rx_kb_per_s}
        # the fields of 2026-12-23 are left out when a bridge did not send them: a decoded
        # reply then encodes to what it was
        for name in ("dropped_due", "frames", "frames_with_person"):
            if getattr(self, name) is not None:
                d[name] = getattr(self, name)
        if self.room == "room1":
            d["a_last_frame_age_s"] = self.a_last_frame_age_s
        d["ms_p50"] = _ms_json(self.ms_p50)
        d["ms_p95"] = _ms_json(self.ms_p95)
        d.update(self.extra)
        return d


@dataclass
class BpuStatus:
    """status.bpu: ``core_ratio`` is [core 0, core 1] (0..1, null when the
    sysfs file cannot be read), ``restarts`` counts bpu_server restarts."""
    core_ratio: tuple
    restarts: int
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        try:
            ratio = list(self.core_ratio)
        except TypeError:
            raise ProtocolError("bpu.core_ratio: expected [core 0, core 1]") from None
        if len(ratio) != 2:
            raise ProtocolError(f"bpu.core_ratio: expected 2 cores, got {len(ratio)}")
        self.core_ratio = tuple(None if x is None else _num(x, f"bpu.core_ratio[{i}]", 0.0, 1.0)
                                for i, x in enumerate(ratio))
        self.restarts = _int(self.restarts, "bpu.restarts", lo=0)
        self.extra = _extra(self.extra, "bpu", _keys(BpuStatus))

    @classmethod
    def from_json(cls, d) -> BpuStatus:
        return cls(core_ratio=_get(d, "core_ratio"), restarts=_get(d, "restarts"),
                   extra=_rest(d, _keys(cls), "bpu"))

    def to_json(self) -> dict:
        self.__post_init__()
        return {"core_ratio": list(self.core_ratio), "restarts": self.restarts, **self.extra}


def _check_rooms(rooms) -> dict:
    """status.rooms: an object with exactly room1 and room2 (design.md 3.4;
    B runs one worker thread per room, so both always have a status)."""
    rooms = _obj(rooms, "rooms")
    for room in rooms:
        _room(room)
    if set(rooms) != set(ROOMS):
        raise ProtocolError(f"rooms: both rooms are required, got {_repr_bounded(sorted(rooms))}")
    return rooms


@dataclass
class BStatus:
    """The fields of a status reply besides ``ok`` (design.md 3.4)."""
    running: bool
    session: str
    uptime_s: float
    rooms: dict
    cpu_pct: float
    bpu: BpuStatus
    a_mode: Optional[str]
    a_reachable: bool
    off_ab: Optional[float]
    off_ab_age_s: Optional[float]
    config: BConfig
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.running = _bool(self.running, "running")
        self.session = _session(self.session)
        self.uptime_s = _num(self.uptime_s, "uptime_s", lo=0.0)
        rooms = _check_rooms(self.rooms)
        self.rooms = {room: self._room_status(room, rooms[room]) for room in ROOMS}
        self.cpu_pct = _num(self.cpu_pct, "cpu_pct", 0.0, 100.0)
        if not isinstance(self.bpu, BpuStatus):
            raise ProtocolError("bpu: expected a BpuStatus")
        self.bpu.__post_init__()
        if self.a_mode is not None:
            self.a_mode = _str(self.a_mode, "a_mode", VALID_MODES)
        self.a_reachable = _bool(self.a_reachable, "a_reachable")
        if self.off_ab is not None:
            self.off_ab = _num(self.off_ab, "off_ab")
        if self.off_ab_age_s is not None:
            self.off_ab_age_s = _num(self.off_ab_age_s, "off_ab_age_s", lo=0.0)
        if (self.off_ab is None) != (self.off_ab_age_s is None):
            raise ProtocolError("off_ab and off_ab_age_s are measured together: both or neither are null")
        if not isinstance(self.config, BConfig):
            raise ProtocolError("config: expected a BConfig")
        self.config.__post_init__()
        self.extra = _extra(self.extra, "status", _keys(BStatus))

    @staticmethod
    def _room_status(room: str, d) -> RoomStatus:
        if not isinstance(d, RoomStatus):
            raise ProtocolError(f"rooms.{room}: expected a RoomStatus")
        if d.room != room:
            raise ProtocolError(f"rooms.{room}: holds the status of {d.room!r}")
        d.__post_init__()
        return d

    @classmethod
    def from_json(cls, d) -> BStatus:
        d = _obj(d, "status")
        rooms = _check_rooms(_get(d, "rooms"))
        return cls(running=_get(d, "running"), session=_get(d, "session"), uptime_s=_get(d, "uptime_s"),
                   rooms={room: RoomStatus.from_json(room, rooms[room]) for room in ROOMS},
                   cpu_pct=_get(d, "cpu_pct"), bpu=BpuStatus.from_json(_get(d, "bpu")),
                   a_mode=_get(d, "a_mode"), a_reachable=_get(d, "a_reachable"),
                   off_ab=_get(d, "off_ab"), off_ab_age_s=_get(d, "off_ab_age_s"),
                   config=BConfig.from_json(_get(d, "config")), extra=_rest(d, _keys(cls), "status"))

    def to_json(self) -> dict:
        self.__post_init__()
        d = {"running": self.running, "session": self.session, "uptime_s": self.uptime_s,
             "rooms": {room: self.rooms[room].to_json() for room in ROOMS},
             "cpu_pct": self.cpu_pct, "bpu": self.bpu.to_json(), "a_mode": self.a_mode,
             "a_reachable": self.a_reachable, "off_ab": self.off_ab,
             "off_ab_age_s": self.off_ab_age_s, "config": self.config.to_json()}
        d.update(self.extra)
        return d


_STATUS_KEYS = frozenset(("ok",)) | _keys(BStatus)


@dataclass
class StatusReply:
    """{"ok":true, <BStatus fields>} -- the answer to status."""
    status: BStatus
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.status, BStatus):
            raise ProtocolError("status: expected a BStatus")
        self.status.__post_init__()
        self.extra = _extra(self.extra, "status reply", _STATUS_KEYS)

    @classmethod
    def from_json(cls, d) -> StatusReply:
        d = _obj(d, "status reply")
        return cls(status=BStatus.from_json(_rest(d, frozenset(("ok",)), "status")),
                   extra=_rest(d, _STATUS_KEYS, "status reply"))

    def to_json(self) -> dict:
        self.__post_init__()
        return {"ok": True, **self.status.to_json(), **self.extra}


CtrlReply = Union[ErrorReply, PongReply, StatusReply, ConfigReply, ModeReply,
                  RateLimitReply, CaptureReply]


def encode_ctrl_reply(reply) -> bytes:
    """Compact JSON of a reply (no ``v``)."""
    if not isinstance(reply, (ErrorReply, PongReply, StatusReply, ConfigReply, ModeReply,
                              RateLimitReply, CaptureReply)):
        raise ProtocolError(f"encode_ctrl_reply: not a control reply ({type(reply).__name__})")
    return _dumps(reply.to_json(), "control reply", MAX_REPLY_BYTES)


def decode_ctrl_reply(raw, cmd: str) -> CtrlReply:
    """Parse B's answer to the request ``cmd`` (replies do not carry it).
    Raises ProtocolError when the reply does not match the command."""
    if cmd not in CTRL_CMDS:
        raise ProtocolError(f"decode_ctrl_reply: unknown cmd {cmd!r}")
    d = _obj(_loads(raw, MAX_REPLY_BYTES), f"{cmd} reply")
    if not _bool(_get(d, "ok"), "ok"):
        return ErrorReply.from_json(d)
    if cmd == "ping":
        return PongReply.from_json(d)
    if cmd == "status":
        return StatusReply.from_json(d)
    if cmd == "set_config":
        return ConfigReply.from_json(d)
    if cmd == "set_a_mode":
        return ModeReply.from_json(d)
    if cmd == "set_rate_limit":
        return RateLimitReply.from_json(d)
    return CaptureReply.from_json(d)
