import base64
import copy
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import zmq

from common.protocol import (ControlMessage, FrameHeader, decode_control,
                             decode_frame, encode_control, encode_frame)
from common import protocol as P


def test_frame_roundtrip():
    h = FrameHeader(seq=7, ts_capture=123.456, mode="event", w=1280, h=720,
                    jpeg_q=62, motion=0.31, a_proc_ms=9.5,
                    extra={"persons": [[10, 20, 300, 400, 0.9]]})
    parts = encode_frame(h, b"\xff\xd8fakejpg")
    assert parts[0] == b"frame"
    h2, payload = decode_frame(parts)
    assert h2.seq == 7 and h2.mode == "event" and h2.w == 1280
    assert h2.extra["persons"][0][4] == pytest.approx(0.9)
    assert payload == b"\xff\xd8fakejpg"


def test_invalid_mode_rejected():
    with pytest.raises(ValueError):
        FrameHeader(seq=1, ts_capture=0.0, mode="turbo", w=1, h=1)


def test_decode_bad_part_count():
    with pytest.raises(ValueError):
        decode_frame([b"frame", b"{}"])


def test_control_roundtrip():
    raw = encode_control(ControlMessage(cmd="set_mode", arg={"mode": "cascade"}))
    msg = decode_control(raw)
    assert msg.cmd == "set_mode" and msg.arg["mode"] == "cascade"


def test_extra_null_rejected():
    # "extra": null must not decode into extra=None (would blow up far away)
    raw = (b'{"seq":1,"ts_capture":0.0,"mode":"raw","w":1,"h":1,"extra":null}')
    parts = [b"frame", raw, b""]
    with pytest.raises(ValueError):
        decode_frame(parts)


def test_unknown_control_cmd_rejected():
    with pytest.raises(ValueError):
        decode_control(b'{"cmd":"reboot","arg":null,"ts":0.0}')


def test_frame_envelope_is_the_previous_version_and_unchanged():
    """design.md 3 / 3.6: the A -> B header stays as it was (unknown key = error,
    so it can only grow), and the old PUB/SUB "ctl" topic is gone."""
    raw = json.dumps({"seq": 1, "ts_capture": 0.0, "mode": "raw", "w": 1, "h": 1, "foo": 1}).encode()
    with pytest.raises(ValueError):
        decode_frame([b"frame", raw, b""])
    assert FrameHeader(1, 0.0, "event", 1, 1).mode == "event"          # all four modes still decode
    assert not hasattr(P, "TOPIC_CONTROL")
    assert (P.TOPIC_FRAME, P.TOPIC_OBS, P.TOPIC_THUMB, P.TOPIC_CROP) == ("frame", "obs", "thumb", "crop")
    assert "never\n  compared against B's clock" not in P.__doc__      # contradicts section 6


# ---------------------------------------------------------------- obs (3.2)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
OBS_GOLDEN = (FIXTURES / "obs_golden.json").read_bytes().rstrip(b"\r\n")
DELETE = object()
# design.md 3.3, the crop of the person in the obs example
CROP_EXAMPLE = ('{"v":1,"session":"9f2c1a7e","room":"room1","seq":1234,"t_cap":1797864003.4912,'
                '"id":3,"crop":[50.6,0.0,470.1,540.0],"w":248,"h":320,"jpeg_q":80}')
CTRL_CMDS = ["ping", "status", "set_config", "set_a_mode", "set_rate_limit", "capture"]


def make_jpeg(w=16, h=9, quality=85, noise=False):
    """A real JPEG from OpenCV: the payload checks walk the segment structure."""
    if noise:
        img = np.random.default_rng(0).integers(0, 256, (h, w, 3), dtype=np.uint8)
    else:
        img = np.zeros((h, w, 3), np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return buf.tobytes()


JPEG = make_jpeg()
NOISY_JPEG = make_jpeg(64, 36, noise=True)          # entropy-coded data with stuffed FF00


def obs_json(**over):
    """The golden obs sample as a dict; keyword overrides replace keys, DELETE drops one."""
    d = json.loads(OBS_GOLDEN)
    for k, v in over.items():
        if v is DELETE:
            del d[k]
        else:
            d[k] = v
    return d


def decode_json(d):
    return P.decode_obs(json.dumps(d, separators=(",", ":")))


def person_json(**over):
    d = obs_json()["persons"][0]
    d.update(over)
    return d


def without(d, key):
    return {k: v for k, v in d.items() if k != key}


def record_like(good, **changes):
    """A copy of a decoded record with some fields replaced."""
    return P.ObsRecord(**{k: v for k, v in vars(good).items() if k not in changes}, **changes)


def raised(fn, *args, **kwargs):
    """The ValueError fn(*args) raises."""
    with pytest.raises(ValueError) as e:
        fn(*args, **kwargs)
    return e.value


def test_obs_golden_sample_bytes_and_fields():
    rec = P.decode_obs(OBS_GOLDEN)
    assert P.encode_obs(rec) == OBS_GOLDEN                    # byte for byte
    assert P.decode_obs(P.encode_obs(rec)) == rec
    # the values of the example in design.md 3.2, field by field
    assert (rec.v, rec.session, rec.room, rec.seq, rec.a_seq) == (1, "9f2c1a7e", "room1", 1234, 1180)
    assert rec.t_cap == 1797864003.4912 and rec.t_proc == 1797864003.5312
    assert (rec.w, rec.h, rec.producer, rec.a_mode, rec.a_gate) == (960, 540, "bpu", "cascade", True)
    assert rec.b_ms == {"dec": 9.0, "pipe": 2.1, "body": 21.4, "post": 1.2, "total": 35.0}
    person, = rec.persons
    assert (person.id, person.box, person.score) == (3, (120.5, 80.0, 400.2, 520.7), 0.97)
    assert len(person.kps) == 17 and person.kps[0] == (260.3, 108.5, 0.91)
    assert person.kps[16] == (298.6, 515.0, 0.73) and person.extra == {}
    obj, = rec.objects
    assert (obj.cls, obj.box, obj.score) == ("chair", (0.0, 300.0, 220.0, 540.0), 0.81)
    assert rec.extra == {}


def test_obs_size_under_2kb_per_person():
    """The budget is per person (a record with one person stays under 2 KB),
    rounded or not.  Encoding does not round: a float32-expanded person is
    about 1.3 KB and the six of max_persons about 6.5 KB, under MAX_RECORD_BYTES."""
    one = P.decode_obs(OBS_GOLDEN)
    assert len(OBS_GOLDEN) == 713 and len(OBS_GOLDEN) <= 2048
    full = copy.deepcopy(one)                                    # every number at full float64 precision
    person = full.persons[0]
    person.box = (100.123456789012345, 151.11111111111111, 202.22222222222223, 253.33333333333333)
    person.kps = tuple((300.1234567890123 + i, 400.98765432109876 + i, 0.12345678901234567)
                       for i in range(17))
    assert len(P.encode_obs(full)) <= 2048
    f32 = copy.deepcopy(one)                                     # what a float32 pipeline hands over
    person = f32.persons[0]
    person.box = tuple(float(np.float32(v)) for v in person.box)
    person.kps = tuple(tuple(float(np.float32(t)) for t in kp) for kp in person.kps)
    raw = P.encode_obs(f32)
    assert len(raw) <= 2048 and len(raw) > len(OBS_GOLDEN)
    assert P.decode_obs(raw) == f32                               # written exactly, read back identical
    six = record_like(one, persons=tuple(P.Person(i + 1, person.box, 0.97, person.kps) for i in range(6)))
    n_six = len(P.encode_obs(six))
    assert n_six <= 6 * 2048 and n_six < P.MAX_RECORD_BYTES


def test_obs_wire_format_compact_fixed_order():
    rec = P.decode_obs(OBS_GOLDEN)
    raw = P.encode_obs(rec)
    assert raw.startswith(b'{"v":1,"session":"9f2c1a7e","room":"room1","seq":1234,"a_seq":1180,'
                          b'"t_cap":1797864003.4912,"t_proc":1797864003.5312,"w":960,"h":540,'
                          b'"producer":"bpu","a_mode":"cascade","a_gate":true,"b_ms":'
                          b'{"dec":9.0,"pipe":2.1,"body":21.4,"post":1.2,"total":35.0},'
                          b'"persons":[{"id":3,"box":[120.5,80.0,400.2,520.7],"score":0.97,"kps":[')
    assert raw.endswith(b'}],"objects":[{"cls":"chair","box":[0.0,300.0,220.0,540.0],"score":0.81}]}')
    assert b", " not in raw and b": " not in raw


def test_obs_room2_record_and_optional_keys():
    base = P.decode_obs(OBS_GOLDEN)
    person = P.Person(id=1, box=(10.0, 10.0, 30.0, 50.0), score=0.5)      # no kps: boxes only
    rec = P.ObsRecord(session="0a1b2c3d", room="room2", seq=7, t_cap=1.5e9, t_proc=1.5e9 + 0.04,
                      w=960, h=540, producer="gpu", b_ms={"dec": 9.0, "pipe": None, "body": None,
                                                           "post": 1.5, "total": 12.0},
                      persons=(person,))
    raw = P.encode_obs(rec)
    assert raw.startswith(b'{"v":1,"session":"0a1b2c3d","room":"room2","seq":7,"a_seq":null,'
                          b'"t_cap":1500000000.0,')
    assert b'"a_mode":null,"a_gate":null' in raw
    assert b'"persons":[{"id":1,"box":[10.0,10.0,30.0,50.0],"score":0.5}]}' in raw   # no kps, no objects
    back = P.decode_obs(raw)
    assert back == rec and back.persons[0].kps is None and back.objects is None
    # objects: None = key omitted (SSD not run), () = ran and found nothing
    rec.objects = ()
    assert P.encode_obs(rec).endswith(b'],"objects":[]}')
    rec.b_ms = {"dec": 9.0, "pipe": 2.1, "body": 21.4, "post": 1.2, "ssd": 7.3, "total": 40.0}
    assert b'"b_ms":{"dec":9.0,"pipe":2.1,"body":21.4,"post":1.2,"total":40.0,"ssd":7.3}' in P.encode_obs(rec)
    # an empty record is explicit: looked, saw nobody
    rec.persons, rec.objects = (), None
    assert P.encode_obs(rec).endswith(b'"persons":[]}')


def test_obs_room1_without_a_fields_is_allowed():
    """Offline gpu_ref records for room1 have no A frame behind them."""
    rec = decode_json(obs_json(producer="gpu_ref", a_seq=None, a_mode=None, a_gate=None, t_cap=None))
    assert (rec.a_seq, rec.a_mode, rec.a_gate, rec.t_cap) == (None, None, None, None)
    assert P.decode_obs(P.encode_obs(rec)) == rec
    rec = decode_json(obs_json(a_mode="raw", a_gate=None))
    assert rec.a_gate is None


def test_obs_unknown_keys_are_kept_and_sent_again():
    d = obs_json(ev="exp2", future={"a": [1, 2]})
    d["persons"][0]["hat"] = True
    d["objects"][0]["depth"] = 2.5
    d["b_ms"]["align"] = 0.4
    rec = P.decode_obs(json.dumps(d, separators=(",", ":")))
    assert rec.extra == {"ev": "exp2", "future": {"a": [1, 2]}}
    assert rec.persons[0].extra == {"hat": True} and rec.objects[0].extra == {"depth": 2.5}
    assert rec.b_ms["align"] == 0.4
    again = json.loads(P.encode_obs(rec))
    assert again.pop("ev") == "exp2" and again.pop("future") == {"a": [1, 2]}
    assert again["persons"][0].pop("hat") is True and again["objects"][0].pop("depth") == 2.5
    assert again["b_ms"].pop("align") == 0.4
    for k in ("ev", "future"):                                 # the same message without the
        del d[k]                                               # unknown keys: nothing else moved
    del d["persons"][0]["hat"], d["objects"][0]["depth"], d["b_ms"]["align"]
    assert again == d and P.decode_obs(P.encode_obs(rec)) == rec
    fields = {k: v for k, v in vars(P.decode_obs(OBS_GOLDEN)).items() if k != "extra"}
    with pytest.raises(ValueError, match="known key"):
        P.ObsRecord(**fields, extra={"seq": 5})
    with pytest.raises(ValueError):
        P.Person(3, (1.0, 1.0, 2.0, 2.0), 0.5, extra={"id": 4})


def test_extra_values_must_survive_being_sent_again():
    """json parses 1e999 (as inf) and a lone surrogate escape, but cannot write
    them back: an unknown key holding one is rejected at decode, and at
    construction, so that whatever decodes can always be encoded."""
    tails = [b',"future":1e999}', b',"future":[1, 1e999]}', b',"future":{"a": [1e999]}}',
             b',"future":"\\ud800"}', b',"future":"ok \\udfff"}', b',"future":NaN}']
    for tail in tails:
        with pytest.raises(ValueError, match="finite number|lone surrogate|not valid JSON"):
            P.decode_obs(OBS_GOLDEN[:-1] + tail)
    line = golden_lines("ctrl_replies_golden.jsonl")[1].encode()
    with pytest.raises(ValueError, match="finite number"):
        P.decode_ctrl_reply(line[:-1] + b',"ev":1e999}', "status")
    good = P.decode_obs(OBS_GOLDEN)
    fields = {k: v for k, v in vars(good).items() if k != "extra"}
    for bad in (float("nan"), float("inf"), float("-inf"), "\ud800", [1e999], {"a": [float("nan")]}):
        with pytest.raises(ValueError, match="finite number|lone surrogate"):
            P.ObsRecord(**fields, extra={"future": bad})
        with pytest.raises(ValueError, match="finite number|lone surrogate"):
            P.ErrorReply("no frame", extra={"future": bad})
    # a lone surrogate in a known string field is refused at decode as well
    with pytest.raises(ValueError, match="lone surrogate"):
        P.decode_ctrl_reply(b'{"ok":false,"error":"bad \\ud800"}', "status")
    with pytest.raises(ValueError, match="lone surrogate"):
        P.decode_ctrl_request(b'{"cmd":"set_a_mode","v":1,"arg":{"mode":"\\udfff"}}')


def test_nesting_in_unknown_keys_is_capped_on_every_python():
    """json itself parses to about 990 levels on 3.10 and about 3000 on 3.12,
    deeper than a recursive walk or the encoder can follow; one cap keeps
    decode and encode in step on both."""
    def extra(depth):
        return OBS_GOLDEN[:-1] + b',"x":' + b"[" * depth + b"]" * depth + b"}"
    ok = P.decode_obs(extra(P._MAX_DEPTH - 1))
    assert P.encode_obs(ok) == extra(P._MAX_DEPTH - 1)
    for depth in (P._MAX_DEPTH, 200, 1500, 2900):
        with pytest.raises(ValueError, match="nested too deeply"):
            P.decode_obs(extra(depth))
    line = golden_lines("ctrl_replies_golden.jsonl")[0].encode()
    with pytest.raises(ValueError, match="nested too deeply"):
        P.decode_ctrl_reply(line[:-1] + b',"x":' + b"[" * 200 + b"]" * 200 + b"}", "ping")
    with pytest.raises(ValueError, match="nested too deeply"):      # built on B, before anything is sent
        P.ObsRecord(**{k: v for k, v in vars(P.decode_obs(OBS_GOLDEN)).items() if k != "extra"},
                    extra={"x": json.loads("[" * 200 + "]" * 200)})
    deep = []
    for _ in range(5000):
        deep = [deep]
    with pytest.raises(ValueError):
        P._dumps({"x": deep}, "obs", 10 ** 9)


@pytest.mark.parametrize("key", ["v", "session", "room", "seq", "a_seq", "t_cap", "t_proc", "w", "h",
                                 "producer", "a_mode", "a_gate", "b_ms", "persons"])
def test_obs_missing_required_key(key):
    with pytest.raises(ValueError, match="missing key"):
        decode_json(obs_json(**{key: DELETE}))


def test_missing_v_says_why_it_is_required():
    e = raised(decode_json, obs_json(v=DELETE))
    assert "every obs record carries it" in str(e)


@pytest.mark.parametrize("key", ["id", "box", "score"])
def test_person_missing_required_key(key):
    with pytest.raises(ValueError, match="missing key"):
        decode_json(obs_json(persons=[without(obs_json()["persons"][0], key)]))


@pytest.mark.parametrize("key", ["cls", "box", "score"])
def test_object_missing_required_key(key):
    with pytest.raises(ValueError, match="missing key"):
        decode_json(obs_json(objects=[without(obs_json()["objects"][0], key)]))


def test_object_key_is_optional_but_person_kps_is_not_a_free_key():
    assert "objects" not in json.loads(P.encode_obs(decode_json(obs_json(objects=DELETE))))
    with pytest.raises(ValueError):
        P.Person(3, (1.0, 1.0, 2.0, 2.0), 0.5, extra={"kps": []})     # kps is a field, not an extra
    with pytest.raises(ValueError):
        P.DetObject("chair", (1.0, 1.0, 2.0, 2.0), 0.5, extra={"score": 1})


@pytest.mark.parametrize("key,value", [
    ("v", "1"), ("v", 1.0), ("v", True),
    ("session", 12345678), ("session", ["9f2c1a7e"]),
    ("seq", "1234"), ("seq", 1234.0), ("seq", True), ("w", "960"), ("h", 540.5),
    ("t_cap", "1797864003.4912"), ("t_proc", None),
    ("producer", 1), ("producer", ["bpu"]),
    ("a_seq", 1180.5), ("a_gate", 1), ("a_gate", "true"), ("a_mode", 4),
    ("b_ms", [9.0, 2.1, 21.4, 1.2, 35.0]), ("b_ms", {"dec": 9.0, "pipe": 2.1, "body": 21.4, "post": 1.2, "total": "35"}),
    ("persons", {}), ("persons", "none"), ("persons", [5]), ("persons", [[120.5, 80.0]]),
    ("objects", {}), ("objects", [5]),
])
def test_obs_type_errors(key, value):
    with pytest.raises(ValueError):
        decode_json(obs_json(**{key: value}))


@pytest.mark.parametrize("key,value", [
    ("id", 0), ("id", "3"), ("id", 3.0), ("id", True),
    ("box", [120.5, 80.0, 400.2]), ("box", [120.5, 80.0, 400.2, 520.7, 1.0]),
    ("box", "120,80,400,520"), ("box", [-1.0, 80.0, 400.2, 520.7]), ("box", [400.2, 80.0, 120.5, 520.7]),
    ("box", [120.5, 80.0, 120.5, 520.7]), ("box", [120.5, 80.0, 960.5, 520.7]), ("box", [120.5, 80.0, 400.2, 540.5]),
    ("score", 1.01), ("score", -0.01), ("score", "0.97"), ("score", True),
    ("kps", [[260.3, 108.5, 0.91]] * 16), ("kps", [[260.3, 108.5, 0.91]] * 18), ("kps", [260.3] * 51),
    ("kps", [[260.3, 108.5]] * 17), ("kps", [[260.3, 108.5, 1.2]] * 17), ("kps", [[260.3, 108.5, -0.1]] * 17),
    ("kps", [[-1.0, -1.0, 0.5]] * 17), ("kps", [[960.5, 108.5, 0.5]] * 17), ("kps", [[260.3, 541.0, 0.5]] * 17),
    ("kps", [[-0.5, 108.5, 0.5]] * 17), ("kps", [[260.3, 108.5, 0.91]] * 16 + [[0.0, 0.0, 0.0]]),
])
def test_person_out_of_range_or_misshapen(key, value):
    """Through the whole record (bounds against the image size need w and h)."""
    with pytest.raises(ValueError):
        decode_json(obs_json(persons=[person_json(**{key: value})]))


@pytest.mark.parametrize("key,value", [
    ("id", 0), ("id", "3"), ("id", 3.0), ("id", True),
    ("box", [120.5, 80.0, 400.2]), ("box", [120.5, 80.0, 400.2, 520.7, 1.0]),
    ("box", [-1.0, 80.0, 400.2, 520.7]), ("box", [400.2, 80.0, 120.5, 520.7]), ("box", [120.5, 80.0, 120.5, 520.7]),
    ("score", 1.01), ("score", -0.01), ("score", "0.97"),
    ("kps", [[260.3, 108.5, 0.91]] * 16), ("kps", [[260.3, 108.5, 0.91]] * 18), ("kps", [260.3] * 51),
    ("kps", [[260.3, 108.5]] * 17), ("kps", [[260.3, 108.5, 1.2]] * 17),
    ("kps", [[-1.0, -1.0, 0.5]] * 17), ("kps", [[260.3, 108.5, 0.91]] * 16 + [[0.0, 0.0, 0.0]]),
])
def test_person_rules_hold_on_a_bare_person(key, value):
    """What B builds by hand fails at construction, before anything is sent."""
    with pytest.raises(ValueError):
        P.Person(**person_json(**{key: value}))


def test_person_in_image_bounds_need_the_record():
    """A box or a visible keypoint past the far edges is only wrong once w and h are known."""
    assert P.Person(**person_json(box=[120.5, 80.0, 960.5, 520.7]))          # fine on its own
    assert P.Person(**person_json(kps=[[960.5, 108.5, 0.5]] * 17))
    with pytest.raises(ValueError, match="outside the image"):
        P.Person(**person_json(kps=[[-0.5, 108.5, 0.5]] * 17))             # negative is always wrong
    good = decode_json(obs_json())
    person = P.Person(4, (0.0, 0.0, 961.0, 10.0), 0.9, good.persons[0].kps)
    with pytest.raises(ValueError, match="outside the image"):
        record_like(good, persons=(person,))
    person = P.Person(4, (0.0, 0.0, 96.0, 10.0), 0.9, [[960.5, 108.5, 0.5]] * 17)
    with pytest.raises(ValueError, match="outside the image"):
        record_like(good, persons=(person,))
    # the same two records go through the wire
    for bad in ({"persons": [person_json(box=[120.5, 80.0, 960.5, 520.7])]},
                {"persons": [person_json(kps=[[960.5, 108.5, 0.5]] * 17)]},
                {"persons": [person_json(kps=[[-0.5, 108.5, 0.5]] * 17)]}):
        with pytest.raises(ValueError, match="outside the image"):
            decode_json(obs_json(**bad))


def test_float_noise_at_the_image_border_is_clipped_not_rejected():
    """design.md 3.2 makes the producer clip to the image.  A box that lands
    a float32 rounding past w or h must not cost the whole record: up to
    _XY_TOL is clipped, here and on the wire; more is still an error."""
    tiny, over = P._XY_TOL / 10, P._XY_TOL * 10
    good = decode_json(obs_json())
    edge = ((960.0 + tiny, 540.0 + tiny, 0.9),) * 17
    person = P.Person(3, (120.5, 80.0, 960.0 + tiny, 540.0 + tiny), 0.97, edge)
    rec = record_like(good, persons=(person,))
    assert person.box == (120.5, 80.0, 960.0, 540.0) and person.kps[0] == (960.0, 540.0, 0.9)
    assert P.decode_obs(P.encode_obs(rec)) == rec
    assert b'"box":[120.5,80.0,960.0,540.0]' in P.encode_obs(rec)
    lower = P.Person(3, (-tiny, -tiny, 400.2, 520.7), 0.97, ((-tiny, -tiny, 0.9),) * 17)
    assert lower.box == (0.0, 0.0, 400.2, 520.7) and lower.kps[0] == (0.0, 0.0, 0.9)
    rec = decode_json(obs_json(persons=[person_json(box=[120.5, 80.0, 960.0 + tiny, 520.7],
                                                    kps=[[960.0 + tiny, 108.5, 0.9]] * 17)],
                               objects=[{"cls": "chair", "box": [0.0, 300.0, 220.0, 540.0 + tiny], "score": 0.8}]))
    assert rec.persons[0].box[2] == 960.0 and rec.persons[0].kps[0][0] == 960.0
    assert rec.objects[0].box[3] == 540.0
    for bad in (person_json(box=[120.5, 80.0, 960.0 + over, 520.7]),
                person_json(kps=[[960.0 + over, 108.5, 0.9]] * 17),
                person_json(box=[-over, 80.0, 400.2, 520.7]), person_json(kps=[[-over, 108.5, 0.9]] * 17)):
        with pytest.raises(ValueError, match="outside the image"):
            decode_json(obs_json(persons=[bad]))
    with pytest.raises(ValueError, match="outside the image"):
        P.Person(3, (-over, 80.0, 400.2, 520.7), 0.97)
    with pytest.raises(ValueError, match="outside the image"):
        decode_json(obs_json(objects=[{"cls": "chair", "box": [0.0, 300.0, 220.0, 540.0 + over], "score": 0.8}]))
    with pytest.raises(ValueError):                              # clipping must not collapse a box
        P.Person(3, (-tiny, 80.0, 0.0, 520.7), 0.97)


@pytest.mark.parametrize("patch", [
    {"seq": -1}, {"a_seq": -5}, {"w": 0}, {"h": -1},
    {"session": "9f2c1a7"}, {"session": "9f2c1a7e0"}, {"session": "9f2c1a7g"}, {"session": "9F2C1A7G"},
    {"room": "room3"}, {"room": "ROOM1"}, {"producer": "ssd"}, {"a_mode": "turbo"},
    {"b_ms": {"pipe": 2.1, "body": 21.4, "post": 1.2, "total": 35.0}},
    {"b_ms": {"dec": 9.0, "pipe": 2.1, "body": 21.4, "post": 1.2}},
    {"b_ms": {"dec": 9.0, "pipe": 2.1, "body": 21.4, "post": 1.2, "total": None}},
    {"b_ms": {"dec": 9.0, "pipe": 2.1, "body": 21.4, "post": 1.2, "total": 20.0}},       # below body (21.4)
    {"b_ms": {"dec": 9.0, "pipe": 23.5, "body": 21.4, "post": 1.2, "total": 30.0}},      # dec+pipe+post is 33.7
    {"b_ms": {"dec": 9.0, "pipe": 2.1, "body": 21.4, "post": -1.2, "total": 35.0}},
    {"a_mode": "raw", "a_gate": True},
    {"room": "room2", "a_seq": 5}, {"room": "room2", "a_mode": "cascade"},
    {"room": "room2", "t_cap": None},
    {"persons": [obs_json()["persons"][0], obs_json()["persons"][0]]},          # id 3 twice
    {"objects": [{"cls": "TV", "box": [0.0, 300.0, 220.0, 540.0], "score": 0.8}]},
    {"objects": [{"cls": "dining_table", "box": [0.0, 300.0, 220.0, 540.0], "score": 0.8}]},
    {"objects": [{"cls": "", "box": [0.0, 300.0, 220.0, 540.0], "score": 0.8}]},
    {"objects": [{"cls": "chair", "box": [0.0, 300.0, 220.0, 541.0], "score": 0.8}]},
    {"objects": [{"cls": "chair", "box": [0.0, 300.0, 220.0, 540.0], "score": 1.5}]},
])
def test_obs_out_of_range(patch):
    with pytest.raises(ValueError):
        decode_json(obs_json(**patch))


DISJOINT = {"dec": 9.0, "pipe": 2.1, "body": 21.4, "post": 1.2, "total": 35.0}
NESTED = {"dec": 9.0, "pipe": 23.5, "body": 21.4, "post": 1.2, "total": 35.0}    # pipe = round trip incl. body


def test_b_ms_accepts_both_timing_conventions():
    """pipe may be the whole round trip to bpu_server (b_edge/selftest_bpu.py:
    t_pipe around srv.infer_body, body = the server's own ms), in which case
    body sits inside pipe and the four stages sum past total."""
    good = decode_json(obs_json())
    for ms in (DISJOINT, NESTED):
        assert decode_json(obs_json(b_ms=ms)).b_ms == ms
        rec = record_like(good, b_ms=ms)                          # built on B, then encoded
        assert P.decode_obs(P.encode_obs(rec)) == rec
    assert P.b_ms_additive(DISJOINT) and not P.b_ms_additive(NESTED)
    four = dict(DISJOINT, total=33.19)                            # the four sum to 33.7: accepted
    assert decode_json(obs_json(b_ms=four)).b_ms["total"] == 33.19
    assert not P.b_ms_additive(four)
    assert not P.b_ms_additive({}) and not P.b_ms_additive(dict(DISJOINT, total=None))


def test_b_ms_total_covers_dec_pipe_post_and_body():
    stages = {"dec": 9.0, "pipe": 2.1, "body": None, "post": 1.2}           # dec + pipe + post = 12.3
    assert decode_json(obs_json(b_ms=dict(stages, total=12.1))).b_ms["total"] == 12.1   # rounding slack
    with pytest.raises(ValueError, match="below dec\\+pipe\\+post"):
        decode_json(obs_json(b_ms=dict(stages, total=11.7)))
    body = {"dec": None, "pipe": None, "body": 21.4, "post": None}
    assert decode_json(obs_json(b_ms=dict(body, total=21.2))).b_ms["total"] == 21.2
    with pytest.raises(ValueError, match="or body"):
        decode_json(obs_json(b_ms=dict(body, total=20.8)))
    with pytest.raises(ValueError, match="or body"):
        record_like(decode_json(obs_json()), b_ms=dict(DISJOINT, total=5.0))   # on B as well


@pytest.mark.parametrize("raw", [
    b"", b"{", b"[]", b"null", b"5", b'"obs"', b"{} 1", b'{"v":1,"v":1}',
    b'\xef\xbb\xbf{"v":1}', b"\xff\xfe", b'{"v":NaN}', b'{"v":Infinity}',
    b'{"v":1,"session":"9f2c1a7e","room":"room1","seq":1,"a_seq":null,"t_cap":1e999,"t_proc":0,'
    b'"w":1,"h":1,"producer":"bpu","a_mode":null,"a_gate":null,"b_ms":{},"persons":[]}',
    b"[" * 100000 + b"]" * 100000,
    None, 5, 3.5, True, ["{}"], {}, object(),
], ids=lambda r: repr(r)[:40])
def test_obs_malformed_input_raises_value_error(raw):
    with pytest.raises(ValueError) as e:
        P.decode_obs(raw)
    assert len(str(e.value)) < 300


def test_size_caps_are_checked_before_parsing_and_on_encode():
    """A message over the cap is refused before any parsing (even when it is
    also garbage), and the encoders refuse what the other side would drop."""
    assert (P.MAX_RECORD_BYTES, P.MAX_REQUEST_BYTES, P.MAX_REPLY_BYTES) == (65536, 65536, 8 * 1024 * 1024)
    for decode, cap in ((P.decode_obs, P.MAX_RECORD_BYTES), (P.decode_ctrl_request, P.MAX_REQUEST_BYTES),
                        (lambda raw: P.decode_ctrl_reply(raw, "status"), P.MAX_REPLY_BYTES)):
        with pytest.raises(ValueError, match="too large"):
            decode(b"[" * (cap + 1))                               # too big AND garbage: size first
        with pytest.raises(ValueError, match="malformed JSON"):
            decode(b"[" * cap)                                     # just under: it got to the parser
    with pytest.raises(ValueError, match="too large"):
        P.decode_obs(" " * (P.MAX_RECORD_BYTES + 1))               # str input is capped too
    with pytest.raises(ValueError, match="too large"):
        P.decode_obs_message([b"obs", b"[" * (P.MAX_RECORD_BYTES + 1)])
    good = decode_json(obs_json())
    crowd = tuple(P.Person(i + 1, (1.0, 1.0, 9.0, 9.0), 0.9) for i in range(2000))
    with pytest.raises(ValueError, match="over the 65536"):
        P.encode_obs(record_like(good, persons=crowd))
    with pytest.raises(ValueError, match="over the"):
        P.encode_thumb(P.ThumbHeader("9f2c1a7e", "room1", 1, 1.0, 320, 180, extra={"pad": "x" * 70000}), JPEG)
    with pytest.raises(ValueError, match="over the"):
        P.encode_crop(P.CropHeader("9f2c1a7e", "room1", 1, 1.0, 3, (0.0, 0.0, 9.0, 9.0), 8, 8, 80,
                                   extra={"pad": "x" * 70000}), JPEG)
    with pytest.raises(ValueError, match="over the"):
        P.encode_ctrl_request(P.SetAModeRequest("x" * 70000))
    with pytest.raises(ValueError, match="over the"):
        P.encode_ctrl_reply(P.ErrorReply("x", extra={"pad": "x" * (P.MAX_REPLY_BYTES + 1)}))


def test_error_messages_do_not_echo_huge_values():
    """A 60 KB value (under the cap) must not make a 60 KB exception text."""
    err = raised(decode_json, obs_json(seq="x" * 60000))
    assert len(str(err)) < 150 and str(err).startswith("seq: expected an int, got str ")
    err = raised(P.decode_ctrl_request, b'{"cmd":"' + b"x" * 60000 + b'","v":1}')
    assert isinstance(err, P.UnknownCommand) and len(str(err)) < 150
    assert P.encode_ctrl_reply(P.decode_error_reply(err)) == b'{"ok":false,"error":"unknown cmd"}'
    err = raised(P.decode_ctrl_request, json.dumps({"cmd": "status", "v": 1, "x" + "y" * 60000: 1}).encode())
    assert len(str(err)) < 150 and "unexpected key" in str(err)
    err = raised(P.decode_obs_message, [b"x" * 60000, b"{}"])
    assert len(str(err)) < 150 and "expected topic" in str(err)


def test_obs_unknown_version_has_its_own_exception():
    with pytest.raises(P.UnsupportedVersion) as e:
        decode_json(obs_json(v=2))
    assert e.value.version == 2 and issubclass(P.UnsupportedVersion, ValueError)
    for bad in (DELETE, "1", 1.0, True, None):
        with pytest.raises(P.ProtocolError) as e:
            decode_json(obs_json(v=bad))
        assert not isinstance(e.value, P.UnsupportedVersion)


def test_decoders_take_zmq_frames_and_whole_obs_messages():
    """recv_multipart(copy=False) hands out zmq.Frame objects; obs also has a
    whole-message entry that checks the topic and the part count."""
    raw = P.encode_obs(P.decode_obs(OBS_GOLDEN))
    assert P.decode_obs(zmq.Frame(raw)) == P.decode_obs(raw) == P.decode_obs(bytearray(raw)) \
        == P.decode_obs(memoryview(raw)) == P.decode_obs(raw.decode())
    parts = [zmq.Frame(b"obs"), zmq.Frame(raw)]
    assert P.decode_obs_message(parts) == P.decode_obs(raw)
    assert P.encode_obs_message(P.decode_obs(raw)) == [b"obs", raw]
    for bad in ([raw], [raw, raw, raw], [b"thumb", raw], [b"obs"], b"obs", [b"obs", b"{"], [b"obs", None], None):
        with pytest.raises(ValueError):
            P.decode_obs_message(bad)
    hdr = P.ThumbHeader("9f2c1a7e", "room1", 1, 1.0, 320, 180)
    back, jpeg = P.decode_thumb([zmq.Frame(p) for p in P.encode_thumb(hdr, JPEG)])
    assert back == hdr and jpeg == JPEG
    crop = P.CropHeader("9f2c1a7e", "room1", 1, 1.0, 3, (0.0, 0.0, 9.0, 9.0), 8, 8, 80)
    back, jpeg = P.decode_crop([zmq.Frame(p) for p in P.encode_crop(crop, JPEG)])
    assert back == crop and jpeg == JPEG
    assert P.decode_ctrl_request(zmq.Frame(b'{"cmd":"status","v":1}')) == P.StatusRequest()
    pong = P.decode_ctrl_reply(zmq.Frame(golden_lines("ctrl_replies_golden.jsonl")[0].encode()), "ping")
    assert pong.t_reply == 1797864003.5034


def test_obs_accepts_numpy_values_and_normalises_them():
    plain = P.decode_obs(OBS_GOLDEN)
    kps = np.array(plain.persons[0].kps, dtype=np.float32)
    person = P.Person(id=np.int64(3), box=np.array([120.5, 80.0, 400.2, 520.7]), score=np.float32(0.97),
                      kps=kps)
    rec = P.ObsRecord(session=np.str_("9f2c1a7e"), room="room1", seq=np.int32(1234), a_seq=np.int16(1180),
                      t_cap=np.float64(1797864003.4912), t_proc=1797864003.5312, w=np.array(960), h=540,
                      producer="bpu", a_mode="cascade", a_gate=np.bool_(True),
                      b_ms={"dec": np.float32(9.0), "pipe": 2.1, "body": np.float16(21.4), "post": 1.2, "total": 35.0},
                      persons=(person,))
    assert type(rec.seq) is int and type(rec.w) is int and type(rec.a_gate) is bool
    assert type(person.score) is float and type(person.kps[0][0]) is float
    assert rec.b_ms["body"] == float(np.float16(21.4)) and type(rec.b_ms["body"]) is float
    back = P.decode_obs(P.encode_obs(rec))
    assert back.a_gate is True and back.persons[0].id == 3 and len(back.persons[0].kps) == 17


def test_numpy_bools_are_bools_everywhere():
    """numpy's bool is not a numbers.Real, so the ABCs alone miss it (design
    fields a_gate, objects, thumbs, running, a_reachable)."""
    good = decode_json(obs_json())
    for value, expected in ((np.bool_(True), True), (np.bool_(False), False), (np.array(True), True)):
        rec = record_like(good, a_gate=value)
        assert rec.a_gate is expected and type(rec.a_gate) is bool
        patch = P.ConfigPatch(thumbs=value, objects=value)
        assert patch.thumbs is expected and patch.objects is expected
    st = P.decode_ctrl_reply(json.dumps(status_json()), "status").status
    st = P.BStatus(**{**vars(st), "running": np.bool_(False), "a_reachable": np.array(True)})
    assert st.running is False and st.a_reachable is True
    # a rejected value is reported with its type, never as "got True"
    e = raised(P._bool, 1, "x")
    assert str(e) == "x: expected true or false, got int 1"
    e = raised(P._bool, np.array([True]), "x")
    assert "ndarray" in str(e) and not str(e).endswith("got True")
    with pytest.raises(ValueError):
        record_like(good, a_gate=1)
    with pytest.raises(ValueError):
        record_like(good, a_gate=np.array([True]))                  # a 1-element array is not a bool


def test_encode_obs_rechecks_a_mutated_record():
    rec = P.decode_obs(OBS_GOLDEN)
    rec.persons[0].score = 2.0
    with pytest.raises(ValueError, match="score"):
        P.encode_obs(rec)
    rec.persons[0].score = 0.9
    rec.seq = "x"
    with pytest.raises(ValueError, match="seq"):
        P.encode_obs(rec)
    with pytest.raises(ValueError):
        P.encode_obs({"v": 1})


def test_new_session_id_has_the_wire_format():
    ids = {P.new_session() for _ in range(50)}
    assert all(P._session(s) == s and len(s) == 8 for s in ids) and len(ids) == 50


# ------------------------------------------------- thumb and crop (3.3)

def test_jpeg_payload_must_be_a_complete_stream():
    """SOI alone let half a JPEG through; now the segments are walked up to EOI."""
    assert P._jpeg_problem(JPEG) is None and P._jpeg_problem(NOISY_JPEG) is None
    assert b"\xff\x00" in NOISY_JPEG                              # a stuffed FF in the scan data
    assert P._jpeg_problem(JPEG + b"\x00" * 32) is None             # padding after EOI is fine
    assert P._jpeg_problem(JPEG + b"junk") is None
    for jpeg in (JPEG, NOISY_JPEG):
        assert all(P._jpeg_problem(jpeg[:n]) for n in range(1, len(jpeg)))   # every truncation is caught
        assert P._jpeg_problem(jpeg[:-2]).startswith("truncated")
        assert P._jpeg_problem(jpeg[:-1]).startswith("truncated")
        assert P._jpeg_problem(jpeg[1:]).startswith("no SOI")
    for bad, why in ((b"", "no SOI"), (b"not jpeg", "no SOI"), (b"\xff\xd8", "truncated"),
                     (b"\xff\xd8\xff", "truncated"), (b"\xff\xd8\x00\x01\x02", "expected a marker"),
                     (b"\xff\xd8\xff\xe0trunc", "bad segment length"), (b"\xff\xd8\xff\xd9", "no scan before EOI"),
                     (b"\xff\xd8\xff\xd9junk", "no scan before EOI"),
                     (b"\xff\xd8\xff\xd0", "unexpected marker"), (b"\xff\xd8\xff\xc0\x00\x01", "bad segment length")):
        assert why in P._jpeg_problem(bad), bad


def test_crop_example_roundtrips_byte_for_byte():
    hdr, jpeg = P.decode_crop(P.encode_crop(P.CropHeader.from_json(json.loads(CROP_EXAMPLE)), JPEG))
    assert P.encode_crop(hdr, jpeg) == [b"crop", CROP_EXAMPLE.encode(), JPEG]
    assert (hdr.id, hdr.crop, hdr.w, hdr.h, hdr.jpeg_q) == (3, (50.6, 0.0, 470.1, 540.0), 248, 320, 80)
    assert hdr.v == 1 and hdr.seq == 1234 and hdr.t_cap == 1797864003.4912
    whole = P.CropHeader(session="9f2c1a7e", room="room2", seq=1, t_cap=1.0, id=None,
                         crop=(0.0, 0.0, 960.0, 540.0), w=640, h=360, jpeg_q=80)
    assert P.decode_crop(P.encode_crop(whole, JPEG))[0] == whole
    assert b'"id":null,"crop":[0.0,0.0,960.0,540.0],"w":640,"h":360' in P.encode_crop(whole, JPEG)[1]


@pytest.mark.parametrize("patch", [
    {"id": 0}, {"id": 3.0}, {"crop": [470.1, 0.0, 50.6, 540.0]}, {"crop": [0.0, 0.0, 960.0, 540.0, 1.0]},
    {"w": 247}, {"h": 0}, {"jpeg_q": 0}, {"jpeg_q": 101}, {"v": 2}, {"room": "room3"}, {"session": "x"},
    {"t_cap": None, "room": "room2"}, {"seq": -1}, {"crop": [-1.0, 0.0, 50.6, 540.0]},
])
def test_crop_header_validation(patch):
    d = json.loads(CROP_EXAMPLE)
    d.update(patch)
    with pytest.raises(ValueError):
        P.decode_crop([b"crop", json.dumps(d).encode(), JPEG])
    d = json.loads(CROP_EXAMPLE)
    del d["w"]
    with pytest.raises(ValueError, match="missing key"):
        P.decode_crop([b"crop", json.dumps(d).encode(), JPEG])


def test_thumb_roundtrip_and_keeps_unknown_keys():
    hdr = P.ThumbHeader(session="9f2c1a7e", room="room1", seq=1234, t_cap=None, w=320, h=180)
    parts = P.encode_thumb(hdr, JPEG)
    assert parts[0] == b"thumb" and parts[1] == (b'{"v":1,"session":"9f2c1a7e","room":"room1","seq":1234,'
                                                 b'"t_cap":null,"w":320,"h":180}')
    back, jpeg = P.decode_thumb(parts)
    assert back == hdr and jpeg == JPEG
    back2, _ = P.decode_thumb([b"thumb", b'{"v":1,"session":"9f2c1a7e","room":"room2","seq":1,"t_cap":5.0,'
                                     b'"w":320,"h":180,"q":75}', JPEG])
    assert back2.extra == {"q": 75} and P.encode_thumb(back2, JPEG)[1].endswith(b'"h":180,"q":75}')


@pytest.mark.parametrize("parts", [
    [b"thumb", b"{}", JPEG], [b"thumb", b"{}", JPEG, JPEG], b"thumb", None,
    [b"crop", b"{}", JPEG], [b"obs", b"{}", JPEG],
    [b"thumb", b"{", JPEG], [b"thumb", b"[]", JPEG], [b"thumb", b"{}", b""], [b"thumb", b"{}", b"not jpeg"],
    [b"thumb", b'{"v":2}', JPEG], [b"thumb", b'{"v":1,"session":"9f2c1a7e","room":"room1","seq":1,'
                                   b'"t_cap":1.0,"w":0,"h":180}', JPEG],
    [b"thumb", b'{"v":1,"session":"9f2c1a7e","room":"room1","seq":1,"t_cap":1.0,"w":320}', JPEG],
    [b"thumb", b'{"v":1,"session":"9f2c1a7e","room":"room1","seq":1,"t_cap":1.0,"w":320}', JPEG[:2]],
    [b"thumb", b'{"v":1,"session":"9f2c1a7e","room":"room1","seq":1,"t_cap":1.0,"w":320}', JPEG[:-1]],
], ids=lambda p: repr(p)[:50])
def test_thumb_malformed_messages(parts):
    with pytest.raises(ValueError):
        P.decode_thumb(parts)
    with pytest.raises(ValueError):
        P.decode_crop(parts)


def test_thumb_and_crop_need_a_complete_jpeg_payload():
    hdr = P.ThumbHeader("9f2c1a7e", "room1", 1, 1.0, 320, 180)
    crop = P.CropHeader("9f2c1a7e", "room1", 1, 1.0, 3, (0.0, 0.0, 320.0, 180.0), 320, 180, 80)
    head = P.encode_thumb(hdr, JPEG)[1]
    for payload in (b"", b"png", b"\x00" * 4, None, b"\xff\xd8", b"\xff\xd8\xff", b"\xff\xd8\x00\x01\x02",
                    b"\xff\xd8\xff\xe0trunc", JPEG[:2], JPEG[:-1], JPEG[:-2], NOISY_JPEG[:-1]):
        with pytest.raises(ValueError, match="JPEG|payload"):
            P.encode_thumb(hdr, payload)
        with pytest.raises(ValueError, match="JPEG|payload"):
            P.encode_crop(crop, payload)
        with pytest.raises(ValueError, match="JPEG|payload"):
            P.decode_thumb([b"thumb", head, payload])
        with pytest.raises(ValueError, match="JPEG|payload"):
            P.decode_crop([b"crop", head, payload])
    for jpeg in (JPEG, NOISY_JPEG, JPEG + b"\x00" * 8):            # complete streams pass both ways
        assert P.decode_thumb(P.encode_thumb(hdr, jpeg))[1] == jpeg
        assert P.decode_crop(P.encode_crop(crop, jpeg))[1] == jpeg
    with pytest.raises(ValueError):
        P.encode_thumb(crop, JPEG)
    with pytest.raises(ValueError):
        P.encode_crop(hdr, JPEG)


# ---------------------------------------------- control requests (3.4)

def golden_lines(name):
    return (FIXTURES / name).read_bytes().decode("utf-8").splitlines()


def test_ctrl_requests_golden_bytes():
    types = [P.PingRequest, P.StatusRequest, P.SetConfigRequest, P.SetAModeRequest,
             P.SetRateLimitRequest, P.CaptureRequest]
    for cmd, line, cls in zip(CTRL_CMDS, golden_lines("ctrl_requests_golden.jsonl"), types):
        req = P.decode_ctrl_request(line)
        assert isinstance(req, cls) and req.__class__ is cls
        assert P.decode_ctrl_request(P.encode_ctrl_request(req)) == req
        assert P.encode_ctrl_request(req) == line.encode(), cmd          # byte for byte
    assert P.encode_ctrl_request(P.PingRequest(t0=1.5)) == b'{"cmd":"ping","v":1,"t0":1.5}'
    assert P.encode_ctrl_request(P.StatusRequest()) == b'{"cmd":"status","v":1}'
    assert P.encode_ctrl_request(P.SetRateLimitRequest(kb_per_s=0)) == \
        b'{"cmd":"set_rate_limit","v":1,"arg":{"kb_per_s":0.0}}'      # KB/s, never x8 or /8
    assert P.encode_ctrl_request(P.SetAModeRequest("raw")) == b'{"cmd":"set_a_mode","v":1,"arg":{"mode":"raw"}}'
    assert P.encode_ctrl_request(P.CaptureRequest("room1")) == b'{"cmd":"capture","v":1,"arg":{"room":"room1"}}'


def test_ctrl_unknown_command_gets_the_specified_reply():
    for line in (b'{"cmd":"reboot","v":1}', b'{"cmd":"set_mode","v":1,"arg":{"mode":"raw"}}', b'{"cmd":5,"v":1}'):
        with pytest.raises(P.UnknownCommand):
            P.decode_ctrl_request(line)
    assert issubclass(P.UnknownCommand, ValueError)
    # a REP socket must answer something: this is the reply design.md 3.4 names
    assert P.encode_ctrl_reply(P.unknown_cmd_reply()) == b'{"ok":false,"error":"unknown cmd"}'
    with pytest.raises(ValueError, match="missing key"):
        P.decode_ctrl_request(b'{"v":1}')


def test_ctrl_request_version_rules():
    """``v`` is read before ``cmd``: a message of an unknown version cannot be
    interpreted at all, so even {"cmd":"reboot","v":0} is an UnsupportedVersion."""
    with pytest.raises(P.UnsupportedVersion) as e:
        P.decode_ctrl_request(b'{"cmd":"ping","v":2,"t0":1.0}')
    assert e.value.version == 2
    with pytest.raises(P.UnsupportedVersion) as e:
        P.decode_ctrl_request(b'{"cmd":"reboot","v":0}')
    assert e.value.version == 0
    for bad in (DELETE, "1", 1.0, True, None):
        body = {} if bad is DELETE else {"v": bad}
        with pytest.raises(P.ProtocolError) as e:
            P.decode_ctrl_request(json.dumps({"cmd": "status", **body}))
        assert not isinstance(e.value, P.UnsupportedVersion)
    # written without v (as the design.md 3.4 table shows) it is refused, and told why
    for line in (b'{"cmd":"status"}', b'{"cmd":"set_config","arg":{"thumbs":true}}', b'{"cmd":"ping","t0":1.0}',
                 b'{"cmd":"set_a_mode","arg":{"mode":"cascade"}}', b'{"cmd":"set_rate_limit","arg":{"kb_per_s":0}}',
                 b'{"cmd":"capture","arg":{"room":"room2"}}'):
        e = raised(P.decode_ctrl_request, line)
        assert "every PC -> B request carries it, design.md 3" in str(e)


def test_set_a_mode_passes_only_cascade_and_raw():
    for mode in ("cascade", "raw"):
        req = P.decode_ctrl_request(json.dumps({"cmd": "set_a_mode", "v": 1, "arg": {"mode": mode}}))
        assert req.mode == mode
    for mode in ("event", "privacy", "turbo"):
        with pytest.raises(P.RequestRejected, match="mode not allowed: " + mode):
            P.decode_ctrl_request(json.dumps({"cmd": "set_a_mode", "v": 1, "arg": {"mode": mode}}))
    with pytest.raises(P.RequestRejected, match="mode not allowed"):
        P.decode_ctrl_request(P.encode_ctrl_request(P.SetAModeRequest("event")))   # end to end


BAD_REQUESTS = [
    b'{"cmd":"ping","v":1}', b'{"cmd":"ping","v":1,"t0":"1.0"}', b'{"cmd":"ping","v":1,"t0":NaN}',
    b'{"cmd":"ping","v":1,"t0":1.0,"x":1}', b'{"cmd":"status","v":1,"arg":{}}',
    b'{"cmd":"set_config","v":1}', b'{"cmd":"set_config","v":1,"arg":[]}',
    b'{"cmd":"set_config","v":1,"arg":{"typo":1}}', b'{"cmd":"set_config","v":1,"arg":{"thumbs":"yes"}}',
    b'{"cmd":"set_config","v":1,"arg":{"producer":{"room1":"gpu_ref"}}}',
    b'{"cmd":"set_config","v":1,"arg":{"producer":{"room3":"gpu"}}}',
    b'{"cmd":"set_config","v":1,"arg":{"producer":{}}}', b'{"cmd":"set_config","v":1,"arg":{"producer":"gpu"}}',
    b'{"cmd":"set_config","v":1,"arg":{"thumb_w":0}}', b'{"cmd":"set_config","v":1,"arg":{"thumb_w":320.0}}',
    b'{"cmd":"set_config","v":1,"arg":{"max_persons":0}}', b'{"cmd":"set_config","v":1,"arg":{"thumb_fps":0}}',
    b'{"cmd":"set_config","v":1,"arg":{"objects_every_s":-1}}', b'{"cmd":"set_config","v":1,"arg":{"gpu_frame_fps":0}}',
    b'{"cmd":"set_config","v":1,"arg":{"target_fps":{"room2":0}}}', b'{"cmd":"set_config","v":1,"arg":{"target_fps":{"room2":"15"}}}',
    b'{"cmd":"set_config","v":1,"arg":{"frame_long_side":640.5}}', b'{"cmd":"set_config","v":1,"arg":{"crop_pad_frac":-0.1}}',
    b'{"cmd":"set_config","v":1,"arg":{"kps_conf_min":1.2}}', b'{"cmd":"set_config","v":1,"arg":{"kps_conf_min":0.25,"extra":1}}',
    b'{"cmd":"set_a_mode","v":1}', b'{"cmd":"set_a_mode","v":1,"arg":{"mode":"cascade","x":1}}',
    b'{"cmd":"set_a_mode","v":1,"arg":{"mode":5}}',
    b'{"cmd":"set_rate_limit","v":1,"arg":{"kb_per_s":-1}}', b'{"cmd":"set_rate_limit","v":1,"arg":{"kb_per_s":"8"}}',
    b'{"cmd":"set_rate_limit","v":1,"arg":{"kbps":8}}',
    b'{"cmd":"capture","v":1,"arg":{"room":"room3"}}', b'{"cmd":"capture","v":1,"arg":{"rooms":"room1"}}',
    b"", b"[]", b"{", b'{"cmd":"ping","v":1,"v":1}', None,
]


@pytest.mark.parametrize("line", BAD_REQUESTS, ids=lambda r: repr(r)[:60])
def test_ctrl_request_validation(line):
    with pytest.raises(ValueError) as e:
        P.decode_ctrl_request(line)
    assert not isinstance(e.value, (P.UnknownCommand, P.UnsupportedVersion, P.RequestRejected))


def test_every_bad_request_still_gets_a_reply():
    """B's REP socket answers every request or the PC's REQ socket stalls
    (design.md 3.4).  Whatever decode_ctrl_request raises, the control thread
    has something to send back -- and it is a well-formed error reply."""
    bad = BAD_REQUESTS + [b'{"cmd":"reboot","v":1}', b'{"cmd":"set_mode","v":1,"arg":{"mode":"raw"}}',
                          b'{"cmd":"ping","v":2,"t0":1.0}', b'{"cmd":"reboot","v":0}', b'{"cmd":"status","v":99}',
                          b'{"cmd":"set_a_mode","v":1,"arg":{"mode":"event"}}', b'{"v":1}', b'{"cmd":"status"}',
                          b'{"cmd":"' + b"x" * 60000 + b'","v":1}', b"{" + b" " * (P.MAX_REQUEST_BYTES + 1)]
    assert len(bad) > 40
    for line in bad:
        with pytest.raises(ValueError) as e:
            P.decode_ctrl_request(line)
        raw = P.encode_ctrl_reply(P.decode_error_reply(e.value))
        assert len(raw) < 400, line
        assert json.loads(raw)["ok"] is False and json.loads(raw)["error"]
        assert type(P.decode_ctrl_reply(raw, "status")) is P.ErrorReply


def test_decode_error_reply_mapping():
    def raised_by(line):
        return raised(P.decode_ctrl_request, line)

    unknown = P.encode_ctrl_reply(P.decode_error_reply(raised_by(b'{"cmd":"reboot","v":1}')))
    assert unknown == b'{"ok":false,"error":"unknown cmd"}'
    # the text design.md 3.4 spells out comes out verbatim, with no prefix
    event = P.encode_ctrl_reply(P.decode_error_reply(raised_by(b'{"cmd":"set_a_mode","v":1,"arg":{"mode":"event"}}')))
    assert event == b'{"ok":false,"error":"mode not allowed: event"}'
    # design.md 3 says "drop and count" for another v; the reply itself is the implementation's choice
    version = P.encode_ctrl_reply(P.decode_error_reply(raised_by(b'{"cmd":"ping","v":2,"t0":1.0}')))
    assert version == b'{"ok":false,"error":"unsupported v: 2"}' and version == P.encode_ctrl_reply(
        P.unsupported_version_reply(2))
    other = P.decode_error_reply(raised_by(b'{"cmd":"ping","v":1}'))
    assert other.error == "bad request: missing key 't0'"
    assert P.decode_error_reply(raised_by(b'{"cmd":"status"}')).error.endswith("design.md 3)")
    assert P.decode_error_reply(ValueError("not from this module")).error == "bad request: not from this module"
    with pytest.raises(TypeError):
        P.decode_error_reply(RuntimeError("not a ValueError"))


def test_set_config_patch_keeps_only_given_keys_and_may_name_one_room():
    line = golden_lines("ctrl_requests_golden.jsonl")[2]
    req = P.decode_ctrl_request(line)
    assert req.config.producer == {"room2": "gpu"} and req.config.thumbs is True and req.config.thumb_fps == 0.5
    assert req.config.objects is None and req.config.target_fps is None
    assert P.encode_ctrl_request(req) == line.encode()
    empty = P.decode_ctrl_request(b'{"cmd":"set_config","v":1,"arg":{}}')
    assert empty.config.to_json() == {}
    with pytest.raises(ValueError):
        P.decode_ctrl_request(b'{"cmd":"set_config","v":1,"arg":{"target_fps":{"room1":15,"room2":15,"room3":15}}}')


# ---------------------------------------------- control replies (3.4)

def test_ctrl_replies_golden_bytes():
    lines = golden_lines("ctrl_replies_golden.jsonl")
    types = [P.PongReply, P.StatusReply, P.ConfigReply, P.ModeReply, P.RateLimitReply, P.CaptureReply]
    for cmd, line, cls in zip(CTRL_CMDS, lines, types):
        reply = P.decode_ctrl_reply(line, cmd)
        assert type(reply) is cls
        assert P.encode_ctrl_reply(reply) == line.encode(), cmd        # byte for byte
        again = P.decode_ctrl_reply(P.encode_ctrl_reply(reply), cmd)
        assert again == reply
    # the three error replies the design spells out, each decodable for its command
    errors = [("set_a_mode", "mode not allowed: event"), ("capture", "no frame"), ("ping", "unknown cmd")]
    for (cmd, text), line in zip(errors, lines[6:]):
        reply = P.decode_ctrl_reply(line, cmd)
        assert type(reply) is P.ErrorReply and reply.error == text
        assert P.encode_ctrl_reply(P.error_reply(text)) == line.encode()
    assert b'"v"' not in b"".join(l.encode() for l in lines)             # replies carry no v


def test_status_reply_fields():
    st = P.decode_ctrl_reply(golden_lines("ctrl_replies_golden.jsonl")[1], "status").status
    assert (st.running, st.session, st.uptime_s, st.cpu_pct) == (True, "9f2c1a7e", 123.4, 78.5)
    assert (st.a_mode, st.a_reachable, st.off_ab, st.off_ab_age_s) == ("cascade", True, -0.0123, 12.4)
    assert st.bpu.core_ratio == (0.31, 0.28) and st.bpu.restarts == 0
    assert list(st.rooms) == ["room1", "room2"]
    r1, r2 = st.rooms["room1"], st.rooms["room2"]
    assert (r1.producer, r1.fps, r1.dropped, r1.seq, r1.rx_kb_per_s) == ("bpu", 14.8, 3, 1234, 612.0)
    assert (r1.dropped_due, r1.frames, r1.frames_with_person) == (1, 148, 120)   # design.md 3.4 since 2026-12-23
    assert (r2.dropped_due, r2.frames, r2.frames_with_person) == (0, 150, 0)
    assert r1.a_last_frame_age_s == 0.03 and r1.ms_p95["total"] == 46.0
    assert set(r1.ms_p50) == set(r1.ms_p95) == {"dec", "pipe", "body", "post", "total"}   # same names as b_ms
    assert r2.a_last_frame_age_s is None                     # room2: key absent on the wire
    assert st.config == P.default_config() and type(st.config) is P.BConfig
    assert "a_last_frame_age_s" not in json.dumps(r2.to_json())
    assert json.loads(P.encode_ctrl_reply(P.StatusReply(status=st)))["rooms"]["room1"]["dropped_due"] == 1


def test_status_room_fields_of_an_older_bridge_are_null_not_an_error():
    """``dropped_due``, ``frames`` and ``frames_with_person`` joined the status
    reply on 2026-12-23.  A bridge that does not send them yet must still be
    decoded (the PC asks whatever B is running): the three read as null."""
    d = status_json()
    for room in d["rooms"].values():
        for key in ("dropped_due", "frames", "frames_with_person"):
            del room[key]
    st = P.decode_ctrl_reply(json.dumps(d), "status").status
    for room in ("room1", "room2"):
        r = st.rooms[room]
        assert (r.dropped_due, r.frames, r.frames_with_person) == (None, None, None) and r.extra == {}
    assert (st.rooms["room1"].dropped, st.rooms["room1"].fps, st.rooms["room2"].seq) == (3, 14.8, 1200)   # the rest is intact
    again = P.StatusReply(st).to_json()
    assert "dropped_due" not in again["rooms"]["room1"] and "frames" not in again["rooms"]["room2"]   # and it encodes to what it was
    assert again == d


def test_default_config_matches_the_design_table():
    cfg = P.default_config()
    assert cfg.producer == {"room1": "bpu", "room2": "bpu"} and cfg.objects is True
    assert (cfg.objects_every_s, cfg.thumbs, cfg.thumb_fps, cfg.thumb_w, cfg.max_persons) == (1.0, False, 1.0, 320, 6)
    assert (cfg.target_fps, cfg.gpu_frame_fps, cfg.frame_long_side) == ({"room1": 15.0, "room2": 15.0}, 5.0, 640)
    assert (cfg.crop_long_side, cfg.crop_pad_frac) == (320, 0.25)
    assert cfg.kps_conf_min == 0.40 == P.KPS_CONF_MIN_DEFAULT      # design.md 3.4 / 4.7: by posture agreement, since 2026-12-23
    assert list(cfg.to_json()) == ["producer", "objects", "objects_every_s", "thumbs", "thumb_fps", "thumb_w",
                                   "max_persons", "target_fps", "gpu_frame_fps", "frame_long_side",
                                   "crop_long_side", "crop_pad_frac", "kps_conf_min"]
    assert P.default_config() is not cfg


NULL_STAGES = {"dec": None, "pipe": None, "body": None, "post": None, "total": None}


def test_status_reply_with_null_stages_and_ages():
    """A room that has processed nothing reports null stages, not an empty object."""
    room1 = {"producer": "gpu_frame", "fps": 0.0, "dropped": 0, "seq": 0, "rx_kb_per_s": 0.0,
             "a_last_frame_age_s": None, "ms_p50": NULL_STAGES, "ms_p95": NULL_STAGES}
    room2 = {"producer": "bpu", "fps": 0.0, "dropped": 0, "seq": 0, "rx_kb_per_s": 0.0,
             "ms_p50": NULL_STAGES, "ms_p95": NULL_STAGES}
    d = {"ok": True, "running": False, "session": "00000000", "uptime_s": 0.0,
         "rooms": {"room1": room1, "room2": room2}, "cpu_pct": 0.0,
         "bpu": {"core_ratio": [None, None], "restarts": 2}, "a_mode": None, "a_reachable": False,
         "off_ab": None, "off_ab_age_s": None, "config": P.default_config().to_json()}
    st = P.decode_ctrl_reply(json.dumps(d), "status").status
    assert st.rooms["room1"].a_last_frame_age_s is None and st.a_mode is None and st.off_ab is None
    assert st.rooms["room2"].ms_p95 == NULL_STAGES
    assert st.bpu.core_ratio == (None, None) and st.bpu.restarts == 2
    assert P.StatusReply(st).to_json() == d


def test_status_needs_both_rooms_and_the_stage_keys():
    """ms_p50 / ms_p95 are "the same names, the same meaning" as b_ms (design.md
    3.4): the four stages and total are always there.  B runs one worker per
    room, so both rooms are always reported."""
    d = status_json()
    del d["rooms"]["room2"]
    with pytest.raises(ValueError, match="both rooms"):
        P.decode_ctrl_reply(json.dumps(d), "status")
    for stages in ({}, {"dec": 1.0}, {"dec": 1.0, "pipe": 1.0, "body": 1.0, "post": 1.0},
                   {"dec": 1.0, "pipe": 1.0, "body": 1.0, "post": 1.0, "ssd": 1.0}):
        d = status_json()
        d["rooms"]["room2"]["ms_p50"] = stages
        with pytest.raises(ValueError, match="missing stage"):
            P.decode_ctrl_reply(json.dumps(d), "status")
    d = status_json()
    del d["rooms"]["room1"]["ms_p95"]
    with pytest.raises(ValueError, match="missing key 'ms_p95'"):
        P.decode_ctrl_reply(json.dumps(d), "status")
    st = P.decode_ctrl_reply(json.dumps(status_json()), "status").status
    del st.rooms["room1"]
    with pytest.raises(ValueError, match="both rooms"):
        P.StatusReply(st)


def test_capture_reply_decodes_the_jpeg():
    reply = P.decode_ctrl_reply(golden_lines("ctrl_replies_golden.jsonl")[5], "capture")
    jpeg = reply.jpeg
    assert jpeg[:4] == b"\xff\xd8\xff\xe0" and base64.b64encode(jpeg).decode() == reply.jpeg_b64
    assert (reply.room, reply.w, reply.h, reply.t_cap) == ("room2", 96, 54, 1797864003.4912)
    assert P._jpeg_problem(jpeg) is None
    for jpeg in (JPEG, NOISY_JPEG):
        reply = P.CaptureReply("room1", 16, 9, None, base64.b64encode(jpeg).decode())
        assert reply.jpeg == jpeg
        assert P.decode_ctrl_reply(P.encode_ctrl_reply(reply), "capture") == reply


def test_capture_reply_refuses_a_cut_jpeg():
    for cut in (JPEG[:2], JPEG[:10], JPEG[:len(JPEG) // 2], JPEG[:-2], JPEG[:-1], b"", b"\xff\xd8", NOISY_JPEG[:-1]):
        b64 = base64.b64encode(cut).decode()
        with pytest.raises(ValueError, match="not a complete JPEG"):
            P.decode_ctrl_reply(json.dumps(dict(CAPTURE, jpeg_b64=b64)), "capture")
        with pytest.raises(ValueError, match="not a complete JPEG"):
            P.CaptureReply("room1", 16, 9, None, b64)


def test_ctrl_replies_keep_unknown_keys():
    cases = [("ping", 0, "t1"), ("status", 1, "ev"), ("set_config", 2, "echo"), ("set_a_mode", 3, "seq"),
             ("set_rate_limit", 4, "kbps"), ("capture", 5, "cam"), ("capture", 7, "hint")]
    lines = golden_lines("ctrl_replies_golden.jsonl")
    for cmd, i, key in cases:
        d = json.loads(lines[i])
        d[key] = {"nested": [1, None]}
        reply = P.decode_ctrl_reply(json.dumps(d, separators=(",", ":")), cmd)
        assert reply.extra == {key: {"nested": [1, None]}}, cmd
        assert json.loads(P.encode_ctrl_reply(reply)) == d
    d = status_json(cpu_pct=1.0)                                   # nested unknown keys too
    d["rooms"]["room2"]["temp_c"] = 41
    d["rooms"]["room1"]["ms_p50"]["align"] = 0.2
    d["bpu"]["freq_mhz"] = 1000
    d["config"]["future_key"] = 1
    st = P.decode_ctrl_reply(json.dumps(d), "status").status
    assert st.rooms["room2"].extra == {"temp_c": 41} and st.rooms["room1"].ms_p50["align"] == 0.2
    assert st.bpu.extra == {"freq_mhz": 1000} and st.config.extra == {"future_key": 1}
    assert json.loads(P.encode_ctrl_reply(P.StatusReply(st))) == d


def status_json(**over):
    d = json.loads(golden_lines("ctrl_replies_golden.jsonl")[1])
    for k, v in over.items():
        if v is DELETE:
            del d[k]
        else:
            d[k] = v
    return d


CAPTURE = json.loads(golden_lines("ctrl_replies_golden.jsonl")[5])
OK_REPLIES = {
    "ping": {"ok": True, "t_reply": 1.0},
    "status": status_json(),
    "set_config": {"ok": True, "config": P.default_config().to_json()},
    "set_a_mode": {"ok": True, "result": "ok", "mode": "cascade"},
    "set_rate_limit": {"ok": True, "result": "ok"},
    "capture": CAPTURE,
}
FULL_CONFIG = OK_REPLIES["set_config"]["config"]


def config_json(**over):
    d = dict(FULL_CONFIG, **over)
    for k in [k for k, v in over.items() if v is DELETE]:
        del d[k]
    return d


@pytest.mark.parametrize("cmd,d", [
    ("ping", {"ok": "true"}), ("ping", {"ok": 1}), ("ping", {"ok": DELETE}), ("ping", {"t_reply": "1.0"}),
    ("ping", {"t_reply": None}), ("ping", {"t_reply": DELETE}), ("ping", {"t_reply": True}),
    ("status", {"cpu_pct": 100.5}), ("status", {"cpu_pct": -1}), ("status", {"cpu_pct": "78.5"}),
    ("status", {"uptime_s": -1.0}), ("status", {"running": "yes"}), ("status", {"running": 1}),
    ("status", {"a_reachable": "true"}),
    ("status", {"session": "9f2c1a7"}), ("status", {"a_mode": "turbo"}), ("status", {"a_mode": 5}),
    ("status", {"off_ab": None}), ("status", {"off_ab_age_s": None}), ("status", {"off_ab_age_s": -1.0}),
    ("status", {"off_ab": "0.1"}),
    ("status", {"bpu": {"core_ratio": [0.5], "restarts": 0}}),
    ("status", {"bpu": {"core_ratio": [1.5, 0.2], "restarts": 0}}),
    ("status", {"bpu": {"core_ratio": [0.5, 0.5], "restarts": 1.0}}),
    ("status", {"bpu": {"core_ratio": [0.5, 0.5]}}), ("status", {"bpu": DELETE}),
    ("status", {"rooms": []}), ("status", {"rooms": {"room3": {}}}), ("status", {"rooms": DELETE}),
    ("status", {"rooms": {"room1": status_json()["rooms"]["room1"]}}),
    ("status", {"config": DELETE}),
    ("set_config", {"config": config_json(producer={"room1": "bpu"})}),         # a reply is complete
    ("set_config", {"config": config_json(producer={"room1": "bpu", "room2": "gpu_ref"})}),
    ("set_config", {"config": config_json(thumbs=None)}),
    ("set_config", {"config": config_json(target_fps={"room1": 15.0, "room2": 0})}),
    ("set_config", {"config": DELETE}),
    ("set_a_mode", {"mode": "turbo"}), ("set_a_mode", {"result": ""}), ("set_a_mode", {"result": DELETE}),
    ("set_a_mode", {"result": 1}),
    ("set_rate_limit", {"result": ""}), ("set_rate_limit", {"result": 1}),
    ("capture", {"jpeg_b64": "not basecode!!"}), ("capture", {"jpeg_b64": "AAAA"}), ("capture", {"jpeg_b64": ""}),
    ("capture", {"w": 0}), ("capture", {"w": "96"}), ("capture", {"room": "room3"}), ("capture", {"jpeg_b64": DELETE}),
], ids=lambda v: repr(v)[:60])
def test_ctrl_reply_validation(cmd, d):
    d = dict(OK_REPLIES[cmd], **d)
    for k in [k for k, v in d.items() if v is DELETE]:
        del d[k]
    assert json.loads(P.encode_ctrl_reply(P.decode_ctrl_reply(json.dumps(OK_REPLIES[cmd]), cmd))) == OK_REPLIES[cmd]
    with pytest.raises(ValueError) as e:
        P.decode_ctrl_reply(json.dumps(d), cmd)
    assert len(str(e.value)) < 300


@pytest.mark.parametrize("key,value", [
    ("producer", "gpu_ref"), ("producer", "bpuu"), ("fps", -1.0), ("fps", "14.8"), ("dropped", -1),
    ("dropped", 1.0), ("seq", 1.5), ("seq", -1), ("rx_kb_per_s", "1"), ("rx_kb_per_s", -0.5),
    ("ms_p50", "12.0"), ("ms_p50", {"dec": "1"}), ("ms_p50", {"dec": -1.0}), ("ms_p50", {}),
    ("ms_p95", None), ("rx_kb_per_s", DELETE), ("a_last_frame_age_s", -1.0), ("a_last_frame_age_s", "0.03"),
    ("dropped_due", -1), ("dropped_due", 1.5), ("dropped_due", 4), ("frames", 1.5), ("frames", -1),
    ("frames_with_person", "3"), ("frames_with_person", 149), ("dropped_due", "0"),
], ids=lambda v: repr(v)[:50])
def test_status_room_field_validation(key, value):
    """room1 of the golden reply: dropped 3, dropped_due 1, frames 148, frames_with_person
    120 -- so 4 due frames lost or 149 frames with a person are contradictions."""
    d = status_json()
    room = d["rooms"]["room1"]
    if value is DELETE:
        del room[key]
    else:
        room[key] = value
    with pytest.raises(ValueError):
        P.decode_ctrl_reply(json.dumps(d), "status")


def test_ctrl_reply_room_rules():
    d = status_json()
    del d["rooms"]["room1"]["a_last_frame_age_s"]                 # room1 must carry it (null or a number)
    with pytest.raises(ValueError, match="a_last_frame_age_s"):
        P.decode_ctrl_reply(json.dumps(d), "status")
    d = status_json()
    d["rooms"]["room2"]["a_last_frame_age_s"] = 0.5               # room2 must not
    with pytest.raises(ValueError, match="a_last_frame_age_s"):
        P.decode_ctrl_reply(json.dumps(d), "status")
    d = status_json()
    d["rooms"]["room2"]["ms_p95"] = {"dec": "12.0", "total": 46.0}
    with pytest.raises(ValueError, match="dec"):
        P.decode_ctrl_reply(json.dumps(d), "status")


def test_ctrl_reply_must_match_the_command():
    lines = golden_lines("ctrl_replies_golden.jsonl")
    with pytest.raises(ValueError, match="t_reply"):
        P.decode_ctrl_reply(lines[1], "ping")                     # a status reply is not a pong
    with pytest.raises(ValueError, match="missing key"):
        P.decode_ctrl_reply(lines[0], "status")
    with pytest.raises(ValueError, match="missing key"):
        P.decode_ctrl_reply(lines[3], "capture")
    with pytest.raises(ValueError, match="unknown cmd"):
        P.decode_ctrl_reply(lines[0], "reboot")
    for cmd in CTRL_CMDS:                                          # an error reply fits any command
        assert P.decode_ctrl_reply(lines[7], cmd).error == "no frame"
    with pytest.raises(ValueError):
        P.decode_ctrl_reply(b"", "status")
    with pytest.raises(ValueError):
        P.encode_ctrl_reply({"ok": True})


def test_ctrl_error_reply_wire_format():
    assert P.encode_ctrl_reply(P.error_reply("no frame")) == b'{"ok":false,"error":"no frame"}'
    assert P.decode_ctrl_reply(b'{"ok":false,"error":"mode not allowed: event"}', "set_a_mode").error == \
        "mode not allowed: event"
    for bad in (b'{"ok":false}', b'{"ok":false,"error":""}', b'{"ok":false,"error":5}'):
        with pytest.raises(ValueError):
            P.decode_ctrl_reply(bad, "status")
