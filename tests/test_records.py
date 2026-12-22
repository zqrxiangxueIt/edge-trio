"""pc.records: the B-to-PC clock offset (design 6), RecordConverter, and the
recording format of scripts/record_obs.py (design 3.6)."""

import json
import tempfile
from pathlib import Path

import pytest

import synth_obs as so
from common.protocol import decode_obs_message
from pc.activity.room import room_from_keys
from pc.records import (ClockConfig, ClockProbe, PingSample, RecordConverter, Recording,
                        clock_from_keys, clock_keys, decode_recording_line, encode_recording_line,
                        estimate_offset)


def sample(off, rtt, t0=1000.0):
    """A ping answered after `rtt` with B `off` seconds ahead of the PC."""
    t3 = t0 + rtt
    return PingSample(t0=t0, t3=t3, t_reply=t0 + rtt / 2.0 + off)


# ------------------------------------------------------------- estimate_offset

def test_keeps_the_fastest_sample_and_the_ntp_formula():
    est = estimate_offset([sample(0.30, 0.040), sample(0.50, 0.004), sample(0.10, 0.020)], 0.05)
    assert est.off_bp == pytest.approx(0.50)          # t_reply - (t0 + t3) / 2 of the fastest
    assert est.rtt_s == pytest.approx(0.004)
    assert (est.n_used, est.n_sent) == (3, 3)


def test_samples_slower_than_rtt_max_are_dropped():
    est = estimate_offset([sample(0.30, 0.060), sample(0.50, 0.070), sample(0.10, 0.020)], 0.05)
    assert est.off_bp == pytest.approx(0.10) and (est.n_used, est.n_sent) == (1, 3)


def test_no_sample_left_is_no_estimate_not_zero():
    assert estimate_offset([sample(0.30, 0.060)], 0.05) is None
    assert estimate_offset([], 0.05) is None


def test_the_sign_is_t_b_minus_t_pc():
    """off_bp = t_B - t_PC (design 6): a B that is 0.5 s ahead gives +0.5, and
    to_pc brings a B time back onto the PC's clock."""
    probe = ClockProbe()
    probe.apply(estimate_offset([sample(0.5, 0.002)], 0.05), now=0.0)
    assert probe.off_bp == pytest.approx(0.5)
    assert probe.to_pc(1797864003.5) == pytest.approx(1797864003.0)
    behind = ClockProbe()
    behind.apply(estimate_offset([sample(-0.8, 0.002)], 0.05), now=0.0)
    assert behind.to_pc(100.0) == pytest.approx(100.8)


# --------------------------------------------------------------- ClockProbe

def test_an_unmeasured_offset_is_none_and_never_zero():
    probe = ClockProbe()
    assert probe.off_bp is None and probe.to_pc(1000.0) is None
    assert probe.age_s(10.0) is None
    assert probe.due(0.0)                                   # nothing measured yet: a probe at once
    assert probe.apply(None, now=5.0) is False              # it failed: still no offset ...
    assert probe.off_bp is None
    assert not probe.due(5.0 + 4.0) and probe.due(5.0 + 5.0)  # ... and clock.retry_s before the next try


def test_the_first_estimate_is_adopted_and_the_next_probe_is_scheduled():
    probe = ClockProbe()
    assert probe.apply(estimate_offset([sample(0.25, 0.003)], 0.05), now=100.0) is True
    assert probe.off_bp == pytest.approx(0.25) and probe.rtt_s == pytest.approx(0.003)
    assert not probe.due(100.0 + 59.0) and probe.due(100.0 + 60.0)     # clock.probe_every_s
    assert probe.age_s(112.5) == pytest.approx(12.5)
    assert probe.probes == 1 and probe.failures == 0


def test_a_new_value_within_update_step_does_not_replace_the_old_one():
    """design 6: a difference below clock.update_step_s (0.020 s) keeps the old
    value, so t_cap does not jump between records; a larger one replaces it."""
    probe = ClockProbe()
    probe.apply(estimate_offset([sample(0.100, 0.003)], 0.05), now=0.0)
    assert probe.apply(estimate_offset([sample(0.115, 0.003)], 0.05), now=60.0) is False
    assert probe.off_bp == pytest.approx(0.100)
    assert probe.apply(estimate_offset([sample(0.130, 0.003)], 0.05), now=120.0) is True
    assert probe.off_bp == pytest.approx(0.130)
    assert probe.measured_at == 120.0                     # every good probe confirms the value


def test_a_failed_probe_keeps_the_offset_and_retries_soon():
    probe = ClockProbe()
    probe.apply(estimate_offset([sample(0.100, 0.003)], 0.05), now=0.0)
    assert probe.apply(None, now=60.0) is False
    assert probe.off_bp == pytest.approx(0.100)
    assert not probe.due(60.0 + 4.0) and probe.due(60.0 + 5.0)          # clock.retry_s, not 60 s
    assert probe.failures == 1 and probe.probes == 2


def test_clock_keys_are_the_designs_and_round_trip():
    keys = clock_keys()
    assert keys["clock.probe_every_s"] == 60.0 and keys["clock.rtt_max_s"] == 0.05
    assert keys["clock.update_step_s"] == 0.020 and keys["clock.max_dt_s"] == 2.0
    assert keys["clock.pings"] == 10                       # "send 10 pings" (design 6)
    cfg = clock_from_keys({"clock.probe_every_s": 7, "clock.rtt_max_s": 0.1, "sit.min_s": 5})
    assert cfg == ClockConfig(probe_every_s=7.0, rtt_max_s=0.1)
    assert clock_from_keys(keys) == ClockConfig()


def test_max_dt_is_one_key_for_the_clock_and_the_rooms():
    """clock.max_dt_s feeds both the converter and RoomState (design 6)."""
    cfg = room_from_keys(clock_keys(ClockConfig(max_dt_s=3.5)))
    assert cfg.max_dt_s == 3.5 == clock_from_keys(clock_keys(ClockConfig(max_dt_s=3.5))).max_dt_s


@pytest.mark.parametrize("kw", [{"pings": 0}, {"probe_every_s": 0}, {"rtt_max_s": -1}, {"pings": 2.5}])
def test_bad_clock_config_raises(kw):
    with pytest.raises(ValueError):
        ClockConfig(**kw)


# ---------------------------------------------------------- RecordConverter

def converter(off=0.0, **kw):
    return RecordConverter(ClockProbe(ClockConfig(**kw), offset=off))


def test_t_cap_is_moved_to_the_pc_clock():
    rec = converter(off=0.5).convert(so.make_obs("room2", 1, 1000.0, [so.STAND]), rx=5.0, wall=1000.04)
    assert rec.t == pytest.approx(999.5) and rec.unclocked is False
    assert rec.t_cap == 1000.0 and rec.rx == 5.0 and rec.rx_wall == 1000.04


def test_a_null_t_cap_is_the_receive_time_and_the_record_says_so():
    """room1 without off_ab: t_cap is null; the PC uses the receive time and
    marks the timeline "not synchronised" (design 6)."""
    rec = converter(off=0.5).convert(so.make_obs("room1", 1, None, [so.STAND], a_seq=5, t_base=2000.46), rx=7.0, wall=2000.5)
    assert rec.t == 2000.5 and rec.t_cap is None and rec.unclocked is True


def test_without_a_measured_offset_every_record_runs_on_the_receive_clock():
    rec = RecordConverter().convert(so.make_obs("room2", 1, 1000.0, [so.STAND]), rx=7.0, wall=2000.5)
    assert rec.t == 2000.5 and rec.unclocked is True        # never t_cap - 0


def test_an_offset_measured_mid_stream_applies_from_the_next_record():
    conv = RecordConverter()
    a = conv.convert(so.make_obs("room2", 1, 1000.0, [so.STAND]), rx=1.0, wall=1000.04)
    assert a.unclocked
    conv.clock.apply(estimate_offset([sample(0.30, 0.003)], 0.05), now=0.0)
    b = conv.convert(so.make_obs("room2", 2, 1000.1, [so.STAND]), rx=1.1, wall=1000.14)
    assert b.t == pytest.approx(999.8) and b.unclocked is False
    assert b.dt == 0.0                                    # the clock moved: nothing counted for the step


def test_dt_is_zero_first_then_the_interval_then_clamped():
    conv = converter()
    r1 = conv.convert(so.make_obs("room2", 1, 1000.0, []), rx=0.0, wall=1000.0)
    assert r1.dt == 0.0
    r2 = conv.convert(so.make_obs("room2", 2, 1000.5, []), rx=0.5, wall=1000.5)
    assert r2.dt == pytest.approx(0.5)
    r3 = conv.convert(so.make_obs("room2", 3, 1010.0, []), rx=10.0, wall=1010.0)
    assert r3.dt == 2.0                                   # clock.max_dt_s
    r4 = conv.convert(so.make_obs("room2", 4, 1005.0, []), rx=10.1, wall=1005.0)
    assert r4.dt == 0.0                                   # a clock that went backwards


def test_dt_is_per_room():
    conv = converter()
    conv.convert(so.make_obs("room1", 1, 1000.0, [], a_seq=1), rx=0.0, wall=1000.0)
    assert conv.convert(so.make_obs("room2", 1, 1000.2, []), rx=0.2, wall=1000.2).dt == 0.0
    assert conv.convert(so.make_obs("room1", 2, 1000.4, [], a_seq=2), rx=0.4, wall=1000.4).dt == pytest.approx(0.4)
    assert conv.convert(so.make_obs("room2", 2, 1000.8, []), rx=0.8, wall=1000.8).dt == pytest.approx(0.6)


def test_a_session_change_clears_the_previous_t_and_says_so():
    """design 6: B restarted -- the previous t_cap goes, so the next record of
    every room starts at dt = 0 however large the gap."""
    conv = converter()
    first = conv.convert(so.make_obs("room2", 1, 1000.0, [], session=so.SESSION), rx=0.0, wall=1000.0)
    assert first.new_session is True and first.previous_session is None
    again = conv.convert(so.make_obs("room2", 2, 1000.1, [], session=so.SESSION), rx=0.1, wall=1000.1)
    assert again.new_session is False and again.dt == pytest.approx(0.1)
    conv.convert(so.make_obs("room1", 1, 1000.2, [], session=so.SESSION, a_seq=1), rx=0.2, wall=1000.2)
    new = conv.convert(so.make_obs("room1", 2, 1005.0, [], session=so.SESSION_2, a_seq=2), rx=5.0, wall=1005.0)
    assert new.new_session is True and new.previous_session == so.SESSION and new.dt == 0.0
    other = conv.convert(so.make_obs("room2", 3, 1005.2, [], session=so.SESSION_2), rx=5.2, wall=1005.2)
    assert other.new_session is False and other.dt == 0.0       # room2's first of the new session too
    assert conv.convert(so.make_obs("room2", 4, 1005.4, [], session=so.SESSION_2), rx=5.4, wall=1005.4).dt == pytest.approx(0.2)
    assert conv.session == so.SESSION_2
    conv.reset()
    assert conv.session is None and conv.convert(so.make_obs("room2", 4, 1005.3, []), rx=5.3, wall=1005.3).dt == 0.0


def test_persons_without_keypoints_get_17_invisible_ones():
    """design 4.6: a consumer that bypasses gpu_producer must not crash."""
    rec = converter().convert(so.make_obs("room2", 1, 1000.0, [so.STAND, None]), rx=0.0, wall=1000.0)
    with_kps, without = rec.persons
    assert with_kps.had_kps and len(with_kps.kps) == 17 and with_kps.kps == so.wire_kps(so.STAND)
    assert without.had_kps is False and without.kps == ((-1.0, -1.0, 0.0),) * 17
    assert without.box == (240.0, 100.0, 300.0, 400.0) and without.score == 0.9   # the second placeholder
    assert rec.persons[0].id == 1 and rec.persons[1].id == 2


def test_the_records_fields_are_carried():
    obs = so.make_obs("room1", 7, 1000.0, [], a_seq=1180, a_mode="cascade", a_gate=True)
    rec = converter().convert(obs, rx=0.0, wall=1000.0)
    assert (rec.session, rec.room, rec.seq, rec.a_seq, rec.a_mode, rec.a_gate) == (so.SESSION, "room1", 7, 1180, "cascade", True)
    assert rec.w == 960 and rec.h == 540 and rec.producer == "bpu" and rec.b_ms["total"] == 35.0
    assert rec.t_proc == pytest.approx(1000.035) and rec.obs is obs and rec.persons == ()


def test_bad_input_raises():
    conv = converter()
    with pytest.raises(ValueError):
        conv.convert({"not": "a record"}, rx=0.0, wall=0.0)
    with pytest.raises(ValueError):
        conv.convert(so.make_obs("room2", 1, 1000.0, []), rx=float("nan"), wall=0.0)
    with pytest.raises(ValueError):
        RecordConverter(max_dt_s=0.0)


# --------------------------------------------------------- recording format

def test_recording_line_round_trips():
    parts = [b'{"v":1,"session":"9f2c1a7e"}', b"\x00\xffjpeg"]
    topic, got, rx = decode_recording_line(encode_recording_line("obs", 1797864003.5, parts))
    assert topic == b"obs" and got == [b"obs"] + parts and rx == 1797864003.5


def test_reader_takes_the_parts_with_the_topic_included():
    """A recorder may list the topic part among the parts; both spellings read the same."""
    parts = [b"obs", b"{}"]
    line = json.dumps({"topic": "obs", "rx": 1.5, "parts": ["b2Jz", "e30="]})   # base64 of b"obs", b"{}"
    assert decode_recording_line(line)[1] == parts
    line = json.dumps({"topic": "obs", "rx": 1.5, "parts": ["e30="]})
    assert decode_recording_line(line)[1] == parts


def test_reader_takes_other_spellings_and_an_array():
    parts = [b"obs", b"{}"]
    for line in (
        '{"name":"obs","t_rx":2.0,"frames":["e30="]}',
        '{"topic":"obs","recv":2.0,"payloads":["e30="]}',
        '{"topic":"obs","received_at":2.0,"blob":["e30="]}',     # one unlabelled list: that is the parts
        '["obs", 2.0, ["e30="]]',
        '{"rx":2.0,"parts":["b2Jz","e30="]}',                   # no topic key: the first part is it
    ):
        topic, got, rx = decode_recording_line(line)
        assert (topic, got, rx) == (b"obs", parts, 2.0), line


@pytest.mark.parametrize("line", [
    "not json", "42", '{"topic":"obs","parts":["e30="]}',           # no receive time
    '{"topic":"obs","rx":1.0}',                                     # no parts
    '{"topic":"obs","rx":1.0,"parts":["not base64!"]}',
    '{"topic":"obs","rx":1.0,"a":["e30="],"b":["e30="]}',           # two lists: cannot tell
    '{"topic":"obs","rx":NaN,"parts":["e30="]}',
])
def test_reader_rejects_what_is_not_a_recording_line(line):
    with pytest.raises(ValueError):
        decode_recording_line(line)


def write_lines(path, lines):
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def two_room_lines():
    r1 = so.encode_obs_message(so.make_obs("room1", 1, 1000.0, [so.STAND], a_seq=10))
    r2 = so.encode_obs_message(so.make_obs("room1", 3, 1000.2, [], a_seq=12))     # seq 2 lost
    r3 = so.encode_obs_message(so.make_obs("room1", 4, None, [], a_seq=13, t_base=1000.22))   # no t_cap
    r4 = so.encode_obs_message(so.make_obs("room2", 1, 1000.1, []))
    return [encode_recording_line("obs", 1000.26, r3[1:]), encode_recording_line("obs", 1000.04, r1[1:]),
            encode_recording_line("obs", 1000.14, r4[1:]), encode_recording_line("obs", 1000.24, r2[1:])]


def test_recording_reads_sorted_by_receive_time_and_describes_itself():
    with tempfile.TemporaryDirectory() as d:
        path = write_lines(Path(d) / "rec.jsonl", two_room_lines())
        rec = Recording(path)
        assert decode_obs_message(rec.messages[0][0]).room == "room1"
        assert [decode_obs_message(m[0]).seq for m in rec.messages] == [1, 1, 3, 4]
        assert rec.duration_s == pytest.approx(0.22) and rec.bad_lines == 0 and len(rec) == 4
        info = rec.describe()
        assert info["topics"] == {"obs": 4} and info["sessions"] == {so.SESSION: 4}
        r1 = info["rooms"]["room1"]
        assert (r1["records"], r1["empty"], r1["no_t_cap"], r1["seq_gaps"], r1["a_seq_gaps"]) == (3, 2, 1, 1, 1)
        assert r1["persons_max"] == 1 and r1["rate_per_s"] is not None
        assert info["rooms"]["room2"]["records"] == 1


def test_a_bad_line_is_counted_or_raised():
    lines = two_room_lines()
    lines.insert(2, "{oops")
    with tempfile.TemporaryDirectory() as d:
        path = write_lines(Path(d) / "rec.jsonl", lines)
        rec = Recording(path)
        assert len(rec) == 4 and rec.bad_lines == 1 and rec.bad_examples and "line 3" in rec.bad_examples[0]
        with pytest.raises(ValueError, match="rec.jsonl:3"):
            Recording(path, strict=True)
