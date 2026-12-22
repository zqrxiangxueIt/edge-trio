"""HistoryStore (SQLite): the sessions, events and segments tables of design 5.5."""

import sqlite3
import tempfile
import threading
from pathlib import Path

import pytest

from pc.history import HistoryStore

DESIGN_COLUMNS = {
    "sessions": ["id", "started_at", "ended_at", "session_b", "note"],
    "events": ["id", "session_id", "t_start", "t_end", "type", "room", "person_id", "confidence", "data"],
    "segments": ["id", "session_id", "room", "person_id", "t_start", "t_end", "posture", "motion", "location"],
}

OLD_SCHEMA = """
CREATE TABLE sessions (id INTEGER PRIMARY KEY AUTOINCREMENT, ts_start TEXT NOT NULL, ts_end TEXT,
  exercise TEXT NOT NULL DEFAULT 'curl', sets_planned INT, reps_per_set INT, rest_sec REAL);
CREATE TABLE reps (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id INT NOT NULL REFERENCES sessions(id),
  idx INT, side TEXT, full INT, min_angle REAL, t_rel REAL, t_con REAL, t_ecc REAL);
"""


@pytest.fixture()
def store():
    # tempfile instead of pytest tmp_path: the default basetemp is not writable on this machine
    with tempfile.TemporaryDirectory() as d:
        s = HistoryStore(str(Path(d) / "test.db"))
        yield s
        s.close()


def columns(store, table):
    with store._lock:
        return [r["name"] for r in store._db.execute(f"PRAGMA table_info({table})")]


def test_the_tables_have_the_designs_columns(store):
    for table, cols in DESIGN_COLUMNS.items():
        assert columns(store, table) == cols


def test_the_previous_versions_tables_are_replaced_not_migrated():
    """design 5.5: the training log (sessions with ts_start, a reps table) is
    dropped when the store opens; no data is carried over."""
    with tempfile.TemporaryDirectory() as d:
        path = str(Path(d) / "old.db")
        old = sqlite3.connect(path)
        old.executescript(OLD_SCHEMA)
        old.execute("INSERT INTO sessions (ts_start, exercise) VALUES ('2026-01-01 00:00:00', 'curl')")
        old.execute("INSERT INTO reps (session_id, idx, side) VALUES (1, 1, 'left')")
        old.commit()
        old.close()
        s = HistoryStore(path)
        try:
            assert sorted(s.replaced) == ["reps", "sessions"]
            for table, cols in DESIGN_COLUMNS.items():
                assert columns(s, table) == cols
            assert s.sessions() == [] and s.events(1) == []
            assert s._db.execute("SELECT 1 FROM sqlite_master WHERE name='reps'").fetchone() is None
            s.close()
            again = HistoryStore(path)                  # opening again replaces nothing
            assert again.replaced == []
            again.close()
        finally:
            s.close()


def test_a_session_with_events_and_segments_round_trips(store):
    sid = store.open_session("9f2c1a7e", 1797864000.5, note="demo")
    segs = [
        {"room": "room1", "person_id": 1, "t_start": 1797864001.0, "t_end": 1797864011.0,
         "posture": "standing", "motion": "still", "location": "other"},
        {"room": "room1", "person_id": 1, "t_start": 1797864011.0, "t_end": 1797864071.0,
         "posture": "sitting", "motion": "still", "location": "other"},
    ]
    assert store.add_segments(sid, segs) == 2
    (eid,) = store.add_events(sid, [{"type": "prolonged_sit", "room": "room1", "person_id": 1,
                                     "t_start": 1797864011.0, "t_end": None, "confidence": 0.9,
                                     "data": {"location": "other", "sit_s": 60.0}}])
    store.end_event(eid, 1797864075.0)                  # the person stood up later
    store.end_session(sid, 1797864100.0)

    (s,) = store.sessions()
    assert (s["id"], s["session_b"], s["started_at"], s["ended_at"], s["note"]) == \
        (sid, "9f2c1a7e", 1797864000.5, 1797864100.0, "demo")
    (e,) = store.events(sid)
    assert (e["type"], e["room"], e["person_id"], e["t_start"], e["t_end"], e["confidence"]) == \
        ("prolonged_sit", "room1", 1, 1797864011.0, 1797864075.0, 0.9)
    assert e["data"] == {"location": "other", "sit_s": 60.0}       # JSON, decoded again
    rows = store.segments(sid)
    assert [(r["posture"], r["t_start"], r["t_end"]) for r in rows] == \
        [("standing", 1797864001.0, 1797864011.0), ("sitting", 1797864011.0, 1797864071.0)]
    assert store.segments(sid, room="room2") == []


def test_an_event_still_going_on_keeps_a_null_t_end(store):
    sid = store.open_session("9f2c1a7e", 1000.0)
    (eid,) = store.add_events(sid, [{"type": "prolonged_sit", "room": "room2", "person_id": 3,
                                     "t_start": 1000.0, "t_end": None, "confidence": 0.8, "data": {}}])
    assert store.events(sid)[0]["t_end"] is None              # "an event still going on has none"
    store.end_event(eid, 1060.0)
    assert store.events(sid)[0]["t_end"] == 1060.0


def test_usage_comes_from_the_segments(store):
    sid = store.open_session("9f2c1a7e", 0.0)
    store.add_segments(sid, [
        {"room": "room1", "person_id": 1, "t_start": 0.0, "t_end": 30.0, "posture": "standing", "motion": "still", "location": "other"},
        {"room": "room1", "person_id": 1, "t_start": 30.0, "t_end": 90.0, "posture": "sitting", "motion": "still", "location": "other"},
        {"room": "room2", "person_id": 1, "t_start": 90.0, "t_end": 100.0, "posture": "lying", "motion": "still", "location": "other"},
        {"room": "room2", "person_id": 1, "t_start": 100.0, "t_end": 105.0, "posture": "unknown", "motion": "unknown", "location": "other"},
    ])
    u = store.usage(sid)
    assert u["sit_s"] == 60.0 and u["stand_s"] == 30.0 and u["other_s"] == 10.0 and u["unknown_s"] == 5.0
    assert u["dwell_s"] == {"room1": 90.0, "room2": 15.0}


def test_sessions_are_newest_first_and_scoped(store):
    a = store.open_session("aaaaaaaa", 1.0)
    store.end_session(a, 2.0)
    b = store.open_session("bbbbbbbb", 3.0)
    store.add_events(b, [{"type": "inactivity", "room": "room1", "person_id": None, "t_start": 3.0,
                          "t_end": 4.0, "confidence": 0.5, "data": None}])
    assert [s["session_b"] for s in store.sessions()] == ["bbbbbbbb", "aaaaaaaa"]
    assert store.sessions(1)[0]["id"] == b
    assert store.events(a) == [] and len(store.events(b)) == 1
    assert store.events(b)[0]["person_id"] is None and store.events(b)[0]["data"] is None


def test_an_unknown_event_type_is_refused(store):
    sid = store.open_session("9f2c1a7e", 1.0)
    with pytest.raises(ValueError):
        store.add_events(sid, [{"type": "snoring", "room": "room1", "t_start": 0.0}])


def test_writes_from_several_threads_are_serialised(store):
    sid = store.open_session("9f2c1a7e", 0.0)
    errors = []

    def worker(k):
        try:
            for i in range(40):
                store.add_segments(sid, [{"room": "room1", "person_id": k, "t_start": float(i), "t_end": float(i + 1),
                                          "posture": "sitting", "motion": "still", "location": "other"}])
                store.events(sid)
        except Exception as e:              # sqlite3 without a lock: "cannot start a transaction"
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == [] and len(store.segments(sid)) == 8 * 40


def test_the_store_file_is_created_under_a_new_directory():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "a" / "b" / "history.db"
        s = HistoryStore(path)
        s.close()
        assert path.exists()
