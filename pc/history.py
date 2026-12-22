"""History (SQLite): the timeline in the database -- sessions, events, segments.

docs/design.md 5.5.  Times are PC-clock Unix seconds (float).  The tables:

  sessions  id, started_at, ended_at, session_b, note        one row per B session
  events    id, session_id, t_start, t_end, type, room, person_id, confidence, data
  segments  id, session_id, room, person_id, t_start, t_end, posture, motion, location

The dashboard's timeline, event stream and history views read these three
tables (nothing else is stored twice).  ``pc.pipeline`` writes them when a
session ends (B restarted, or the pipeline stopped), and partly before that
every ``history.flush_s`` so a crash costs at most that much.

An event is an interval: ``t_start`` when the underlying state began, ``t_end``
when it ended, NULL while it is still going on (``end_event`` fills it in
later).  ``data`` is JSON (a room change: {"from": ..., "to": ...}).

The previous version's tables (a training log with the same name ``sessions``
and a ``reps`` table) are replaced, not migrated (design 5.5): a table whose
columns are not the design's is dropped when the store opens.

Thread-safe (one lock, check_same_thread=False): the pipeline thread writes,
the FastAPI thread reads.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

from pc.timeline import USAGE_KEYS, bucket_of

EVENT_TYPES = ("fall", "prolonged_sit", "inactivity", "room_change")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  started_at REAL NOT NULL,
  ended_at REAL,
  session_b TEXT NOT NULL,
  note TEXT
);
CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id INTEGER NOT NULL REFERENCES sessions(id),
  t_start REAL,
  t_end REAL,
  type TEXT NOT NULL,
  room TEXT NOT NULL,
  person_id INTEGER,
  confidence REAL,
  data TEXT
);
CREATE TABLE IF NOT EXISTS segments (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id INTEGER NOT NULL REFERENCES sessions(id),
  room TEXT NOT NULL,
  person_id INTEGER,
  t_start REAL NOT NULL,
  t_end REAL NOT NULL,
  posture TEXT NOT NULL,
  motion TEXT NOT NULL,
  location TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_events_session ON events(session_id);
CREATE INDEX IF NOT EXISTS ix_segments_session ON segments(session_id);
CREATE INDEX IF NOT EXISTS ix_segments_room_time ON segments(session_id, room, t_start);
"""

# table -> the design's columns, in order: a table with other columns is the old one
_COLUMNS = {
    "sessions": ["id", "started_at", "ended_at", "session_b", "note"],
    "events": ["id", "session_id", "t_start", "t_end", "type", "room", "person_id", "confidence", "data"],
    "segments": ["id", "session_id", "room", "person_id", "t_start", "t_end", "posture", "motion", "location"],
}
_OLD_TABLES = ("reps",)          # the previous version's rep table: nothing to migrate from it


class HistoryStore:
    def __init__(self, db_path: str | Path = "data/history.db") -> None:
        db_path = Path(db_path)
        if db_path.parent and not db_path.parent.exists():
            db_path.parent.mkdir(parents=True, exist_ok=True)
        self.path = str(db_path)
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        self.replaced: list[str] = []      # tables that were not the design's and were dropped
        with self._lock:
            self._ensure_schema()

    def _ensure_schema(self) -> None:
        for table, cols in _COLUMNS.items():
            have = [r["name"] for r in self._db.execute(f"PRAGMA table_info({table})")]
            if have and have != cols:
                self._db.execute(f"DROP TABLE {table}")
                self.replaced.append(table)
        for table in _OLD_TABLES:
            if self._db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
                self._db.execute(f"DROP TABLE {table}")
                self.replaced.append(table)
        self._db.executescript(_SCHEMA)
        self._db.commit()

    def close(self) -> None:
        """Close the DB handle (Windows cannot delete an open db file)."""
        with self._lock:
            self._db.close()

    # ------------------------------------------------------------ sessions --

    def open_session(self, session_b: str, started_at: float, note: str | None = None) -> int:
        """A new B session begins: the row the events and segments will point to."""
        with self._lock:
            cur = self._db.execute("INSERT INTO sessions (started_at, session_b, note) VALUES (?,?,?)",
                                   (float(started_at), str(session_b), note))
            self._db.commit()
            return int(cur.lastrowid)

    def end_session(self, session_id: int, ended_at: float | None) -> None:
        with self._lock:
            self._db.execute("UPDATE sessions SET ended_at=? WHERE id=?", (ended_at, int(session_id)))
            self._db.commit()

    # -------------------------------------------------------------- events --

    def add_events(self, session_id: int, events: list[dict]) -> list[int]:
        """Insert events: dicts with type, room, person_id, t_start, t_end
        (None while going on), confidence, data (any JSON value).  Returns their ids."""
        ids = []
        with self._lock:
            for e in events:
                if e["type"] not in EVENT_TYPES:
                    raise ValueError(f"unknown event type {e['type']!r}, expected one of {EVENT_TYPES}")
                cur = self._db.execute(
                    "INSERT INTO events (session_id, t_start, t_end, type, room, person_id, confidence, data) "
                    "VALUES (?,?,?,?,?,?,?,?)",
                    (int(session_id), e.get("t_start"), e.get("t_end"), e["type"], e["room"],
                     e.get("person_id"), e.get("confidence"),
                     None if e.get("data") is None else json.dumps(e["data"], separators=(",", ":"))))
                ids.append(int(cur.lastrowid))
            if ids:
                self._db.commit()
        return ids

    def end_event(self, event_id: int, t_end: float | None) -> None:
        """The event is over (a still-open event with no observed end gets the
        session's end)."""
        with self._lock:
            self._db.execute("UPDATE events SET t_end=? WHERE id=?", (t_end, int(event_id)))
            self._db.commit()

    # ------------------------------------------------------------ segments --

    def add_segments(self, session_id: int, rows: list[dict]) -> int:
        """Insert closed segments (``timeline.Segment.row()``); returns how many."""
        with self._lock:
            cur = self._db.executemany(
                "INSERT INTO segments (session_id, room, person_id, t_start, t_end, posture, motion, location) "
                "VALUES (?,?,?,?,?,?,?,?)",
                [(int(session_id), r["room"], r["person_id"], r["t_start"], r["t_end"], r["posture"],
                  r["motion"], r["location"]) for r in rows])
            self._db.commit()
            return cur.rowcount if cur.rowcount is not None else len(rows)

    # ------------------------------------------------------------- queries --

    def sessions(self, limit: int = 20) -> list[dict]:
        """The latest sessions, newest first."""
        with self._lock:
            rows = self._db.execute("SELECT * FROM sessions ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
        return [dict(r) for r in rows]

    def events(self, session_id: int) -> list[dict]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM events WHERE session_id=? ORDER BY id", (int(session_id),)).fetchall()
        return self._dicts(rows)

    def segments(self, session_id: int, room: str | None = None) -> list[dict]:
        sql = "SELECT * FROM segments WHERE session_id=?"
        args: list = [int(session_id)]
        if room is not None:
            sql += " AND room=?"
            args.append(room)
        sql += " ORDER BY t_start, id"
        with self._lock:
            rows = self._db.execute(sql, args).fetchall()
        return [dict(r) for r in rows]

    def usage(self, session_id: int) -> dict:
        """Time usage of a stored session from its segments: seconds per
        posture bucket and per room.  Computed from t_end - t_start, so it is
        the unclamped span; the live figure (timeline.stats) counts clamped dt
        and can be a little smaller."""
        with self._lock:
            rows = self._db.execute("SELECT room, posture, SUM(t_end - t_start) AS s FROM segments "
                                    "WHERE session_id=? GROUP BY room, posture", (int(session_id),)).fetchall()
        usage = {k: 0.0 for k in USAGE_KEYS}
        dwell: dict[str, float] = {}
        for r in rows:
            s = float(r["s"] or 0.0)
            usage[bucket_of(r["posture"])] += s
            dwell[r["room"]] = dwell.get(r["room"], 0.0) + s
        usage["dwell_s"] = dwell
        return usage

    @staticmethod
    def _dicts(rows) -> list[dict]:
        out = []
        for r in rows:
            d = dict(r)
            if d.get("data") is not None:
                try:
                    d["data"] = json.loads(d["data"])
                except ValueError:
                    pass                  # stored by someone else: keep the text
            out.append(d)
        return out
