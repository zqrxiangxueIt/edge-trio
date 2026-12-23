"""The session's timeline: segments of constant state, and the time spent in each.

docs/design.md 5.1 (``pc/timeline.py``) and 5.5 (the ``segments`` table).  A
segment is one person in one room while their three labels -- posture,
motion, location -- stay the same.  Fed the snapshot ``RoomState.update``
returns, once per record; it keeps the open segments and the closed ones.

Time is counted on the room's ``dt`` (``RoomSnapshot.dt``: the record interval
clamped to ``clock.max_dt_s``, 0 across an unknown interval), never on wall
clock spans, so a dropped record or an outage cannot inflate a duration
(design 6).  Each interval belongs to the state seen at the *previous*
record -- that is what was observed to hold during it -- so a label change
at record t ends the old segment at t and starts the new one there.

* A missed-detection hold carries the last labels on: the segment goes on,
  and its time is booked as it comes (design 3.2: the hold is "still
  there", the timers must not notice).
* Time that was only ever held is given back when the person turns out to be
  gone.  A hold that ends with the person seen again is real time and stays;
  a hold that ends with the room deciding "nobody" (``empty``), with the room
  going unknown, with a new B session or with the end of the session was
  never confirmed by a sighting: the segment then ends at the person's LAST
  SIGHTING and the seconds booked since then come out of the segment, the
  usage and the dwell (2026-12-23; they used to stay in, about ``person.lost_s``
  per departure, shown as a person who was not there).  The live figures
  therefore drop back by up to ``person.lost_s`` at that moment.
* When the room goes unknown the open segments end where they stand
  (``close_room``, called by the pipeline): a gap is not one segment, and the
  time in it counts for nothing (design 5.3).  A later record starts new ones.
* A new B session clears everything (``reset``): "all timers" (design 6) and
  the segments too -- the pipeline files the old session's segments in the
  history first, then resets.

``stats()`` is what the dashboard shows as time usage: seconds sitting,
standing, in any other known posture (squat or bend, lying), with an unknown
posture (paused time, reported apart because it counts for nothing, design
5.3), and how long each room had somebody in it.
"""

from __future__ import annotations

from dataclasses import dataclass

from pc.activity.posture import SITTING, STANDING, UNKNOWN
from pc.activity.room import UNKNOWN as ROOM_UNKNOWN, RoomSnapshot

USAGE_KEYS = ("sit_s", "stand_s", "other_s", "unknown_s")
_BUCKET = {SITTING: "sit_s", STANDING: "stand_s", UNKNOWN: "unknown_s"}


@dataclass
class Segment:
    """One person, one room, constant labels.  ``duration`` is the counted
    seconds (the sum of the clamped dt), which is at most ``t_end - t_start``
    -- shorter when records were dropped or clamped in between.

    ``last_seen_t`` is the timeline t of the latest record that showed the
    person and ``held_s`` the seconds booked since then without a sighting;
    both are bookkeeping for the give-back above, not stored (``row()``)."""

    room: str
    person_id: int
    t_start: float
    t_end: float
    posture: str
    motion: str
    location: str
    duration: float = 0.0
    last_seen_t: float = 0.0
    held_s: float = 0.0

    @property
    def labels(self) -> tuple:
        return self.posture, self.motion, self.location

    def row(self) -> dict:
        """The ``segments`` table row (design 5.5); ``duration`` is not stored."""
        return {"room": self.room, "person_id": self.person_id, "t_start": self.t_start,
                "t_end": self.t_end, "posture": self.posture, "motion": self.motion,
                "location": self.location}


def bucket_of(posture: str) -> str:
    """Usage bucket of a posture label (``unknown`` is its own bucket)."""
    return _BUCKET.get(posture, "other_s")


class Timeline:
    """Segments and time usage of the current session, for every room."""

    def __init__(self, offline_s: float = 3.0) -> None:
        if offline_s <= 0:
            raise ValueError("offline_s must be > 0")
        self.offline_s = float(offline_s)
        self._open: dict[str, dict[int, Segment]] = {}
        self._closed: list[Segment] = []
        self._gen: dict[str, int] = {}
        self._usage = {k: 0.0 for k in USAGE_KEYS}
        self._dwell: dict[str, float] = {}

    # --------------------------------------------------------------- input --

    def update(self, snap: RoomSnapshot) -> list[Segment]:
        """Feed the snapshot of one record; returns the segments it closed."""
        room = snap.room
        closed: list[Segment] = []
        if snap.occupancy == ROOM_UNKNOWN:
            return closed                         # paused: nothing counts, nothing is lost
        forgotten: list[Segment] = []
        if self._gen.get(room) != snap.generation:   # the room forgot everything
            forgotten = self.close_room(room)         # close_room files them itself
            self._gen[room] = snap.generation
        open_ = self._open.setdefault(room, {})
        t, dt, persons = snap.t, snap.dt, {p.id: p for p in snap.persons}

        # A gap (the room was unknown in between) or a clock step backwards
        # ends the old segments where they stood.
        for pid in [pid for pid, seg in open_.items() if t - seg.t_end > self.offline_s or t < seg.t_end]:
            closed.append(self._end_unseen(open_.pop(pid), room))

        # 1. The interval belongs to whoever was there at the previous record
        #    (a held person included: the hold is "still there", design 3.2).
        dwell = False
        for pid in list(open_):
            seg = open_[pid]
            seg.t_end, seg.duration = t, seg.duration + dt
            self._usage[bucket_of(seg.posture)] += dt
            dwell = True
            p = persons.get(pid)
            if p is not None and not p.held:
                seg.last_seen_t, seg.held_s = p.last_seen_t, 0.0    # seen: the hold, if any, was real
            else:
                seg.held_s += dt                                    # not seen in this interval (yet)
            if p is None or (p.posture, p.motion, p.location) != seg.labels:
                if p is None:
                    self._end_unseen(seg, room)                     # gone for good: back to the last sighting
                closed.append(seg)
                del open_[pid]                   # gone, or a label changed: new segment at t
        if dwell:
            self._dwell[room] = self._dwell.get(room, 0.0) + dt

        # 2. Everybody in this record without a segment starts one.  A person who is
        #    only held here (the room was unknown while they were already missing)
        #    starts it at this record: nothing before it is claimed for them.
        for pid, p in persons.items():
            if pid not in open_:
                seg = Segment(room, pid, t, t, p.posture, p.motion, p.location, 0.0)
                seg.last_seen_t = p.last_seen_t if not p.held else t
                open_[pid] = seg
        self._closed.extend(closed)
        return forgotten + closed

    def _end_unseen(self, seg: Segment, room: str) -> Segment:
        """The segment closes without the person having been seen again: the seconds
        booked since their last sighting were never confirmed, so they go back and
        the segment ends at that sighting (see the module docstring)."""
        extra = min(seg.held_s, seg.duration)
        if extra > 0.0:
            seg.duration -= extra
            self._usage[bucket_of(seg.posture)] -= extra
            # two people held in one room each give their held seconds back while the
            # room's dwell was counted once per record: it must not go below zero
            self._dwell[room] = max(0.0, self._dwell.get(room, 0.0) - extra)
        seg.t_end = max(seg.last_seen_t, seg.t_start)
        seg.held_s = 0.0
        return seg

    def close_room(self, room: str) -> list[Segment]:
        """End the room's open segments where they stand (it went unknown)."""
        closed = [self._end_unseen(seg, room) for seg in self._open.get(room, {}).values()]
        self._open[room] = {}
        self._closed.extend(closed)
        return closed

    def close_all(self) -> list[Segment]:
        """End every open segment (the session ends)."""
        closed = []
        for room in list(self._open):
            closed.extend(self.close_room(room))
        return closed

    def reset(self) -> list[Segment]:
        """A new B session: end every segment -- returned, so the caller can still
        file them -- then forget every segment and zero the time usage.  The
        segments of the session that ended must not be filed again under the
        new one: the pipeline flushes the history before it calls this (found
        in review, 2026-12-23: they stayed and were written into every later
        session's rows)."""
        closed = self.close_all()
        self._closed = []
        self._usage = {k: 0.0 for k in USAGE_KEYS}
        self._dwell = {}
        self._gen = {}
        return closed

    # -------------------------------------------------------------- output --

    @property
    def segments(self) -> tuple:
        """The closed segments, in the order they closed."""
        return tuple(self._closed)

    def open_segments(self) -> tuple:
        """The segments still running (one per person being tracked)."""
        return tuple(seg for room in self._open for seg in self._open[room].values())

    def stats(self) -> dict:
        """Time usage of the session so far, in counted seconds."""
        usage = dict(self._usage)
        usage["person_s"] = sum(usage[k] for k in USAGE_KEYS)
        usage["dwell_s"] = {room: s for room, s in self._dwell.items()}
        return usage
