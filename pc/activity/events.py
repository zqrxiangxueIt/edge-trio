"""Events over a room's snapshots: fall, prolonged sit, inactivity, room change.

docs/design.md 5.3.  All thresholds are seconds and config keys
(``EventConfig``: ``fall.*``, ``sit.*``, ``inactive.*``, ``room.transfer_s``);
the defaults are the design's provisional values.

Time rules (5.3), on the room's counted seconds (``RoomSnapshot.dt``):

* Time only counts while the room has somebody with a known posture.
* A missed-detection hold keeps going with the last labels, so neither the
  timers nor the history notice it.
* A debounced "nobody" (room ``empty``) drops the person's state: timers and
  history are gone.  So does the room forgetting everything (``generation``).
* ``unknown`` -- the room offline, or the posture label unknown -- PAUSES:
  nothing accumulates and nothing is judged, but nothing is lost either, until
  the pause lasts ``unknown_reset_s`` (the room's value, design 5.3); then
  that person's state is reset.  (Applying the same timeout to an unknown
  posture and to multi-person mode is this implementation's reading of 5.3.)
  A pause does not freeze the fall history: it is also aged on the timeline
  (``RoomSnapshot.t``), so standing, an outage, then lying is NOT a fall --
  "lying on the floor with no upright posture in the preceding period (... or
  no records in between because of missed gating) is not reported as a fall".
  An unknown motion label pauses only the inactivity segment (5.3 counts time
  on a known posture; only inactivity needs the motion), so a warm-up blip
  after a gap neither ends a still segment nor drags an event's confidence.
* Multi-person mode (``RoomSnapshot.multi_person``): no events, only presence,
  posture and location are reported (5.3).

Per event:

* ``fall``: posture lying, foot point on the floor or at a desk (not in a bed,
  sofa or chair zone), the room has a bed or sofa zone, and within
  ``fall_window_s`` before the lying began there was a standing /
  squat_or_bend posture, or a walking / vigorous motion before
  ``fall_guard_s`` -- in records where the person was not seen lying.  The
  confirmed label lags the body by its hold, so right after a lie-down starts,
  or right after an outage with the person already lying, it is still the old
  one; those records are excluded on their raw label.  The guard covers the
  lie-down's own motion (the motion label remembers a second).  So standing,
  an outage of a few seconds or more, then lying is NOT a fall (5.3: no
  upright posture in the preceding period); a dropped second still is.
  Reported once the lying has lasted ``fall_hold_s``, then again every
  ``fall_cooldown_s`` while the same lying goes on (a cooldown is a minimum
  interval, and somebody still on the floor 60 s later is worth another
  alert).
* ``prolonged_sit``: only in the rooms named by ``sit.rooms`` (design 0: the person
  sits in room1 only, so the default is ``room1``; in the other rooms the sit timers
  do not run and nothing is shown).  The timer counts the seconds actually spent
  sitting: it runs only while the confirmed posture is sitting (a missed-detection
  hold repeats that posture, so it counts), stops when the person is in any other
  known posture, and nothing is lost while it is stopped -- a break shorter than
  ``sit_break_s`` is forgiven and the timer goes on from where it stopped.  Only a
  break of ``sit_break_s`` or more ends the sit; sitting again after that is a new
  one.  So the alert means "sat for ``sit_min_s`` seconds in all", which is what
  the dashboard's "time sat" shows (2026-12-23; it used to run on through a short
  break, so the alert could come 20 s after the person had stood up).  Once per
  sit.
* ``inactivity``: still, not lying, not on a bed or sofa, room has a bed or
  sofa zone, for ``inactive_min_s``.  Once per still segment; any other state
  ends the segment.
* ``room_change``: single-person mode only; after room X is debounced empty
  (left at the t of its last sighting), room Y sees somebody for the first
  time within ``room_transfer_s``, and neither room is unknown.  Handled by
  ``RoomChangeDetector``, fed the snapshots of every room.

``EventDetector.sit_progress(room, pid)`` shows the prolonged-sit timers as
they stand (how long the person has been sitting, whether they are in a
break, when the alert fired): the dashboard reads it, so the "time sat" on
screen and the alert come from one state.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from common.protocol import ROOMS

from .config import from_keys, to_keys
from .location import BED, DESK, FLOOR, SOFA
from .motion import STILL, VIGOROUS, WALKING
from .posture import LYING, SITTING, SQUAT_OR_BEND, STANDING, UNKNOWN
from .room import (EMPTY, HOLD, PRESENT, UNKNOWN as ROOM_UNKNOWN, RoomConfig, RoomSnapshot)

FALL = "fall"
PROLONGED_SIT = "prolonged_sit"
INACTIVITY = "inactivity"
ROOM_CHANGE = "room_change"
EVENT_TYPES = (FALL, PROLONGED_SIT, INACTIVITY, ROOM_CHANGE)

UPRIGHT = (STANDING, SQUAT_OR_BEND)         # postures that make a later lie a fall
MOVING = (WALKING, VIGOROUS)                # motions that make a later lie a fall

CONFIG_KEYS = {                             # field -> config key (design 5.3's spelling)
    "fall_hold_s": "fall.hold_s",
    "fall_window_s": "fall.window_s",
    "fall_guard_s": "fall.guard_s",
    "fall_cooldown_s": "fall.cooldown_s",
    "sit_min_s": "sit.min_s",
    "sit_break_s": "sit.break_s",
    "sit_rooms": "sit.rooms",
    "inactive_min_s": "inactive.min_s",
    "room_transfer_s": "room.transfer_s",
}
SIT_ROOMS_DEFAULT = ("room1",)              # design.md 0: the person sits in room1 only; room2 only stands/walks


def sit_rooms_of(value) -> tuple:
    """``sit.rooms`` normalised to a tuple of room names: a name, several names
    separated by commas (``--set sit.rooms=room1,room2``), or a list of them
    (config file, ``set_config``).  Unknown names and anything else are a
    ValueError; an empty value means no room judges prolonged sitting."""
    if isinstance(value, str):
        items = [v.strip() for v in value.split(",")]
    elif isinstance(value, (list, tuple, set, frozenset)):
        items = [str(v).strip() for v in value]
    else:
        raise ValueError(f"sit.rooms must be room names (a list, or 'room1,room2'), got {value!r}")
    rooms = []
    for item in items:
        if not item:
            continue                                     # "room1," and "" carry nothing
        if item not in ROOMS:
            raise ValueError(f"sit.rooms: unknown room {item!r}; known: {', '.join(ROOMS)}")
        if item not in rooms:
            rooms.append(item)
    return tuple(rooms)


@dataclass(frozen=True)
class EventConfig:
    """Thresholds in seconds; the defaults are the design's provisional values (5.3).
    ``sit_rooms`` (``sit.rooms``) are the rooms where prolonged sitting is judged
    (design 0: room1 only)."""

    fall_hold_s: float = 2.0                # fall.hold_s: the lying must last this long
    fall_window_s: float = 5.0              # fall.window_s: upright / moving this close before the lying
    fall_guard_s: float = 2.0               # fall.guard_s (ours): motion nearer than this to the
                                            # lying label is the lie-down itself; = posture.hold_s
                                            # (the label's lag) + motion.window_s (its memory)
    fall_cooldown_s: float = 60.0           # fall.cooldown_s: minimum interval between two fall alerts
    sit_min_s: float = 1800.0               # sit.min_s
    sit_break_s: float = 20.0               # sit.break_s: shorter breaks do not interrupt a sit
    sit_rooms: tuple = SIT_ROOMS_DEFAULT    # sit.rooms: rooms where prolonged sitting is judged and shown
    inactive_min_s: float = 1800.0          # inactive.min_s
    room_transfer_s: float = 10.0           # room.transfer_s

    def __post_init__(self) -> None:
        for name in CONFIG_KEYS:
            if name == "sit_rooms":
                continue
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")
        object.__setattr__(self, "sit_rooms", sit_rooms_of(self.sit_rooms))


def event_keys(cfg: EventConfig | None = None) -> dict:
    """{config_key: value} of `cfg` (default: the defaults)."""
    return {CONFIG_KEYS[k]: v for k, v in to_keys(cfg or EventConfig()).items()}


def event_from_keys(mapping) -> EventConfig:
    """EventConfig from a flat mapping holding the design's event keys."""
    return from_keys(EventConfig, mapping, CONFIG_KEYS)


@dataclass(frozen=True)
class Event:
    """One detected event.  `t` is when it was detected on the timeline, `t_start`
    when the underlying state began (the lying, the sit, the still segment)."""

    type: str
    room: str
    person_id: int | None
    t: float
    t_start: float | None
    confidence: float
    data: dict = field(default_factory=dict)


class _PersonEvents:
    """Timers and history of one person, on the room's counted clock; the
    history also carries the timeline t so that it ages through a pause."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.clock = 0.0                  # counted seconds since the person appeared
        self.paused_s = 0.0
        self.history: deque = deque()     # (clock, t, posture, raw posture, motion), window deep
        self.lying_since: float | None = None
        self.fall_armed = False
        self.fall_last: float | None = None
        self.sit_s = 0.0                  # seconds sat in the open sit (0 when none is open)
        self.sit_t0: float | None = None  # timeline t at which the open sit began
        self.sit_break_at: float | None = None   # counted clock at which the current break began (None: sitting)
        self.sit_open = False             # a sit is open: sitting now, or in a break not long enough to end it
        self.sit_reported = False
        self.sit_serial = 0                  # which sit (EventDetector._serial) the timers belong to
        self.sit_fired_t: float | None = None   # timeline t at which the alert fired
        self.sit_fired_s: float | None = None   # time sat when it fired
        self.sitting_now = False             # the posture at the latest counted record (a pause leaves it)
        self.after_pause = False            # the next counted record follows a pause: its interval is nobody's
        self.inactive_since: float | None = None
        self.inactive_reported = False


@dataclass(frozen=True)
class SitProgress:
    """The prolonged-sit state of one person, as of the latest counted record
    (frozen while the room is unknown or the posture is unknown)."""

    active: bool                     # in a sit: sitting now, or in a break not yet long enough to end it
    sit_s: float                     # seconds actually sat in this sit (0 when not active); stops during a
                                     # break and goes on from there, exactly as the alert's threshold does
    break_s: float | None            # seconds of the current break (None: sitting now)
    serial: int                      # identifies the sit; changes when a new sit begins
    fired_t: float | None            # timeline t at which the alert fired (None: not yet)
    fired_sit_s: float | None        # time sat at that moment


class EventDetector:
    """Per-person events for every room; feed it each room's snapshots in time order.

    Call ``update(snapshot)`` with what ``RoomState.update`` returned, once per
    record.  Snapshots taken while the room is unknown (``snapshot(now)`` with
    no record for ``offline_s``) are ignored: nothing moves during a pause.
    Give it the rooms' ``RoomConfig`` so that the pause timeout is the same
    ``unknown_reset_s`` the room itself clears on.
    """

    def __init__(self, cfg: EventConfig | None = None,
                 room_cfg: RoomConfig | None = None) -> None:
        self.cfg = cfg or EventConfig()
        self.unknown_reset_s = (room_cfg or RoomConfig()).unknown_reset_s
        self._people: dict[str, dict[int, _PersonEvents]] = {}
        self._generation: dict[str, int] = {}
        self._serial = 0                     # counts sits, so that a new one can be told from the last

    def reset(self, room: str | None = None) -> None:
        """Forget the state of one room, or of every room."""
        rooms = list(self._people) if room is None else [room]
        for r in rooms:
            self._people.pop(r, None)
            self._generation.pop(r, None)

    def judges_sit(self, room: str) -> bool:
        """Whether prolonged sitting is judged in ``room`` (``sit.rooms``, design 0)."""
        return room in self.cfg.sit_rooms

    def sit_progress(self, room: str, pid: int) -> SitProgress | None:
        """The sit timers of one person; None when the detector holds no state
        for them (never seen, or gone: debounced nobody, reset) and in a room
        where prolonged sitting is not judged (``sit.rooms``)."""
        if not self.judges_sit(room):
            return None
        st = self._people.get(room, {}).get(pid)
        if st is None:
            return None
        if st.sitting_now:
            active, break_s = st.sit_open, None
        elif st.sit_open and st.sit_break_at is not None and st.clock - st.sit_break_at < self.cfg.sit_break_s:
            active, break_s = True, max(0.0, st.clock - st.sit_break_at)   # a forgiven break so far
        else:
            # Standing, and the break has outlasted sit.break_s: the sit is over
            # (the detector opens a new one when the person sits again).
            active, break_s = False, None
        sit_s = st.sit_s if active else 0.0
        return SitProgress(active=active, sit_s=sit_s, break_s=break_s, serial=st.sit_serial,
                           fired_t=st.sit_fired_t, fired_sit_s=st.sit_fired_s)

    def _new_sit(self, st: _PersonEvents, t: float) -> None:
        """A sit begins at timeline time `t` (the record at which sitting was confirmed)."""
        self._serial += 1
        st.sit_s, st.sit_t0, st.sit_reported, st.sit_open = 0.0, t, False, True
        st.sit_serial, st.sit_fired_t, st.sit_fired_s, st.sit_break_at = self._serial, None, None, None

    def update(self, snap: RoomSnapshot) -> list[Event]:
        if snap.occupancy == ROOM_UNKNOWN:
            return []
        if self._generation.get(snap.room) != snap.generation:   # the room forgot everything
            self._people.pop(snap.room, None)
            self._generation[snap.room] = snap.generation
        people = self._people.setdefault(snap.room, {})
        live = {p.id for p in snap.persons}
        for pid in [pid for pid in people if pid not in live]:    # gone: debounced nobody
            del people[pid]

        events: list[Event] = []
        for p in snap.persons:
            st = people.setdefault(p.id, _PersonEvents())
            if snap.multi_person or p.posture == UNKNOWN:
                st.paused_s += snap.dt
                st.after_pause = True      # a pause is neither sitting nor a break: nothing is counted
                if st.paused_s >= self.unknown_reset_s:
                    st.reset()
                continue
            st.paused_s = 0.0
            events.extend(self._step(snap, p, st))
        return events

    def _step_sit(self, snap: RoomSnapshot, p, st: _PersonEvents, now: float, conf: float,
                  out: list, after_pause: bool = False) -> None:
        """The prolonged-sit timer of one person, one record (design 5.3).  It counts
        the seconds actually spent sitting, interval by interval: the interval that
        ended at this record counts when the previous counted record was sitting
        (or held as sitting), as everywhere on the timeline -- so the record at
        which the label confirms starts the sit at 0, and the one at which the
        person is first seen in another posture still carries the last sitting
        interval and then stops the timer.  ``after_pause``: the interval since the
        previous record was an unknown posture (or multi-person): it is nobody's."""
        cfg = self.cfg
        sitting = p.posture == SITTING
        was_sitting, st.sitting_now = st.sitting_now, sitting
        if was_sitting and st.sit_open and not after_pause:
            st.sit_s += snap.dt
        if sitting:
            if st.sit_break_at is not None:
                if now - st.sit_break_at >= cfg.sit_break_s:
                    self._new_sit(st, snap.t)      # the break was too long: a new sit
                st.sit_break_at = None             # else forgiven: the timer goes on where it stopped
            elif not st.sit_open:
                self._new_sit(st, snap.t)
        elif st.sit_open and st.sit_break_at is None:
            st.sit_break_at = now                             # a known, non-sitting posture: the timer stops
        if st.sit_open and not st.sit_reported and st.sit_s >= cfg.sit_min_s:
            st.sit_reported = True
            st.sit_fired_t, st.sit_fired_s = snap.t, st.sit_s
            out.append(Event(PROLONGED_SIT, snap.room, p.id, snap.t, st.sit_t0, conf,
                             {"location": p.location, "sit_s": st.sit_s}))

    def _step(self, snap: RoomSnapshot, p, st: _PersonEvents) -> list[Event]:
        cfg = self.cfg
        st.clock += snap.dt
        now = st.clock
        after_pause, st.after_pause = st.after_pause, False
        # confirmed labels for the evidence, raw posture to know what was seen;
        # a held person (missed detection) repeats its last sighting's labels
        st.history.append((now, snap.t, p.posture, p.posture_raw, p.motion))
        lo_c, lo_t = now - cfg.fall_window_s, snap.t - cfg.fall_window_s
        while st.history and (st.history[0][0] < lo_c or st.history[0][1] < lo_t):
            st.history.popleft()
        out: list[Event] = []
        # an unknown motion label (a warm-up blip after a gap) is no evidence of
        # anything: it must not drag an event's confidence to zero
        conf = p.posture_conf if p.motion == UNKNOWN else min(p.posture_conf, p.motion_conf)

        # ---- fall
        on_ground = p.posture == LYING and snap.has_rest_zone and p.location in (FLOOR, DESK)
        if on_ground:
            if st.lying_since is None:
                st.lying_since = now
                lo_c, lo_t = now - cfg.fall_window_s, snap.t - cfg.fall_window_s
                g_c, g_t = now - cfg.fall_guard_s, snap.t - cfg.fall_guard_s
                # "before the lying": upright or moving inside the window, in
                # records where the person was not seen lying, motion only
                # outside the guard.  The confirmed label lags the body by its
                # hold, so right after a lie-down starts -- or right after an
                # outage with the person already lying -- it is still the old
                # one: those entries carry the old label and the raw one, and
                # the raw one says lying, which is what was seen.  Both clocks,
                # so an outage ages the history although the counted clock
                # stopped.  The raw label is only used to exclude, never to
                # arm: a noisy standing flip while sitting must not arm a fall.
                st.fall_armed = any(
                    c >= lo_c and t >= lo_t and praw != LYING
                    and (po in UPRIGHT or (c < g_c and t < g_t and mo in MOVING))
                    for c, t, po, praw, mo in st.history)
            lying_s = now - st.lying_since
            cooled = st.fall_last is None or now - st.fall_last >= cfg.fall_cooldown_s
            if st.fall_armed and lying_s >= cfg.fall_hold_s and cooled:
                st.fall_last = now
                out.append(Event(FALL, snap.room, p.id, snap.t, snap.t - lying_s, conf,
                                 {"location": p.location, "lying_s": lying_s}))
        else:
            st.lying_since = None

        # ---- prolonged sit (only in the rooms of sit.rooms, design 0)
        if self.judges_sit(snap.room):
            self._step_sit(snap, p, st, now, conf, out, after_pause)

        # ---- inactivity
        if p.motion == UNKNOWN:
            pass                                           # cannot say still or not: the segment
                                                           # neither grows nor ends (a warm-up blip)
        elif (snap.has_rest_zone and p.motion == STILL and p.posture != LYING
              and p.location not in (BED, SOFA)):
            if st.inactive_since is None:
                st.inactive_since, st.inactive_reported = now, False
            still_s = now - st.inactive_since
            if not st.inactive_reported and still_s >= cfg.inactive_min_s:
                st.inactive_reported = True
                out.append(Event(INACTIVITY, snap.room, p.id, snap.t, snap.t - still_s, conf,
                                 {"posture": p.posture, "location": p.location}))
        else:
            st.inactive_since = None                         # the still segment ended
        return out


class RoomChangeDetector:
    """Room change (design 5.3): fed the snapshots of every room, in arrival order.

    Room X going ``empty`` opens a pending leave at the t of its last sighting;
    the first sighting in another room within ``room_transfer_s`` closes it as
    an event.  Seeing somebody in X again cancels the leave: they never went.
    Needs both rooms' ``t`` on one clock (the PC timeline).
    """

    def __init__(self, cfg: EventConfig | None = None) -> None:
        self.cfg = cfg or EventConfig()
        self._rooms: dict[str, dict] = {}
        self._pending: tuple[str, float] | None = None

    def reset(self, room: str | None = None) -> None:
        rooms = list(self._rooms) if room is None else [room]
        for r in rooms:
            self._rooms.pop(r, None)
        if self._pending is not None and self._pending[0] in rooms:
            self._pending = None

    @property
    def pending(self) -> tuple[str, float] | None:
        """(room, t_left) of an open leave, for the dashboard's "left the area" state."""
        return self._pending

    def update(self, snap: RoomSnapshot) -> list[Event]:
        prev = self._rooms.get(snap.room)
        if prev is not None and prev["generation"] != snap.generation:
            self.reset(snap.room)                 # session changed or unknown for too long
            prev = None
        first_person_t = min((p.first_seen_t for p in snap.persons), default=None)
        cur = {"occupancy": snap.occupancy, "multi": snap.multi_person,
               "last_person_t": snap.last_person_t, "first_person_t": first_person_t,
               "n_persons": len(snap.persons),
               "conf": max((p.posture_conf for p in snap.persons), default=0.0),
               "generation": snap.generation}
        self._rooms[snap.room] = cur
        out: list[Event] = []

        if snap.occupancy == ROOM_UNKNOWN:
            if self._pending is not None and self._pending[0] == snap.room:
                self._pending = None              # an unknown room proves nothing (5.3)
            return out
        if self._pending is not None and self._pending[0] == snap.room:
            if snap.occupancy == PRESENT:
                self._pending = None              # back in the room they never really left
        elif snap.occupancy == EMPTY and prev is not None and prev["occupancy"] in (PRESENT, HOLD) \
                and snap.last_person_t is not None:
            self._pending = (snap.room, snap.last_person_t)   # a debounced leave
            # "empty" lags the last sighting by up to person_lost_s, so the
            # other room may have seen the person already
            for name, st in self._rooms.items():
                if self._pending is None:
                    break
                if name != snap.room and st["occupancy"] == PRESENT:
                    out.extend(self._close(name, st))
        elif snap.occupancy == PRESENT and self._pending is not None:
            out.extend(self._close(snap.room, cur))

        if self._pending is not None and snap.t - self._pending[1] > self.cfg.room_transfer_s:
            self._pending = None                  # nobody turned up: left the area, no event
        return out

    def _close(self, arriving: str, st: dict) -> list[Event]:
        """Turn the pending leave into an event if `arriving` saw someone in time."""
        left_room, left_t = self._pending
        first = st["first_person_t"]
        if first is None or arriving == left_room or st["multi"] or st["n_persons"] != 1:
            return []                             # a transfer is one person, single-person mode
        other = self._rooms.get(left_room)
        if other is None or other["occupancy"] != EMPTY or other["multi"]:
            return []                             # the left room must be known, empty, single-person
        if first < left_t or first - left_t > self.cfg.room_transfer_s:
            return []
        self._pending = None
        return [Event(ROOM_CHANGE, arriving, None, first, left_t, st["conf"],
                      {"from": left_room, "to": arriving})]
