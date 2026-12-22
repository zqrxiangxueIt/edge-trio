"""Post-inference analysis on the PC (docs/design.md section 5): keypoint
smoothing and geometry (filters.py, geometry.py), posture, motion, location,
per-room state and events (posture.py, motion.py, location.py, room.py,
events.py).  Nothing here touches a device: it consumes keypoints and boxes.

Every threshold is a config key (design 5.2); ``DEFAULT_KEYS`` lists them all
with their defaults, so a loader can merge a file over it:

    cfg = {**DEFAULT_KEYS, **json.load(f)}
    room = RoomState(name, cfg=room_from_keys(cfg), posture_cfg=posture_from_keys(cfg),
                     motion_cfg=motion_from_keys(cfg))
    events = EventDetector(event_from_keys(cfg), room_cfg=room.cfg)
"""

from __future__ import annotations

from .config import DEFAULT_MAX_DT_S
from .events import (EVENT_TYPES, Event, EventConfig, EventDetector, RoomChangeDetector,
                     event_from_keys, event_keys)
from .location import (BED, CHAIR, DESK, FLOOR, LOCATION_LABELS, OTHER, REST_ZONES, SOFA,
                       ZONE_ORDER, Zone, canonical_zone_kind, foot_point, load_zones, locate,
                       parse_zones, rest_zone_present)
from .motion import MOTION_LABELS, MotionClassifier, MotionConfig, MotionResult, motion_from_keys, motion_keys
from .posture import (POSTURE_LABELS, PostureClassifier, PostureConfig, PostureFeatures,
                      PostureResult, classify_frame, posture_from_keys, posture_keys)
from .room import OCCUPANCY_LABELS, PersonSnapshot, RoomConfig, RoomSnapshot, RoomState, room_from_keys, room_keys

__all__ = ["DEFAULT_KEYS", "DEFAULT_MAX_DT_S", "EVENT_TYPES", "LOCATION_LABELS", "MOTION_LABELS",
           "OCCUPANCY_LABELS", "POSTURE_LABELS", "Event", "EventConfig", "EventDetector",
           "MotionClassifier", "MotionConfig", "MotionResult", "PersonSnapshot", "PostureClassifier",
           "PostureConfig", "PostureFeatures", "PostureResult", "RoomChangeDetector", "RoomConfig",
           "RoomSnapshot", "RoomState", "Zone", "classify_frame", "event_from_keys", "event_keys",
           "foot_point", "load_zones", "locate", "motion_from_keys", "motion_keys", "parse_zones",
           "posture_from_keys", "posture_keys", "rest_zone_present", "room_from_keys", "room_keys"]

DEFAULT_KEYS = {**posture_keys(), **motion_keys(), **room_keys(), **event_keys()}
