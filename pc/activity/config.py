"""Config keys of the activity modules (design 5.2: thresholds are config keys).

Every thresholds dataclass has a ``KEYS`` table, ``field -> config key``, and
two functions built from it: ``<module>_from_keys({key: value})`` reads a flat
mapping (a loaded config file) into the dataclass, ``<module>_keys(cfg)`` (or
with no argument: the defaults) flattens it back.  Keys the design names keep
its spelling (``fall.hold_s``, ``sit.min_s``, ``person.lost_s``,
``clock.max_dt_s`` ...); the others live under their module's prefix.

``DEFAULT_MAX_DT_S`` is the one definition of ``clock.max_dt_s``: the room owns
the time base and hands it to the classifiers, so neither carries its own copy.
"""

from __future__ import annotations

from dataclasses import MISSING, fields
from typing import Mapping

DEFAULT_MAX_DT_S = 2.0          # clock.max_dt_s, provisional (design 6)


def from_keys(cls, mapping: Mapping, aliases: Mapping | None = None):
    """Build `cls` from a flat {config_key: value} mapping; keys it does not
    know are ignored, unknown keys of `cls` are left at their default."""
    aliases = aliases or {}
    kw = {}
    for f in fields(cls):
        key = aliases.get(f.name, f.name)
        if key in mapping:
            kw[f.name] = mapping[key]
    return cls(**kw)


def to_keys(cfg, aliases: Mapping | None = None) -> dict:
    """Flatten a thresholds dataclass into {config_key: value}."""
    aliases = aliases or {}
    return {aliases.get(f.name, f.name): getattr(cfg, f.name) for f in fields(cfg)
            if f.default is not MISSING or f.default_factory is not MISSING}


def keys_of(cls, aliases: Mapping | None = None) -> dict:
    """{config_key: default} of a thresholds dataclass."""
    aliases = aliases or {}
    return {aliases.get(f.name, f.name): f.default for f in fields(cls) if f.default is not MISSING}
