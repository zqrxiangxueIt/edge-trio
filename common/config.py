"""Machine-specific settings -- never committed.

Resolution order for every key:  environment variable  >  config.local.json
>  fallback default.

config.local.json lives at the repo root and is gitignored; config.example.json
documents its keys.  A fresh clone has no file, so every `setting()` returns
its fallback and the callers turn that into a clear "not configured" message
instead of guessing a host.  Keys are lower-case in the file and map to
upper-case environment variables of the same name (pi_host -> PI_HOST).

Nested entries (x3_camera: {node, width, height, fps}) are read one sub-key at
a time with `subsetting()`; the variable for a sub-key is the flattened name
(x3_camera.width -> X3_CAMERA_WIDTH), the same name shell_exports() emits.
Pass a typed default and the sub-key comes back with that type from either
source; without one, an environment variable is a str and a file value keeps
its JSON type (setting() has always behaved that way for scalar keys).
"""

from __future__ import annotations

import json
import os
import shlex
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL_FILE = ROOT / "config.local.json"


@lru_cache(maxsize=1)
def _local() -> dict:
    try:
        return json.loads(LOCAL_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}   # absent or malformed: fall back to defaults, never crash


def setting(name: str, default=None):
    """Value of `name` (a config.local.json key), see the module docstring."""
    env = os.environ.get(name.upper())
    if env:
        return env
    return _local().get(name, default)


def subsetting(name: str, key: str, default=None):
    """Value of `name`.`key` for a nested entry, e.g. subsetting("x3_camera", "node").

    The flattened upper-case variable (X3_CAMERA_NODE) wins over the file, as
    in setting(), so a shell that sourced shell_exports() and Python code that
    reads the file agree.  `default` when the entry or the sub-key is absent.

    Give a typed default and the result has that type whichever source it came
    from: an environment variable is always text, so subsetting("x3_camera",
    "fps", 30) is the int 15 whether deploy_x3.sh exported X3_CAMERA_FPS='15'
    or "fps": 15 stands in the file.  With the default left at None the raw
    value is returned (str from the environment, the JSON type from the file),
    as setting() does for scalar keys.
    """
    env = os.environ.get(f"{name}_{key}".upper())
    if env:
        return _typed(env, default, f"{name}_{key}".upper())
    value = _local().get(name)
    if isinstance(value, dict) and key in value:
        return _typed(value[key], default, f"{name}.{key}")
    return default


_TRUE, _FALSE = ("1", "true", "yes", "on"), ("0", "false", "no", "off", "")


def _typed(value, default, where: str):
    """`value` cast to the type of `default`; None default leaves it as it is."""
    if default is None or value is None:
        return value
    try:
        if isinstance(default, bool):
            if isinstance(value, str):
                low = value.strip().lower()
                if low in _TRUE:
                    return True
                if low in _FALSE:
                    return False
                raise ValueError(low)
            return bool(value)
        if isinstance(default, str):
            return value if isinstance(value, str) else str(value)
        if isinstance(default, int):
            return int(value)                 # "15" -> 15; "15.0" is an error, not a guess
        if isinstance(default, float):
            return float(value)
    except ValueError:
        raise ValueError(f"config: {where} = {value!r} is not a {type(default).__name__}") from None
    return value


def _leaves(value, name: str):
    """(VARIABLE, value) pairs for one entry.  A nested object becomes one
    NAME_SUBKEY variable per leaf; anything else is the entry itself."""
    if isinstance(value, dict):
        for k, v in value.items():
            yield from _leaves(v, f"{name}_{k}")
    else:
        yield name.upper(), value


def shell_exports(prefix: str = "pi_") -> str:
    """`export KEY='value'` lines for the keys starting with `prefix`.

    Shell scripts source this output (see scripts/deploy_pi.sh and
    scripts/deploy_x3.sh); values are single-quoted with shlex, so spaces and
    quotes in paths are safe.  Keys whose environment variable is already set
    are skipped, keeping the "environment wins" order of setting().  A nested
    entry is exported flattened: {"x3_camera": {"node": "/dev/video8"}} becomes
    X3_CAMERA_NODE='/dev/video8', never a Python repr in a shell string.
    """
    lines = []
    for k, v in _local().items():
        if not k.startswith(prefix):
            continue
        for name, leaf in _leaves(v, k):
            if not os.environ.get(name):
                lines.append(f"export {name}={shlex.quote(str(leaf))}")
    return "\n".join(lines)
