"""Machine-specific settings -- never committed.

Resolution order for every key:  environment variable  >  config.local.json
>  fallback default.

config.local.json lives at the repo root and is gitignored; config.example.json
documents its keys.  A fresh clone has no file, so every `setting()` returns
its fallback and the callers turn that into a clear "not configured" message
instead of guessing a host.  Keys are lower-case in the file and map to
upper-case environment variables of the same name (pi_host -> PI_HOST).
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


def shell_exports(prefix: str = "pi_") -> str:
    """`export KEY='value'` lines for the keys starting with `prefix`.

    Shell scripts source this output (see scripts/deploy_pi.sh); values are
    single-quoted with shlex, so spaces and quotes in paths are safe.  Keys
    whose environment variable is already set are skipped, keeping the
    "environment wins" order of setting().
    """
    return "\n".join(
        f"export {k.upper()}={shlex.quote(str(v))}"
        for k, v in _local().items()
        if k.startswith(prefix) and not os.environ.get(k.upper()))
