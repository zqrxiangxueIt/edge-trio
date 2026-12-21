"""Tests for common.config: env > config.local.json > default, and the
shell-export helper used by scripts/deploy_pi.sh."""

import json
import subprocess
import tempfile
from pathlib import Path

import pytest

from common import config

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture()
def local_file(monkeypatch):
    """Point config.LOCAL_FILE at a fresh temp dir; returns its path."""
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "config.local.json"
        monkeypatch.setattr(config, "LOCAL_FILE", path)
        config._local.cache_clear()
        for k in ("PI_HOST", "PI_USER", "PI_KEY", "PI_DIR"):
            monkeypatch.delenv(k, raising=False)
        yield path
        config._local.cache_clear()


def test_env_beats_file_beats_default(local_file, monkeypatch):
    local_file.write_text(json.dumps({"pi_host": "from-file"}), encoding="utf-8")
    assert config.setting("pi_host") == "from-file"
    monkeypatch.setenv("PI_HOST", "from-env")
    assert config.setting("pi_host") == "from-env"
    assert config.setting("never_defined", "fallback") == "fallback"


def test_missing_or_malformed_file_falls_back(local_file):
    assert config.setting("pi_host", None) is None          # no file at all
    local_file.write_text("{not json", encoding="utf-8")
    config._local.cache_clear()
    assert config.setting("pi_host", None) is None          # never crashes


def test_shell_exports_quote_and_skip_env(local_file, monkeypatch):
    local_file.write_text(json.dumps({
        "pi_user": "some user",
        "pi_key": "C:/Users/a b/.ssh/id's_rsa",
        "edge_connect": "tcp://x:5555",     # not pi_*: must not be exported
    }), encoding="utf-8")
    out = config.shell_exports()
    assert "export PI_USER='some user'" in out
    assert "PI_KEY=" in out and "EDGE_CONNECT" not in out
    # round-trip through a real shell: the quoted value must survive verbatim
    # (printenv needs no quotes -- double quotes in a `bash -c` argument get
    # mangled on the Windows command line)
    r = subprocess.run(["bash", "-c", f"set -eu\n{out}\nprintenv PI_KEY"],
                       capture_output=True, text=True)
    assert r.stdout.strip() == "C:/Users/a b/.ssh/id's_rsa"
    monkeypatch.setenv("PI_USER", "from-env")
    assert "PI_USER" not in config.shell_exports()   # an exported var wins


def test_the_checked_in_tree_holds_no_machine_specific_values():
    """The owner's real settings live in config.local.json (gitignored); the
    tracked template must be placeholders."""
    example = json.loads((REPO / "config.example.json").read_text(encoding="utf-8"))
    assert "<" in example["pi_host"] and "<" in example["pi_user"]
