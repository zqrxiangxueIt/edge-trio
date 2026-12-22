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


# ------------------------------------------------- x3_ and b_ prefixes
# The X3 side (design.md 10) reads its settings with the same helpers and the
# prefix argument: shell_exports("x3_") in scripts/deploy_x3.sh, setting() for
# b_records / b_control on the PC.  Nested entries were added for the camera
# and the two board models.

X3_B_VARS = ("X3_USER", "X3_HOST", "X3_KEY", "X3_DIR", "B_RECORDS", "B_CONTROL", "X3_CAMERA_NODE",
             "X3_CAMERA_WIDTH", "X3_CAMERA_HEIGHT", "X3_CAMERA_FPS", "X3_MODELS_BODY_KPS", "X3_MODELS_SSD")


@pytest.fixture()
def x3_file(local_file, monkeypatch):
    """local_file, with the X3_* and B_* environment cleared as well."""
    for k in X3_B_VARS:
        monkeypatch.delenv(k, raising=False)
    yield local_file


def test_shell_exports_with_x3_and_b_prefixes(x3_file, monkeypatch):
    x3_file.write_text(json.dumps({
        "pi_host": "pi", "x3_user": "root", "x3_host": "x3 local", "x3_key": "C:/keys/id_ed25519",
        "x3_dir": "/root/edge_trio", "b_records": "tcp://x3:5557", "b_control": "tcp://x3:5558",
        "edge_connect": "tcp://x",
    }), encoding="utf-8")
    out = config.shell_exports("x3_")
    assert out.splitlines() == ["export X3_USER=root", "export X3_HOST='x3 local'",
                                "export X3_KEY=C:/keys/id_ed25519", "export X3_DIR=/root/edge_trio"]
    assert config.shell_exports("b_").splitlines() == ["export B_RECORDS=tcp://x3:5557",
                                                       "export B_CONTROL=tcp://x3:5558"]
    assert "X3_" not in config.shell_exports()                 # the default prefix is unchanged: pi_ only
    assert "PI_HOST" not in out and "B_RECORDS" not in out and "EDGE_CONNECT" not in out
    assert "X3_USER" not in config.shell_exports("b_")
    # what the deploy script does: eval the lines in a real shell
    r = subprocess.run(["bash", "-c", f"set -eu\n{out}\nprintenv X3_HOST"], capture_output=True, text=True)
    assert r.stdout.strip() == "x3 local"
    monkeypatch.setenv("X3_HOST", "from-env")                 # an exported variable still wins
    assert "X3_HOST" not in config.shell_exports("x3_") and "X3_USER" in config.shell_exports("x3_")
    assert config.setting("x3_host") == "from-env"           # and the plain reader agrees


def test_shell_exports_flatten_nested_entries(x3_file, monkeypatch):
    x3_file.write_text(json.dumps({
        "x3_camera": {"node": "/dev/video8", "width": 960, "height": 540, "fps": 30},
        "x3_models": {"body_kps": "/opt/tros/x y/model.hbm", "ssd": "/opt/hobot/ssd.bin"},
        "x3_empty": {},
        "x3_dir": "/root/edge_trio",
    }), encoding="utf-8")
    out = config.shell_exports("x3_")
    assert out.splitlines() == [                             # shlex.quote: quotes only where needed
        "export X3_CAMERA_NODE=/dev/video8", "export X3_CAMERA_WIDTH=960",
        "export X3_CAMERA_HEIGHT=540", "export X3_CAMERA_FPS=30",
        "export X3_MODELS_BODY_KPS='/opt/tros/x y/model.hbm'", "export X3_MODELS_SSD=/opt/hobot/ssd.bin",
        "export X3_DIR=/root/edge_trio",
    ]
    assert "X3_CAMERA=" not in out and "{" not in out          # never a Python repr
    r = subprocess.run(["bash", "-c", f"set -eu\n{out}\nprintenv X3_MODELS_BODY_KPS"],
                       capture_output=True, text=True)
    assert r.stdout.strip() == "/opt/tros/x y/model.hbm"
    monkeypatch.setenv("X3_CAMERA_WIDTH", "1280")              # only that leaf is skipped
    again = config.shell_exports("x3_")
    assert "X3_CAMERA_WIDTH" not in again and "export X3_CAMERA_HEIGHT=540" in again


def test_subsetting_reads_nested_entries_with_env_first(x3_file, monkeypatch):
    x3_file.write_text(json.dumps({
        "x3_host": "x3",
        "x3_camera": {"node": "/dev/video8", "width": 960, "height": 540, "fps": 30},
    }), encoding="utf-8")
    assert config.setting("x3_camera") == {"node": "/dev/video8", "width": 960, "height": 540, "fps": 30}
    assert config.subsetting("x3_camera", "node") == "/dev/video8"
    assert config.subsetting("x3_camera", "fps", 15) == 30
    assert config.subsetting("x3_camera", "format", "MJPG") == "MJPG"     # absent sub-key: default
    assert config.subsetting("x3_missing", "node", "d") == "d"             # absent entry: default
    assert config.subsetting("x3_host", "node", "d") == "d"                # scalar entry: default
    monkeypatch.setenv("X3_CAMERA_FPS", "15")                               # the flattened variable wins
    assert config.subsetting("x3_camera", "fps") == "15"                    # raw: text from the environment
    assert config.subsetting("x3_camera", "node") == "/dev/video8"         # other leaves untouched
    assert config.setting("x3_camera", {})["fps"] == 30                    # setting() itself is unchanged


def test_subsetting_has_one_type_whatever_the_source(x3_file, monkeypatch):
    """deploy_x3.sh evals shell_exports('x3_'), so a process started from that
    shell sees X3_CAMERA_FPS='15' while one started plainly reads "fps": 15
    from the file.  A typed default makes both give the same Python value."""
    x3_file.write_text(json.dumps({
        "x3_camera": {"node": "/dev/video8", "width": 960, "height": 540, "fps": 30, "auto": True},
        "x3_models": {"body_kps": "/opt/x.hbm", "ssd": "/opt/s.bin"},
    }), encoding="utf-8")
    typed = lambda: (config.subsetting("x3_camera", "fps", 30), config.subsetting("x3_camera", "width", 960),
                     config.subsetting("x3_camera", "node", "/dev/video0"), config.subsetting("x3_camera", "auto", False),
                     config.subsetting("x3_models", "ssd"))
    from_file = typed()
    assert from_file == (30, 960, "/dev/video8", True, "/opt/s.bin")
    for name, value in (("X3_CAMERA_FPS", "15"), ("X3_CAMERA_WIDTH", "1280"), ("X3_CAMERA_NODE", "/dev/video9"),
                        ("X3_CAMERA_AUTO", "off"), ("X3_MODELS_SSD", "/opt/other.bin")):
        monkeypatch.setenv(name, value)                                      # what deploy_x3.sh's shell exports
    assert typed() == (15, 1280, "/dev/video9", False, "/opt/other.bin")    # same types as from the file
    assert [type(v).__name__ for v in typed()] == ["int", "int", "str", "bool", "str"]
    # the environment is still text; only the typed read converts it
    assert config.subsetting("x3_camera", "fps") == "15"
    # a file value of the wrong JSON type is converted too, and text that does
    # not fit the type is an error rather than a silently different value
    for name in ("X3_CAMERA_FPS", "X3_CAMERA_WIDTH", "X3_CAMERA_NODE", "X3_CAMERA_AUTO", "X3_MODELS_SSD"):
        monkeypatch.delenv(name)                                            # back to the file alone
    x3_file.write_text(json.dumps({"x3_camera": {"fps": "30", "auto": "true"}}), encoding="utf-8")
    config._local.cache_clear()                                             # the file changed: drop the cached copy
    assert config.subsetting("x3_camera", "fps", 0) == 30 and config.subsetting("x3_camera", "auto", False) is True
    for name, value in (("X3_CAMERA_FPS", "15.0"), ("X3_CAMERA_FPS", "thirty"), ("X3_CAMERA_AUTO", "maybe")):
        monkeypatch.setenv(name, value)
        with pytest.raises(ValueError, match=name):
            config.subsetting("x3_camera", name.split("_")[-1].lower(), 1 if "FPS" in name else False)
    # a float default accepts an int and turns it into a float; no default: raw
    monkeypatch.setenv("X3_CAMERA_FPS", "15")
    assert config.subsetting("x3_camera", "fps", 1.0) == 15.0 and type(config.subsetting("x3_camera", "fps", 1.0)) is float
    assert config.setting("x3_camera") == {"fps": "30", "auto": "true"}     # the whole object, as before


def test_example_lists_every_key_of_design_section_10():
    example = json.loads((REPO / "config.example.json").read_text(encoding="utf-8"))
    scalars = ("pi_user", "pi_host", "pi_key", "pi_dir", "pi_python", "pi_stream", "pi_det_model",
               "x3_user", "x3_host", "x3_key", "x3_dir", "b_records", "b_control")
    assert [k for k in scalars if k not in example] == []
    assert set(example["x3_camera"]) == {"node", "width", "height", "fps"}
    assert set(example["x3_models"]) == {"body_kps", "ssd"}
    assert all(isinstance(v, (str, int)) and "<" not in str(v) for v in example["x3_camera"].values())
