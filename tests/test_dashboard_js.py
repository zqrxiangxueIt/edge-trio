"""dashboard/index.html's inline script under node: the page is one file with no build
step, so its rendering logic is checked by running the script in a stub DOM and
reading what it would put on the page -- the "已坐" column, the progress bar and the
sit notes appear only in the rooms of ``sit.rooms`` (design.md 0), and the banner
only shows the alerts of those rooms.  Skipped when node is not installed."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "dashboard" / "index.html"

HARNESS = r"""
const fs = require("fs"), vm = require("vm");
const html = fs.readFileSync(process.argv[2], "utf8");
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const ctx2d = new Proxy({}, { get: (t, k) => (k in t ? t[k] : () => {}), set: (t, k, v) => { t[k] = v; return true; } });
const stub = () => new Proxy(
  { style: {}, hidden: false, textContent: "", innerHTML: "", className: "", disabled: false, lastHtml: "", children: [],
    classList: { toggle() {}, add() {}, remove() {} } },
  { get: (t, k) => {
      if (k in t) return t[k];
      if (k === "querySelector") return () => stub();
      if (k === "getContext") return () => ctx2d;
      if (k === "appendChild" || k === "removeChild" || k === "addEventListener") return () => {};
      if (k === "value") return "";
      return undefined;
    },
    set: (t, k, v) => { t[k] = v; return true; } });
const sandbox = {
  document: { getElementById: () => stub() },
  location: { protocol: "http:", host: "127.0.0.1:8000" },
  fetch: () => new Promise(() => {}),
  WebSocket: class { addEventListener() {} send() {} close() {} },
  setInterval: () => 0, setTimeout: () => 0, requestAnimationFrame: () => 0,
  Chart: class { update() {} destroy() {} },
  localStorage: { getItem: () => null, setItem: () => {} },
  console,
};
vm.createContext(sandbox);
vm.runInContext(script, sandbox);                              // the page's script, as the browser would run it
// Its functions live in that context: the scenarios run there too and hand back JSON.
const result = vm.runInContext(`
const out = {};
const person = { id: 1, posture: "sitting", motion: "still", location: "other", box: [10, 10, 90, 200], kps: [],
                 sit_s: 120, sit_break_s: null, sit_alert: null, held: false };
function statusOf(cfg, extra) {
  return Object.assign({ rooms: { room1: { state: "present", persons: [person], unclocked: false, dwell_s: 120 },
                                   room2: { state: "present", persons: [person], unclocked: false, dwell_s: 120 } },
                         sit_alerts: [], power: { power: "on" }, server: { control: true }, config: cfg }, extra || {});
}
function pageOf(cfg, extra) {
  const st = statusOf(cfg, extra);
  renderRoom(views.room1, st);
  renderRoom(views.room2, st);
  return { room1: views.room1.persons.innerHTML, room2: views.room2.persons.innerHTML,
           alerts: shownAlerts(st).map((a) => a.room) };
}
const base = { "sit.min_s": 1800, "sit.break_s": 20, person_lost_s: 2 };
out.default = pageOf(base);                                    // sit.rooms not given: room1 only
out.both = pageOf(Object.assign({}, base, { "sit.rooms": ["room1", "room2"] }));
out.none = pageOf(Object.assign({}, base, { "sit.rooms": [] }));
out.string = pageOf(Object.assign({}, base, { "sit.rooms": "room2" }));
const alert2 = { room: "room2", person_id: 1, t_fired: 1.5, sit_s: 1800, min_s: 1800, acknowledged: false };
out.defaultWithRoom2Alert = pageOf(base, { sit_alerts: [alert2] });
out.bothWithRoom2Alert = pageOf(Object.assign({}, base, { "sit.rooms": ["room1", "room2"] }), { sit_alerts: [alert2] });
JSON.stringify(out);`, sandbox);
process.stdout.write(String(result));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node to run the page's script")
def test_the_sit_column_notes_and_banner_follow_sit_rooms():
    import tempfile
    with tempfile.TemporaryDirectory() as d:               # pytest's tmp_path is not writable on this machine
        harness = Path(d) / "harness.js"
        harness.write_text(HARNESS, encoding="utf-8")
        r = subprocess.run([shutil.which("node"), str(harness), str(PAGE)], capture_output=True, timeout=60)
    assert r.returncode == 0, r.stderr.decode("utf-8", "replace")
    out = json.loads(r.stdout.decode("utf-8"))

    def sit_shown(html):
        return "已坐" in html and "class='bar'" in html and "连续坐着" in html

    assert sit_shown(out["default"]["room1"]) and not sit_shown(out["default"]["room2"])    # room2 keeps posture and motion
    assert "姿态" in out["default"]["room2"] and "动静" in out["default"]["room2"] and "已坐" not in out["default"]["room2"]
    assert sit_shown(out["both"]["room1"]) and sit_shown(out["both"]["room2"])
    assert not sit_shown(out["none"]["room1"]) and not sit_shown(out["none"]["room2"])
    assert not sit_shown(out["string"]["room1"]) and sit_shown(out["string"]["room2"])     # "room2" as a string
    assert out["defaultWithRoom2Alert"]["alerts"] == []                                     # not judged there: no banner
    assert out["bothWithRoom2Alert"]["alerts"] == ["room2"]
