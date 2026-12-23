"""The decisions of scripts/x3_setup/wifi-guard.sh, run under sh with stand-ins for the
commands it uses on the board (nmcli, iw, iwconfig, ping, reboot).

The script is the X3's lifeline after a power cut, so its branches are exercised here:
healthy, on the wrong cell, unassociated, every radio unassociated (reboot), lossy for
many minutes (bounce, then demotion of the USB radio), and a configured USB radio whose
driver did not load.  Time is simulated by writing the script's own state files.
"""
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import pytest

SCRIPT = os.path.join(os.path.dirname(__file__), "..", "scripts", "x3_setup", "wifi-guard.sh")
CELL_24, CELL_5 = "02:00:00:00:00:ea", "02:00:00:00:00:ec"

STUBS = {
    "nmcli": """#!/bin/sh
echo "nmcli $*" >> "$STUB/nmcli.log"
exit 0
""",
    # iw dev <if> link: the link text of that interface, or nothing when it is not associated
    "iw": """#!/bin/sh
[ "$1" = dev ] && [ "$3" = link ] || exit 0
[ -f "$STUB/link-$2" ] && cat "$STUB/link-$2"
exit 0
""",
    "iwconfig": """#!/bin/sh
echo "$1  IEEE 802.11  ESSID:net"
echo "          Link Quality=92/100  Signal level=-45 dBm"
echo "          Tx excessive retries:0  Invalid misc:0   Missed beacon:0"
""",
    # ping -I <if> -c 10 ... <gw>: the loss of that interface, from $STUB/loss-<if> (percent, 0 if absent)
    "ping": """#!/bin/sh
n=10; recv=$(( n * (100 - $(cat "$STUB/loss-$2" 2>/dev/null || echo 0)) / 100 ))
echo "$n packets transmitted, $recv received, $(( (n - recv) * 100 / n ))% packet loss, time 1802ms"
""",
    "reboot": """#!/bin/sh
echo "$(date +%s)" >> "$STUB/rebooted"
""",
    # the script cuts every nmcli call off with `timeout -k 5 30`: here just run the command
    "timeout": """#!/bin/sh
shift 3
exec "$@"
""",
    # iptables / ip6tables stand-ins (same text under both names): -C checks, -I adds, -D removes;
    # the rules of each live in $STUB/rules.<name>, every call is logged to $STUB/iptables.log.
    # -I carries a rule number after the chain ("INPUT 1 -i …") which the stored rule must not keep.
    "iptables": """#!/bin/sh
me=$(basename "$0"); cmd=$1; shift; key="$*"; f="$STUB/rules.$me"
echo "$me $cmd $key" >> "$STUB/iptables.log"; touch "$f"
case "$cmd" in
    -C) grep -Fxq -- "$key" "$f" ;;
    -I) echo "$key" | sed -E 's/^INPUT [0-9]+ /INPUT /' >> "$f" ;;
    -D) grep -Fxv -- "$key" "$f" > "$f.tmp"; mv "$f.tmp" "$f" ;;
esac
""",
}
STUBS["ip6tables"] = STUBS["iptables"]


def posix_shell():
    """Git's sh and the directory of its tools (sed, awk, ...), or (None, None).
    By name, `sh` resolves to the WSL shim in System32 on this machine, which cannot see the
    project's paths; and a plain Windows PATH has none of the tools the script calls."""
    sh = shutil.which("sh")
    tools = None
    git = shutil.which("git")
    if git:
        usr_bin = os.path.join(os.path.dirname(os.path.dirname(git)), "usr", "bin")
        candidate = os.path.join(usr_bin, "sh.exe")
        if os.path.exists(candidate):
            sh, tools = candidate, usr_bin
    if sh is None or ("\\system32\\" in sh.lower()) or not os.path.exists(sh):
        return None, None
    return sh, tools


@pytest.fixture
def guard():
    sh, tools = posix_shell()
    if sh is None:
        pytest.skip("needs Git's sh to run the script")

    class Guard:
        def __init__(self, root):
            self.sh = sh
            self.tools = tools
            self.stubs = root / "stubs"
            self.stubs.mkdir()
            for name, text in STUBS.items():
                f = self.stubs / name
                f.write_text(text, newline="\n")
                f.chmod(0o755)
            self.run_dir, self.state, self.sysnet = root / "run", root / "state", root / "sys" / "class" / "net"
            self.log, self.trace = root / "guard.log", root / "link.log"
            for d in (self.run_dir, self.state, self.sysnet / "wlan0", self.sysnet / "wlxusb"):
                d.mkdir(parents=True)
            self.conf = root / "wifi-guard.conf"
            self.configure()

        def configure(self, usb=True):
            lines = [f'CON="home"', f'GOOD="{CELL_24}"', 'GW="192.0.2.1"']       # 192.0.2.0/24 is the documentation range
            if usb:
                lines += ['IF2="wlxusb"', 'CON2="usb-wifi"', f'GOOD2="{CELL_5}"', 'BAND2="a"']
            self.conf.write_text("\n".join(lines) + "\n", newline="\n")
            self.link("wlan0", CELL_24)
            if usb:
                self.link("wlxusb", CELL_5)

        def link(self, ifname, cell, signal=-45):
            (self.stubs / f"link-{ifname}").write_text(
                f"Connected to {cell.upper()} (on {ifname})\n\tfreq: 2462\n\tsignal: {signal}.00 dBm\n"
                "\ttx bitrate: 180.0 MBit/s\n\trx bitrate: 180.0 MBit/s\n", newline="\n")

        def unlink(self, ifname):
            (self.stubs / f"link-{ifname}").unlink(missing_ok=True)

        def loss(self, ifname, percent):
            (self.stubs / f"loss-{ifname}").write_text(str(percent), newline="\n")

        def seed(self, ifname, name, value):
            d = self.run_dir / ifname
            d.mkdir(parents=True, exist_ok=True)
            (d / name).write_text(str(value), newline="\n")

        def age(self, ifname, name, seconds):
            """Make a timestamp the script wrote `seconds` older (time passes between two runs)."""
            f = self.run_dir / ifname / name
            self.seed(ifname, name, int(f.read_text()) - seconds)

        def run(self, times=1):
            env = dict(os.environ)
            env["PATH"] = os.pathsep.join([str(self.stubs)] + ([self.tools] if self.tools else []) + [env["PATH"]])
            env.update(STUB=str(self.stubs), WIFI_GUARD_CONF=str(self.conf), WIFI_GUARD_RUN=str(self.run_dir),
                       WIFI_GUARD_LOG=str(self.log), WIFI_GUARD_TRACE=str(self.trace),
                       WIFI_GUARD_STATE=str(self.state), SYSNET=str(self.sysnet))
            for _ in range(times):
                r = subprocess.run([self.sh, SCRIPT], env=env, capture_output=True, text=True, timeout=60)
                assert r.returncode == 0, r.stderr

        def calls(self):
            f = self.stubs / "nmcli.log"
            return f.read_text().splitlines() if f.exists() else []

        def firewall(self):                               # the -I / -D calls only (the -C checks are noise)
            f = self.stubs / "iptables.log"
            return [c for c in (f.read_text().splitlines() if f.exists() else []) if " -I " in c or " -D " in c]

        def log_lines(self):
            return self.log.read_text().splitlines() if self.log.exists() else []

        def trace_lines(self):
            return self.trace.read_text().splitlines() if self.trace.exists() else []

        def reboots(self):
            f = self.stubs / "rebooted"
            return len(f.read_text().splitlines()) if f.exists() else 0

    # tempfile instead of pytest's tmp_path: the default basetemp is not writable on this machine
    # (the same note is in test_app.py)
    with tempfile.TemporaryDirectory(prefix="edge3 wifi-guard ") as work:
        yield Guard(Path(work))


def test_healthy_radios_are_left_alone_and_traced(guard):
    guard.run(3)
    assert guard.calls() == []
    assert guard.reboots() == 0
    assert [line for line in guard.log_lines() if "blocking Tailscale's port" not in line] == []   # only the firewall rule's line
    lines = guard.trace_lines()
    assert len(lines) == 6                                   # one line per radio per run
    assert all(f"wlan0 {CELL_24} " in line for line in lines[0::2])
    assert all(f"wlxusb {CELL_5} " in line for line in lines[1::2])
    assert "sig=-45" in lines[0] and "lq=92" in lines[0] and "miss=0" in lines[0]


def test_backup_radio_unassociated_is_reactivated_and_never_reboots_while_usb_is_up(guard):
    guard.unlink("wlan0")
    guard.run(8)
    ups = [c for c in guard.calls() if c == "nmcli con up home"]
    assert ups == ["nmcli con up home"] * 2       # on the 1st and the 4th minute
    assert sum("802-11-wireless.bssid  connection.autoconnect-retries -1" in c for c in guard.calls()) == 1   # unpin on the 4th
    assert guard.reboots() == 0
    assert sum(line.endswith("wlan0 not-associated") for line in guard.trace_lines()) == 8
    assert "wlxusb" not in " ".join(guard.log_lines())                     # nothing done to the USB radio
    assert not any("usb-wifi" in c for c in guard.calls())


def test_usb_radio_unassociated_is_reactivated_and_the_board_stays_on(guard):
    guard.unlink("wlxusb")
    guard.run(8)
    assert [c for c in guard.calls() if c == "nmcli con up usb-wifi"] == ["nmcli con up usb-wifi"] * 2
    assert guard.reboots() == 0


def test_radio_that_stays_down_is_nudged_every_fifteen_minutes(guard):
    guard.unlink("wlxusb")
    for minutes in (14, 27, 29):                              # the 15th and the 30th minute, not the 28th
        guard.seed("wlxusb", "fail", minutes)
        guard.run(1)
    assert guard.calls().count("nmcli con up usb-wifi") == 2
    assert any("not associated for 30 minutes" in line for line in guard.log_lines())


def test_every_radio_unassociated_reboots_after_seven_minutes_at_most_twice(guard):
    guard.unlink("wlan0")
    guard.unlink("wlxusb")
    guard.run(6)
    assert guard.reboots() == 0
    guard.run(1)
    assert guard.reboots() == 1                             # the 7th minute
    guard.run(1)
    assert guard.reboots() == 2                             # still down after a reboot: once more
    before = len(guard.calls())
    guard.run(1)
    assert guard.reboots() == 2                             # never a third time within six hours
    assert any("already rebooted twice" in line for line in guard.log_lines())
    unpins = [c for c in guard.calls()[before:] if c.startswith("nmcli con modify") and len(c.split()) == 6]
    assert {c.split()[3] for c in unpins} == {"home", "usb-wifi"}   # everything unpinned instead
    assert guard.calls()[before:].count("nmcli con up home") == 1 and guard.calls()[before:].count("nmcli con up usb-wifi") == 1
    assert (guard.state / "wifi-guard.reboots").read_text().strip() == "2"


def test_single_radio_mode_reboots_when_wlan0_is_down_seven_minutes(guard):
    guard.configure(usb=False)
    guard.unlink("wlan0")
    guard.run(7)
    assert guard.reboots() == 1


def test_configured_usb_radio_without_driver_is_ignored(guard):
    shutil.rmtree(guard.sysnet / "wlxusb")
    guard.run(2)
    assert guard.calls() == [] and guard.reboots() == 0
    assert all("wlxusb" not in line for line in guard.trace_lines())
    guard.unlink("wlan0")
    guard.run(7)
    assert guard.reboots() == 1                            # wlan0 is then the only radio that counts


def test_radio_on_the_wrong_cell_is_pinned_at_most_twice_an_hour(guard):
    guard.link("wlan0", CELL_5)                            # the access point moved it to 5 GHz
    guard.run(2)
    calls = guard.calls()
    assert calls[0] == f"nmcli con modify home 802-11-wireless.band bg 802-11-wireless.bssid {CELL_24} connection.autoconnect-retries 0"
    assert calls[1] == "nmcli con up home"
    assert len(calls) == 2                                 # the second run came too soon to act again
    guard.age("wlan0", "last", 130)
    guard.run(1)
    assert guard.calls().count("nmcli con up home") == 2       # attempt 2
    guard.age("wlan0", "last", 130)
    guard.run(1)
    assert guard.calls().count("nmcli con up home") == 2       # then it leaves the link alone
    assert any("two pin attempts" in line and "next hour" in line for line in guard.log_lines())
    assert guard.reboots() == 0


def test_usb_radio_is_pinned_to_its_band(guard):
    guard.link("wlxusb", CELL_24)
    guard.run(1)
    assert f"nmcli con modify usb-wifi 802-11-wireless.band a 802-11-wireless.bssid {CELL_5} connection.autoconnect-retries 0" in guard.calls()
    assert "nmcli con up usb-wifi" in guard.calls()


def test_lossy_radio_is_counted_every_minute_and_bounced_on_the_fifth(guard):
    guard.loss("wlan0", 40)
    guard.run(4)
    assert guard.calls() == []
    guard.run(1)
    assert guard.calls() == ["nmcli con up home"]
    assert any("lossy for 5 minutes (40% now)" in line for line in guard.log_lines())
    guard.run(4)
    guard.age("wlan0", "last", 130)                              # the 10th minute, more than 2 minutes later
    guard.run(1)
    assert guard.calls() == ["nmcli con up home"] * 2
    assert not any("route-metric" in c for c in guard.calls())      # the backup radio is never demoted


def test_usb_radio_still_lossy_after_two_bounces_is_demoted(guard):
    guard.seed("wlxusb", "bad", 14)                         # bounced on the 5th and the 10th minute already
    guard.seed("wlxusb", "last", int(time.time()) - 200)
    guard.loss("wlxusb", 100)
    guard.run(1)                                            # the 15th lossy minute
    assert guard.calls() == ["nmcli con modify usb-wifi ipv4.route-metric 700 ipv6.route-metric 700"]
    assert any("demoting it" in line and "wlan0 carries the traffic" in line for line in guard.log_lines())
    guard.run(10)                                           # stays lossy: demoted once, not once a minute
    assert guard.calls().count("nmcli con modify usb-wifi ipv4.route-metric 700 ipv6.route-metric 700") == 1


def test_demotion_waits_for_the_two_minute_spacing_and_happens_once(guard):
    guard.seed("wlxusb", "bad", 14)
    guard.seed("wlxusb", "last", int(time.time()))          # a bounce was moments ago: not yet
    guard.loss("wlxusb", 100)
    guard.run(1)
    assert guard.calls() == []
    guard.age("wlxusb", "last", 130)
    guard.run(1)                                            # the 16th lossy minute, more than 2 minutes later
    assert guard.calls() == ["nmcli con modify usb-wifi ipv4.route-metric 700 ipv6.route-metric 700"]
    guard.age("wlxusb", "last", 130)
    guard.run(1)
    assert len(guard.calls()) == 1


def test_demoted_radio_keeps_being_re_associated_every_ten_minutes(guard):
    guard.seed("wlxusb", "bad", 19)                         # demoted on the 15th minute already
    guard.seed("wlxusb", "demoted", 1)
    guard.seed("wlxusb", "last", int(time.time()) - 200)
    guard.loss("wlxusb", 100)
    guard.run(3)                                            # the 20th, 21st and 22nd lossy minute
    assert [c for c in guard.calls() if c.startswith("nmcli con modify")] == []      # demoted once, never again
    assert guard.calls().count("nmcli con up usb-wifi") == 1                          # a bounce on the 20th


def test_radio_back_in_range_resets_its_unassociated_count(guard):
    guard.unlink("wlxusb")
    guard.run(3)
    assert (guard.run_dir / "wlxusb" / "fail").read_text().strip() == "3"
    guard.link("wlxusb", CELL_5)
    guard.run(1)
    assert (guard.run_dir / "wlxusb" / "fail").read_text().strip() == "0"


def test_pin_attempts_resume_after_an_hour(guard):
    guard.link("wlan0", CELL_5)
    guard.run(1)
    for _ in range(2):                                      # two more spaced runs: attempt 2, then giving up
        guard.age("wlan0", "last", 130)
        guard.run(1)
    ups = guard.calls().count("nmcli con up home")
    guard.age("wlan0", "last", 130)
    guard.run(1)
    assert guard.calls().count("nmcli con up home") == ups       # still left alone
    guard.age("wlan0", "giveup", 3601)                      # an hour later, and again more than 2 minutes after the last run
    guard.age("wlan0", "hour", 3601)
    guard.age("wlan0", "last", 130)
    guard.run(1)
    assert guard.calls().count("nmcli con up home") == ups + 1   # attempt 1 of the new hour


def test_missing_configuration_is_logged_once_and_never_reboots(guard):
    guard.conf.write_text('GW="192.0.2.1"\n', newline="\n")
    guard.run(3)
    assert not any("con up" in c or "con modify" in c for c in guard.calls()) and guard.reboots() == 0
    assert len(guard.log_lines()) == 1 and "nothing to guard" in guard.log_lines()[0]


TS_RULE = "-i wlan0 -p udp --dport 41641 -j DROP"


def test_tailscales_port_on_the_built_in_radio_is_blocked_once_usb_proved_itself(guard):
    guard.run(2)
    assert guard.firewall() == []                       # not before the USB radio has been healthy for 3 minutes
    guard.run(3)
    assert guard.firewall() == [f"iptables -I INPUT 1 {TS_RULE}", f"ip6tables -I INPUT 1 {TS_RULE}"]
    assert any("blocking Tailscale's port on wlan0" in line for line in guard.log_lines())


def test_the_block_is_lifted_the_minute_usb_is_not_healthy_and_made_again_later(guard):
    guard.run(3)
    guard.unlink("wlxusb")
    guard.run(1)
    assert guard.firewall()[2:] == [f"iptables -D INPUT {TS_RULE}", f"ip6tables -D INPUT {TS_RULE}"]
    assert any("open again" in line for line in guard.log_lines())
    guard.run(2)                                        # still down: nothing repeated
    assert len(guard.firewall()) == 4
    guard.link("wlxusb", CELL_5)
    guard.run(3)                                        # healthy again for 3 minutes
    assert guard.firewall()[4:] == [f"iptables -I INPUT 1 {TS_RULE}", f"ip6tables -I INPUT 1 {TS_RULE}"]


def test_lossy_usb_radio_lifts_the_block_too(guard):
    guard.run(3)
    guard.loss("wlxusb", 60)                            # associated, but not healthy
    guard.run(1)
    assert guard.firewall()[2:] == [f"iptables -D INPUT {TS_RULE}", f"ip6tables -D INPUT {TS_RULE}"]


def test_single_radio_mode_never_touches_the_firewall(guard):
    guard.configure(usb=False)
    guard.run(4)
    assert guard.firewall() == []


def test_recovered_radio_resets_its_lossy_count(guard):
    guard.seed("wlxusb", "bad", 12)
    guard.seed("wlxusb", "demoted", 1)
    guard.run(1)                                             # 0 % loss now
    assert (guard.run_dir / "wlxusb" / "bad").read_text().strip() == "0"
    assert (guard.run_dir / "wlxusb" / "demoted").read_text().strip() == "0"
    assert guard.calls() == []
