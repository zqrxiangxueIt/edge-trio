#!/usr/bin/env python3
"""Step the system clock from an NTP server once, at boot.

The RDK X3 has no battery-backed RTC: on every power-on the clock restarts at the
image build date (2025-06), and tailscaled then fails every TLS handshake
("certificate is not yet valid") until the clock is fixed.  ntpd corrects the
clock eventually, but its Ubuntu pool servers answer slowly from China, so this
script does one plain SNTP exchange and steps the clock as soon as the network is
up.  ntpd keeps the fine-tuning afterwards.

Exit status: 0 once the clock is plausible (including "already plausible"),
1 if no server answered within the retry window (the unit restarts on failure).
"""
import os
import socket
import struct
import subprocess
import sys
import time

SERVERS = ["ntp.aliyun.com", "ntp.tencent.com", "ntp.ubuntu.com"]
ATTEMPTS = 40          # tries per server round, WAIT_S apart -> about two minutes
WAIT_S = 3.0
NTP_EPOCH = 2208988800  # 1900-01-01 -> 1970-01-01
STATE_FILE = "/var/lib/tailscale/tailscaled.state"


def plausible_epoch():
    """Smallest wall-clock value (s) that counts as 'not the boot default'."""
    floor = 1767225600    # 2026-01-01
    try:
        # the state file was written under a correct clock: the real time can
        # never be earlier than that (minus a day of slack)
        floor = max(floor, int(os.stat(STATE_FILE).st_mtime) - 86400)
    except OSError:
        pass
    return floor


def query(host):
    """Server time (s since 1970) estimated for 'now', or None."""
    try:
        addr = socket.getaddrinfo(host, 123, socket.AF_INET, socket.SOCK_DGRAM)[0][4]
    except (socket.gaierror, OSError, IndexError):
        return None
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.settimeout(2.5)
    try:
        t1 = time.time()
        s.sendto(b"\x1b" + 47 * b"\0", addr)
        data, _ = s.recvfrom(48)
        t4 = time.time()
    except OSError:
        return None
    finally:
        s.close()
    if len(data) < 48:
        return None
    secs, frac = struct.unpack("!II", data[40:48])
    return secs - NTP_EPOCH + frac / 2 ** 32 + (t4 - t1) / 2


def main():
    floor = plausible_epoch()
    if time.time() >= floor:
        return 0
    deadline = time.monotonic() + ATTEMPTS * WAIT_S
    while time.monotonic() < deadline:
        for host in SERVERS:
            target = query(host)
            if target is not None and target >= floor:
                r = subprocess.run(["date", "-u", "-s", "@%d" % round(target)],
                                   capture_output=True, text=True)
                if r.returncode == 0:
                    print("clock stepped from %s to %d" % (host, round(target)), flush=True)
                    return 0
        time.sleep(WAIT_S)
    print("no NTP server answered within the retry window", file=sys.stderr, flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
