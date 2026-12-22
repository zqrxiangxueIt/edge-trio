#!/usr/bin/env python3
"""Block until the wall clock is plausible, for at most TIMEOUT_S seconds.

Used as ExecStartPre of tailscaled: starting it on the boot-default clock
(2025-06) makes it log "certificate is not yet valid" and loop on login errors.
Always exits 0 -- if the clock never becomes plausible Tailscale cannot work
anyway, but the service itself should still start for the LAN.
"""
import sys
import time

TIMEOUT_S = 150
sys.path.insert(0, "/usr/local/sbin")
from boot_time_sync import plausible_epoch  # noqa: E402

end = time.monotonic() + TIMEOUT_S
while time.time() < plausible_epoch() and time.monotonic() < end:
    time.sleep(1)
sys.exit(0)
