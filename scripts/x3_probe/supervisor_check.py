"""Board-only check of b_edge/bpu.py's process handling and of bpu_server's
stream handling (design.md 4.2-4.3).

    python3 scripts/x3_probe/supervisor_check.py

Runs on the X3 with bpu_server built.  Prints PASS/FAIL per item, exit code 0
only when all pass.  Three groups:

A. bpu_server protocol (the real binary and model, driven over its pipes): an
   INFER that is rejected before any inference (no model loaded, bad stride)
   still consumes its payload, so the next request is answered normally; a
   malformed INFER line is answered with an error and the process exits 1
   instead of reading the payload as a command.
B. BpuSupervisor with the real server: one server per core answers; a killed
   server makes server(core) raise, then comes back after restart_delay_s with
   restarts == 1; a second supervisor refuses to start; stop() and a bridge
   that exits hard (os._exit) leave no bpu_server behind.
C. BpuSupervisor against a stand-in server (a Python script steered through a
   file): a child that never answers LOAD or INFER is killed at the timeout; a
   relaunch that keeps failing is retried every delay until it works; start()
   works again after a failed start().
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from b_edge import bpu, nv12  # noqa: E402

FRAME = ROOT / "b_edge" / "selftest_data" / "curl_a_03.jpg"
FAKE_SERVER = r'''#!/usr/bin/env python3
"""Stand-in for bpu_server.  Behaviour = contents of the file named by FAKE_MODE:
ok | hang_load | fail_load | hang_infer.  Every launch appends a line to FAKE_COUNT."""
import os, sys, time
def mode():
    try:
        return open(os.environ["FAKE_MODE"]).read().strip()
    except OSError:
        return "ok"
with open(os.environ["FAKE_COUNT"], "a") as f:
    f.write("%.3f\n" % time.time())
stdin = sys.stdin.buffer
out = sys.stdout.buffer
line = stdin.readline()
if not line.startswith(b"LOAD"):
    sys.exit(1)
if mode() == "hang_load":
    time.sleep(3600)
if mode() == "fail_load":
    sys.stderr.write("fake: LOAD fails on purpose\n")
    sys.exit(1)
out.write(b'{"ok":true,"core":0,"outputs":[],"input":{"shape":[1,3,544,960]}}\n')
out.flush()
while True:
    line = stdin.readline()
    if not line or line.startswith(b"QUIT"):
        sys.exit(0)
    if line.startswith(b"INFER"):
        stdin.read(int(line.split()[4]))          # the payload
        if mode() == "hang_infer":
            time.sleep(3600)
        out.write(b'{"ms":1.0,"prep_ms":0.1,"decode_ms":0.1,"read_ms":0.1,"since_cmd_ms":1.2,'
                  b'"boxes":[],"kps":[]}\n')
        out.flush()
'''


def count_servers() -> int:
    return len(bpu.list_servers())


def zombies() -> list:
    out = subprocess.run(["ps", "-eo", "pid,stat,comm"], capture_output=True, text=True).stdout
    return [line for line in out.splitlines() if line.split()[-1:] == ["bpu_server"] and " Z" in line]


def main() -> int:
    results = []

    def report(name, passed, detail=""):
        results.append(bool(passed))
        print(f"[{'PASS' if passed else 'FAIL'}] {name} {detail}", flush=True)

    def wait_until(pred, timeout, step=0.05):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if pred():
                return True
            time.sleep(step)
        return pred()

    img = cv2.imread(str(FRAME))
    frame, _, _, _ = nv12.to_nv12(img, 960, 544)
    payload = frame.tobytes()
    import fcntl
    F_SETPIPE_SZ = 1031

    # ------------------------------------------------------------ A. protocol
    proc = subprocess.Popen([bpu.DEFAULT_EXE], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, bufsize=0)
    fcntl.fcntl(proc.stdin.fileno(), F_SETPIPE_SZ, 1 << 20)

    def talk(command: bytes, payload: bytes = b"") -> bytes:
        proc.stdin.write(command + b"\n")
        if payload:
            proc.stdin.write(payload)
        proc.stdin.flush()
        return proc.stdout.readline()

    try:
        r1 = talk(b"INFER 960 544 960 %d" % len(payload), payload)
        report("A. INFER before LOAD is refused", r1.startswith(b'{"error":"no model loaded"}'),
               r1[:60].decode(errors="replace"))
        r2 = talk(f"LOAD {bpu.body_model_path()} 0".encode())
        report("A. LOAD after a rejected INFER succeeds (stream still aligned)", b'"ok":true' in r2,
               r2[:50].decode(errors="replace"))
        r3 = talk(b"INFER 960 544 959 %d" % len(payload), payload)
        report("A. INFER with a bad stride is refused", r3.startswith(b'{"error":"INFER: bytes'),
               r3[:70].decode(errors="replace"))
        r4 = talk(b"INFER 960 544 960 %d" % len(payload), payload)
        report("A. a valid INFER after a rejected one is answered (payload was consumed)",
               r4.startswith(b'{"ms":') and b'"boxes":[' in r4, r4[:40].decode(errors="replace"))
        r5 = talk(b"INFO")
        report("A. INFO still answers", b'"ok":true' in r5)
        proc.stdin.write(b"INFER 960 544\n" + payload[:300])
        proc.stdin.flush()
        r6 = proc.stdout.readline()
        try:
            rc = proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            rc = None
        report("A. a malformed INFER line gets an error and the server exits 1",
               r6.startswith(b'{"error":"usage: INFER') and rc == 1,
               f"exit={rc} reply={r6[:40].decode(errors='replace')!r}")
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
    time.sleep(0.3)
    report("A. no bpu_server left, none zombified, after the protocol group",
           count_servers() == 0 and not zombies(), f"(left: {count_servers()})")

    # ------------------------------------------------------- B. real supervisor
    sup = bpu.BpuSupervisor(restart_delay_s=0.5)
    try:
        sup.start()
        report("B. both cores loaded", all(sup.alive(c) for c in (0, 1)))
        for core in (0, 1):
            boxes, kps = sup.server(core).infer_body(frame)
            report(f"B. core {core} answers INFER", len(boxes) >= 1 and kps.shape[1:] == (19, 3),
                   f"{len(boxes)} persons, {sup.server(core).last_stats['ms']:.1f} ms")
        mine = {sup.server(c)._proc.pid for c in (0, 1)}
        report("B. two servers on the board, both ours", count_servers() == 2, f"(list_servers: {count_servers()})")

        old = sup.server(1)
        old._proc.kill()
        wait_until(lambda: not sup.alive(1), 5)
        time.sleep(0.2)
        try:
            sup.server(1)
            report("B. server(1) raises while the core is down", False)
        except bpu.BpuError:
            report("B. server(1) raises while the core is down", True)
        try:
            old.infer_body(frame)
            report("B. the old object refuses INFER", False)
        except bpu.BpuError:
            report("B. the old object refuses INFER", True)
        wait_until(lambda: sup.alive(1), 10)
        new = sup.server(1)
        report("B. core 1 came back", new is not old and sup.alive(1), f"restarts={sup.restarts}")
        report("B. restarts counted once", sup.restarts == 1, f"restarts={sup.restarts}")
        boxes, _ = new.infer_body(frame)
        report("B. the new server answers INFER", len(boxes) >= 1)
        report("B. core 0 was untouched", sup.server(0)._proc.pid in mine)

        try:
            bpu.BpuSupervisor().start()
            report("B. a second supervisor refuses to start", False)
        except bpu.BpuError as e:
            report("B. a second supervisor refuses to start", "already running" in str(e), str(e)[:70])
        report("B. the second supervisor started nothing", count_servers() == 2, f"(left: {count_servers()})")
    finally:
        sup.stop()
    time.sleep(0.5)
    report("B. stop() leaves no bpu_server, none zombified",
           count_servers() == 0 and not zombies(), f"(left: {count_servers()}, zombies: {len(zombies())})")

    code = (
        "import os, sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from b_edge import bpu\n"
        "bpu.BpuSupervisor().start()\n"
        "print('started', flush=True)\n"
        "os._exit(0)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
    time.sleep(1.0)
    report("B. servers die with a bridge that exits hard", count_servers() == 0, f"(left: {count_servers()})")

    # ------------------------------------------------------- C. stand-in server
    tmp = Path(tempfile.mkdtemp(prefix="fake_bpu_"))
    fake = tmp / "fake_server.py"
    fake.write_text(FAKE_SERVER, encoding="utf-8")
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    mode_file, count_file = tmp / "mode", tmp / "count"
    os.environ["FAKE_MODE"] = str(mode_file)
    os.environ["FAKE_COUNT"] = str(count_file)

    def set_mode(m):
        mode_file.write_text(m, encoding="ascii")

    def launches() -> int:
        return len(count_file.read_text().splitlines()) if count_file.exists() else 0

    try:
        # C1: the child never answers LOAD
        set_mode("hang_load")
        srv = bpu.BpuServer(0, exe=str(fake), load_timeout_s=2.0, infer_timeout_s=2.0)
        t0 = time.monotonic()
        try:
            srv.start()
            report("C1. start() fails when the child never answers LOAD", False)
        except bpu.BpuError as e:
            report("C1. start() fails when the child never answers LOAD", "did not answer" in str(e),
                   f"{time.monotonic() - t0:.1f} s: {e}")
        report("C1. the hung child is gone", not srv.alive and srv._proc is None)
        time.sleep(0.3)
        report("C1. no zombie left", not zombies(), f"zombies: {len(zombies())}")

        # C2: answers LOAD, never INFER; the supervisor must bring it back
        set_mode("ok")
        sup = bpu.BpuSupervisor(exe=str(fake), cores=(0,), restart_delay_s=0.5,
                                load_timeout_s=2.0, infer_timeout_s=2.0)
        try:
            sup.start()
            hung = sup.server(0)
            hung_pid = hung._proc.pid
            set_mode("hang_infer")
            t0 = time.monotonic()
            try:
                hung.infer_body(frame)
                report("C2. infer_body fails when the child never answers INFER", False)
            except bpu.BpuError as e:
                report("C2. infer_body fails when the child never answers INFER", "did not answer" in str(e),
                       f"{time.monotonic() - t0:.1f} s: {e}")
            report("C2. the hung server object is no longer alive", not hung.alive and hung._proc is None)
            report("C2. the hung child was killed and reaped",
                   not Path(f"/proc/{hung_pid}").exists(), f"(pid {hung_pid})")
            set_mode("ok")
            came_back = wait_until(lambda: sup.alive(0) and sup.server(0) is not hung, 8)
            report("C2. the supervisor relaunched it", came_back and sup.restarts == 1,
                   f"restarts={sup.restarts} last_error={sup.last_error}")
            if came_back:
                boxes, _ = sup.server(0).infer_body(frame)
                report("C2. the relaunched server answers INFER", boxes.shape == (0, 5))
        finally:
            sup.stop()

        # C3: a relaunch that keeps failing is retried until it works
        set_mode("ok")
        count_file.unlink(missing_ok=True)
        sup = bpu.BpuSupervisor(exe=str(fake), cores=(0, 1), restart_delay_s=0.5,
                                load_timeout_s=2.0, infer_timeout_s=2.0)
        try:
            sup.start()
            base = launches()
            set_mode("fail_load")
            sup.server(1)._proc.kill()
            waited = wait_until(lambda: launches() >= base + 3, 15)   # first relaunch + two retries
            time.sleep(1.2)
            n = launches()
            report("C3. failed relaunches are retried, not given up", waited and n >= base + 3,
                   f"launches {base} -> {n}, restarts={sup.restarts}, alive(1)={sup.alive(1)}")
            report("C3. the core is reported down with the reason",
                   not sup.alive(1) and sup.last_error is not None, str(sup.last_error)[:80])
            set_mode("ok")
            came_back = wait_until(lambda: sup.alive(1), 8)
            report("C3. the core comes back once the fault is gone",
                   came_back and sup.last_error is None, f"relaunches={launches() - base}")
            report("C3. core 0 was never relaunched", sup.server(0) is not None and launches() - base == sup.restarts,
                   f"relaunches={launches() - base} restarts={sup.restarts}")
        finally:
            sup.stop()

        # C4: start() after a failed start()
        set_mode("fail_load")
        sup = bpu.BpuSupervisor(exe=str(fake), cores=(0, 1), restart_delay_s=0.5,
                                load_timeout_s=2.0, infer_timeout_s=2.0)
        try:
            try:
                sup.start()
                report("C4. start() fails while LOAD fails", False)
            except bpu.BpuError as e:
                report("C4. start() fails while LOAD fails", "exited" in str(e), str(e)[:70])
            time.sleep(0.5)
            live_fakes = [line for line in
                          subprocess.run(["ps", "-eo", "stat,args"], capture_output=True, text=True).stdout.splitlines()
                          if "fake_server.py" in line and " Z" not in line and "ps -eo" not in line]
            report("C4. no child lingers after the failed start()", not live_fakes, f"({len(live_fakes)} left)")
            set_mode("ok")
            t0 = time.monotonic()
            sup.start()
            report("C4. the same supervisor starts once the fault is gone",
                   all(sup.alive(c) for c in (0, 1)), f"{time.monotonic() - t0:.1f} s")
        finally:
            sup.stop()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        os.environ.pop("FAKE_MODE", None)
        os.environ.pop("FAKE_COUNT", None)

    ok = all(results)
    print(f"supervisor_check: {'PASS' if ok else 'FAIL'} ({sum(results)}/{len(results)} items)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
