#!/usr/bin/env bash
# Run FROM the PC (Git Bash): push a_edge/, common/ and the person detector to
# the Raspberry Pi (device A, room 1), and start / stop / query the streamer.
# The same shape as scripts/deploy_x3.sh; nothing is installed on the Pi -- the
# streamer runs with the interpreter pi_python points at (config.local.json).
#
#   bash scripts/deploy_pi.sh                      # sync a_edge/ common/ models/detect.tflite
#   bash scripts/deploy_pi.sh --start [args ...]   # sync + start the streamer detached, with a pidfile
#   bash scripts/deploy_pi.sh --stop               # stop the streamer: STOPPED / STILL
#   bash scripts/deploy_pi.sh --status             # RUNNING / STOPPED
#   bash scripts/deploy_pi.sh --run <cmd ...>      # sync + run <cmd> inside PI_DIR (foreground)
#
# --start runs `python -m a_edge.edge_main` with the given arguments, e.g.
#   bash scripts/deploy_pi.sh --start --source camera --mode raw --bind tcp://0.0.0.0:5555
# The log goes to edge.log under PI_DIR, the pid to edge.pid.  A streamer that
# is already running is stopped first (in its own ssh call: the start command's
# own command line contains the pattern pkill looks for).
#
# The Pi's address / user / key are NOT in this repo: they come from
# config.local.json (copy config.example.json) or from the PI_* variables.
set -euo pipefail
export MSYS_NO_PATHCONV=1     # Git Bash would rewrite /home/... arguments
cd "$(dirname "$0")/.."       # repo root

PY=.venv/Scripts/python
[[ -x "$PY" ]] || PY=python
# PI_* values from config.local.json; an already-exported variable still wins
eval "$("$PY" -c "from common.config import shell_exports; print(shell_exports('pi_'))")"
: "${PI_USER:?not set: fill config.local.json (see config.example.json) or export PI_USER}"
: "${PI_HOST:?not set: fill config.local.json (see config.example.json) or export PI_HOST}"
: "${PI_KEY:?not set: fill config.local.json (see config.example.json) or export PI_KEY}"
PI_DIR="${PI_DIR:-edge_trio}"                 # relative to the Pi's home, or absolute
case "$PI_DIR" in
    /*) REMOTE_DIR="$PI_DIR" ;;
    *)  REMOTE_DIR="~/$PI_DIR" ;;             # the remote shell expands the ~
esac
: "${PI_PYTHON:?not set: fill config.local.json (pi_python, the interpreter on the Pi) or export PI_PYTHON}"
SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=5 -o ServerAliveCountMax=3
           -o IdentitiesOnly=yes -i "$PI_KEY")
TARGET="$PI_USER@$PI_HOST"

sync_pi() {
    echo ">> syncing a_edge/ common/ models/detect.tflite to $TARGET:$PI_DIR"
    tar -cf - --exclude=__pycache__ --exclude='*.pyc' a_edge common models/detect.tflite \
        | ssh "${SSH_OPTS[@]}" "$TARGET" "mkdir -p $REMOTE_DIR && tar -C $REMOTE_DIR -xf -"
}

# The streamer's process name for pgrep / pkill.  The [.] keeps the pattern from
# matching the ssh command's own remote shell, whose command line carries the
# same text.  Commands are built in variables: a quote inside "..." is literal.
PATTERN="edge[.]edge_main"
STATUS_CMD="pgrep -af '$PATTERN' || echo STOPPED"
STOP_CMD="pkill -f '$PATTERN'; sleep 1; pgrep -f '$PATTERN' >/dev/null && echo STILL || echo STOPPED"
PREKILL_CMD="pkill -f '$PATTERN' >/dev/null 2>&1; sleep 0.5; true"

start_streamer() {
    # a stale or hand-started streamer goes first, in its own ssh call
    timeout 30 ssh "${SSH_OPTS[@]}" "$TARGET" "$PREKILL_CMD" || true
    # detached from the ssh session (setsid, no stdin, output in edge.log); the
    # pid goes to edge.pid, and the process is checked 2 s later.  The ssh is
    # given 30 s: once (2026-12-22) the session stayed open after the streamer
    # had started fine, and a hanging ssh is worse than a missing "RUNNING".
    START_CMD="cd $REMOTE_DIR && { setsid nohup $PI_PYTHON -m a_edge.edge_main $* > edge.log 2>&1 < /dev/null & echo \$! > edge.pid; sleep 2; kill -0 \$(cat edge.pid) 2>/dev/null && echo RUNNING || echo FAILED; }"
    if timeout 30 ssh "${SSH_OPTS[@]}" "$TARGET" "$START_CMD"; then
        :
    else
        echo "ssh did not come back cleanly; check with: bash scripts/deploy_pi.sh --status" >&2
    fi
    echo "log: $REMOTE_DIR/edge.log, pid: $REMOTE_DIR/edge.pid"
}

MODE="${1:-}"
case "$MODE" in
    --stop)
        ssh "${SSH_OPTS[@]}" "$TARGET" "$STOP_CMD"
        ;;
    --status)
        ssh "${SSH_OPTS[@]}" "$TARGET" "$STATUS_CMD"
        ;;
    --start)
        shift
        sync_pi
        start_streamer "$@"
        ;;
    --run)
        shift
        sync_pi
        echo ">> running on the Pi: $*"
        ssh "${SSH_OPTS[@]}" "$TARGET" "cd $REMOTE_DIR && $*"
        ;;
    "")
        sync_pi
        echo "deploy_pi: done. Next:"
        echo "  bash scripts/deploy_pi.sh --start --source camera --mode raw --bind tcp://0.0.0.0:5555"
        echo "  bash scripts/deploy_pi.sh --status | --stop"
        ;;
    *)
        echo "unknown option: $MODE" >&2
        exit 2
        ;;
esac
