#!/usr/bin/env bash
# Run FROM the PC (Git Bash): push common/, b_edge/ and the probe scripts to
# the RDK X3, build bpu_server there, and optionally run something.
#
#   bash scripts/deploy_x3.sh                   # sync + build
#   bash scripts/deploy_x3.sh --selftest [args] # sync + build + b_edge/selftest_bpu.py, then copy the renders back;
#                                               # exits with the self-test's code (0 all gates passed, 1 a gate
#                                               # failed, 3 gates left unevaluated, 2 could not run)
#   bash scripts/deploy_x3.sh --run <cmd ...>   # sync + build + run <cmd> inside X3_DIR
#   bash scripts/deploy_x3.sh --no-build        # sync only
#   bash scripts/deploy_x3.sh --pull            # copy b_edge/selftest_out*/ back to the PC
#
# The self-test's output directory (--out) is copied back only when it is under
# b_edge/ and named selftest_out*; the record of a run (gates.json) that stays
# on the board is no record.
#
# The board's address / user / key are NOT in this repo: they come from
# config.local.json (copy config.example.json) or from the X3_* env variables.
# Everything lives under X3_DIR on the board; nothing outside it is touched.
# Only common/, b_edge/, pc/activity/, scripts/x3_probe/ and this script are copied.
set -euo pipefail
export MSYS_NO_PATHCONV=1     # Git Bash would rewrite /root/... arguments
cd "$(dirname "$0")/.."       # repo root

PY=.venv/Scripts/python
[[ -x "$PY" ]] || PY=python
# X3_* values from config.local.json; an already-exported variable still wins
eval "$("$PY" -c "from common.config import shell_exports; print(shell_exports('x3_'))")"
: "${X3_USER:?not set: fill config.local.json (see config.example.json) or export X3_USER}"
: "${X3_HOST:?not set: fill config.local.json (see config.example.json) or export X3_HOST}"
: "${X3_KEY:?not set: fill config.local.json (see config.example.json) or export X3_KEY}"
X3_DIR="${X3_DIR:-/root/edge_trio}"
# ServerAlive*: the board is on Wi-Fi; without them a dropped connection
# leaves ssh hanging forever instead of failing after 15 s.
SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=5 -o ServerAliveCountMax=3
           -o IdentitiesOnly=yes -i "$X3_KEY")
TARGET="$X3_USER@$X3_HOST"

sync_board() {
    echo ">> syncing common/ b_edge/ pc/activity/ scripts/x3_probe/ to $TARGET:$X3_DIR"
    # pc/activity is for the self-test's posture gate; the rest of pc/ stays on the PC
    tar -cf - --exclude=__pycache__ --exclude='selftest_out*' --exclude='bpu_server/bpu_server' \
            --exclude='bpu_server/smoke_kps' common b_edge pc/__init__.py pc/activity scripts/x3_probe \
            scripts/deploy_x3.sh \
        | ssh "${SSH_OPTS[@]}" "$TARGET" \
            "mkdir -p $X3_DIR && tar -C $X3_DIR -xf - && sed -i 's/\r\$//' $X3_DIR/scripts/deploy_x3.sh $X3_DIR/b_edge/bpu_server/build.sh"
}

build_board() {
    echo ">> building bpu_server on the board"
    ssh "${SSH_OPTS[@]}" "$TARGET" "cd $X3_DIR && bash b_edge/bpu_server/build.sh"
}

pull_renders() {
    # Every output directory of the self-test: the default selftest_out and any
    # --out named selftest_out* under b_edge/.  Returns non-zero when nothing
    # could be copied; the caller decides whether that is fatal.
    echo ">> copying b_edge/selftest_out*/ back"
    local rc=0
    ssh "${SSH_OPTS[@]}" "$TARGET" "cd $X3_DIR && ls -d b_edge/selftest_out* 2>/dev/null | tar -cf - -T -" \
        | tar -C . -xf - || rc=$?
    if [[ $rc -ne 0 ]]; then
        echo ">> copy back failed (exit $rc): the self-test outputs are still under $X3_DIR/b_edge/ on the board" >&2
    fi
    return $rc
}

MODE="${1:-}"
case "$MODE" in
    --pull)
        pull_renders
        exit 0
        ;;
    --no-build)
        sync_board
        exit 0
        ;;
    --selftest)
        sync_board
        build_board
        shift
        echo ">> running b_edge/selftest_bpu.py $*"
        set +e
        ssh "${SSH_OPTS[@]}" "$TARGET" "cd $X3_DIR && python3 b_edge/selftest_bpu.py $*"
        rc=$?
        set -e
        pull_renders || true        # the self-test's code is what this script returns, not the copy's
        echo "self-test exit code $rc: 0 = every gate passed, 1 = a gate failed, 3 = gates not evaluated, 2 = could not run"
        exit "$rc"
        ;;
    --run)
        shift
        sync_board
        build_board
        echo ">> running on the board: $*"
        ssh "${SSH_OPTS[@]}" "$TARGET" "cd $X3_DIR && $*"
        exit $?
        ;;
    "")
        sync_board
        build_board
        echo "deploy_x3: done. Next:"
        echo "  bash scripts/deploy_x3.sh --selftest      # BPU self-test (needs the board to itself)"
        echo "  bash scripts/deploy_x3.sh --run <command>  # anything else, run inside $X3_DIR"
        ;;
    *)
        echo "unknown option: $MODE" >&2
        exit 2
        ;;
esac
