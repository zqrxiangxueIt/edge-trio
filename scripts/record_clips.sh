#!/usr/bin/env bash
# Record one clip from BOTH room cameras at once (docs/design.md section 7).
#
#   bash scripts/record_clips.sh [seconds] [label]     or double-click scripts\record_clips.bat
#   bash scripts/record_clips.sh --collect <label>     fetch a finished take without recording
#
# After a 5 s countdown it starts scripts/record_clip.sh on the Raspberry Pi (room1,
# 1280x720) and on the RDK X3 (room2, 960x540), waits for both to finish, copies the
# clips to data/clips/<room>/<label>.mjpg (+ .ts with per-frame capture times, neither
# committed), deletes them from the boards and adds a row per clip to
# docs/dataset/clips.csv.  Addresses, users and keys come from config.local.json
# (pi_*, x3_*); nothing machine-specific lives in this file.
#
# The recorders keep running if this script is interrupted; run it again with
# --collect <label> to fetch what they wrote.
#
# NOTE: keep ASCII parentheses inside strings that also hold $(...) -- bash's parser
# in Git Bash miscounts parens next to full-width ones and reports a bogus syntax
# error a few lines later.
set -euo pipefail
export MSYS_NO_PATHCONV=1      # Git Bash would rewrite /root/... and /dev/... arguments
cd "$(dirname "$0")/.."

PY=.venv/Scripts/python
[[ -x "$PY" ]] || PY=python
eval "$("$PY" -c "from common.config import shell_exports; print(shell_exports('pi_')); print(shell_exports('x3_'))")"
: "${PI_USER:?not set: fill config.local.json (see config.example.json)}"
: "${PI_HOST:?not set: fill config.local.json}"
: "${PI_KEY:?not set: fill config.local.json}"
: "${X3_USER:?not set: fill config.local.json}"
: "${X3_HOST:?not set: fill config.local.json}"
: "${X3_KEY:?not set: fill config.local.json}"
: "${X3_DIR:?not set: fill config.local.json}"

PI_DATA='edge_trio_data'            # relative to the Pi user's home
X3_DATA="$X3_DIR/data"
PI_NODE=/dev/video0                 # index width height
X3_NODE=/dev/video8
PI_GEOM=(1280 720)
X3_GEOM=(960 540)

pi_ssh()  { ssh -i "$PI_KEY" -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=10 "$PI_USER@$PI_HOST" "$@"; }
x3_ssh()  { ssh -i "$X3_KEY" -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=10 "$X3_USER@$X3_HOST" "$@"; }
pi_scp()  { scp -q -i "$PI_KEY" -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=10 "$@"; }
x3_scp()  { scp -q -i "$X3_KEY" -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=10 "$@"; }
pi_copy() { tr -d '\r' < "$1" | ssh -i "$PI_KEY" -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=10 "$PI_USER@$PI_HOST" "cat > '$2'"; }
x3_copy() { tr -d '\r' < "$1" | ssh -i "$X3_KEY" -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=10 "$X3_USER@$X3_HOST" "cat > '$2'"; }

pi_log()  { pi_ssh "cat $PI_DATA/clips/room1/$1.log 2>/dev/null" | tr '\n' ' '; }
x3_log()  { x3_ssh "cat $X3_DATA/clips/room2/$1.log 2>/dev/null" | tr '\n' ' '; }
dur_of()  { awk -v f="$1" 'BEGIN { printf "%.1f", f / 30.0 }'; }
hhmmss()  { date -d "@$1" '+%H:%M:%S'; }

collect() {
    local label=$1 pi_text x3_text pi_done x3_done room src dst ext frames size sha csv
    echo
    echo "== 录制结束，正在取回文件 =="
    pi_text=$(pi_log "$label")
    x3_text=$(x3_log "$label")
    pi_done=$(echo "$pi_text" | grep RECORDING_DONE || echo "没有录完的记录: $pi_text")
    x3_done=$(echo "$x3_text" | grep RECORDING_DONE || echo "没有录完的记录: $x3_text")
    echo "树莓派, 房间 1: $pi_done"
    echo "X3, 房间 2: $x3_done"
    mkdir -p data/clips/room1 data/clips/room2
    for room in room1 room2; do
        if [[ $room == room1 ]]; then
            src="$PI_USER@$PI_HOST:$PI_DATA/clips/room1/$label"
            dst=data/clips/room1/$label
        else
            src="$X3_USER@$X3_HOST:$X3_DATA/clips/room2/$label"
            dst=data/clips/room2/$label
        fi
        # the board names the timestamp file <out.mjpg>.ts; keep it as <label>.ts here
        for ext in .mjpg.ts .mjpg; do
            [[ $ext == .mjpg.ts ]] && ext_out=.ts || ext_out=$ext
            if [[ $room == room1 ]]; then
                pi_scp "$src$ext" "$dst$ext_out" || echo "  取回 $dst$ext_out 失败"
            else
                x3_scp "$src$ext" "$dst$ext_out" || echo "  取回 $dst$ext_out 失败"
            fi
        done
        if [[ -s $dst.mjpg && -s $dst.ts ]]; then
            frames=$(( $(wc -l < "$dst.ts") - 1 ))
            size=$(du -m "$dst.mjpg" | cut -f1)
            sha=$(sha256sum "$dst.mjpg" | cut -d' ' -f1)
            echo "  $dst.mjpg: $frames 帧, ${size} MB"
            mkdir -p docs/dataset
            csv=docs/dataset/clips.csv
            [[ -f $csv ]] || echo "file,room,duration_s,frames,recorded,sha256" > "$csv"
            echo "$label.mjpg,$room,$(dur_of "$frames"),$frames,$(date +%Y-%m-%d),$sha" >> "$csv"
            # the board keeps nothing once the clip is on the PC
            if [[ $room == room1 ]]; then
                pi_ssh "rm -f $PI_DATA/clips/room1/$label.*" || true
            else
                x3_ssh "rm -f $X3_DATA/clips/room2/$label.*" || true
            fi
        fi
    done
    echo "文件在 data/clips/room1 和 data/clips/room2, 不入库; 清单已追加到 docs/dataset/clips.csv。"
}

if [[ "${1:-}" == "--collect" ]]; then
    [[ -n "${2:-}" ]] || { echo "usage: $0 --collect <label>" >&2; exit 2; }
    collect "$2"
    exit 0
fi

DUR=${1:-240}
LABEL=${2:-take_$(date +%Y%m%d_%H%M%S)}
[[ "$DUR" =~ ^[0-9]+$ ]] || { echo "秒数必须是整数" >&2; exit 2; }
[[ "$LABEL" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "标签只能用字母、数字、下划线和短横线" >&2; exit 2; }

echo "== 准备 =="
pi_ssh "mkdir -p $PI_DATA/tools $PI_DATA/clips/room1"
x3_ssh "mkdir -p $X3_DATA/tools $X3_DATA/clips/room2"
pi_copy scripts/record_clip.sh "$PI_DATA/tools/record_clip.sh"
x3_copy scripts/record_clip.sh "$X3_DATA/tools/record_clip.sh"
if pi_ssh "fuser $PI_NODE >/dev/null 2>&1"; then
    echo "树莓派的相机正被占用, 可能在跑推流程序。先关掉它再录。" >&2
    exit 3
fi
if x3_ssh "fuser $X3_NODE >/dev/null 2>&1"; then
    echo "X3 的相机正被占用, 可能在跑桥接程序。先关掉它再录。" >&2
    exit 3
fi

echo "== 两台相机同时录制 $DUR 秒, 标签 $LABEL =="
echo "   房间 1 = 树莓派 ${PI_GEOM[0]}x${PI_GEOM[1]}, 房间 2 = X3 ${X3_GEOM[0]}x${X3_GEOM[1]}"
for i in 5 4 3 2 1; do
    echo "   $i 秒后开始 ..."
    sleep 1
done

START=$(date +%s)
s1=0; s2=0
( pi_ssh "cd $PI_DATA && (nohup sh tools/record_clip.sh clips/room1/$LABEL.mjpg $DUR $PI_NODE ${PI_GEOM[0]} ${PI_GEOM[1]} 30 > clips/room1/$LABEL.log 2>&1 < /dev/null &)" ) &
p1=$!
( x3_ssh "cd $X3_DIR && (nohup sh data/tools/record_clip.sh data/clips/room2/$LABEL.mjpg $DUR $X3_NODE ${X3_GEOM[0]} ${X3_GEOM[1]} 30 > $X3_DATA/clips/room2/$LABEL.log 2>&1 < /dev/null &)" ) &
p2=$!
wait "$p1" || s1=$?
wait "$p2" || s2=$?
sleep 3
PI_MSG=$(pi_log "$LABEL")
X3_MSG=$(x3_log "$LABEL")
PI_PID=$(pi_ssh "pgrep -f 'tools/record_cl[i]p' | head -n 1" || true)
X3_PID=$(x3_ssh "pgrep -f 'tools/record_cl[i]p' | head -n 1" || true)
PI_ON=no; X3_ON=no
[[ -n "$PI_PID" || "$PI_MSG" == *RECORDING_DONE* ]] && PI_ON=yes
[[ -n "$X3_PID" || "$X3_MSG" == *RECORDING_DONE* ]] && X3_ON=yes
echo "   开始于 $(hhmmss "$START"), 将在 $(hhmmss $((START + DUR))) 结束。中途请别关这个窗口。"
if [[ $PI_ON == yes ]]; then echo "   树莓派, 房间 1: 正在录制"; else echo "   树莓派, 房间 1: 没有开始, ${PI_MSG:-ssh 退出码 $s1}"; fi
if [[ $X3_ON == yes ]]; then echo "   X3, 房间 2: 正在录制"; else echo "   X3, 房间 2: 没有开始, ${X3_MSG:-ssh 退出码 $s2}"; fi
if [[ $PI_ON == no || $X3_ON == no ]]; then
    echo "有一台没有开始录制, 停掉另一台。" >&2
    pi_ssh "pkill -f 'tools/record_cl[i]p'" || true
    x3_ssh "pkill -f 'tools/record_cl[i]p'" || true
    pi_ssh "rm -f $PI_DATA/clips/room1/$LABEL.*" || true
    x3_ssh "rm -f $X3_DATA/clips/room2/$LABEL.*" || true
    exit 4
fi

NOW=$(date +%s)
LEFT=$((START + DUR + 6 - NOW))
if (( LEFT > 0 )); then sleep "$LEFT"; fi
collect "$LABEL"
