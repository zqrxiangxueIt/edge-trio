#!/bin/sh
# Record one clip from a camera as the camera's own JPEG frames (docs/design.md
# section 7).  Runs on the board that owns the camera, in the foreground.
#
#     sh record_clip.sh <out.mjpg> <seconds> <video_node> <width> <height> [fps]
#
# v4l2-ctl streams the camera's MJPG frames straight into <out.mjpg>: no decode, no
# re-encode, so the grabber keeps the full frame rate (an OpenCV MJPG VideoWriter
# re-encodes each frame and managed only 13-15 fps on these boards; a driver buffer
# of 1 frame also halves the rate -- both measured 2026-12-22).  <out>.ts holds one
# CLOCK_MONOTONIC capture timestamp per frame, taken from the kernel's buffer logs,
# preceded by a header line with the offset that converts them to wall-clock time.
# Exit code 3 when the camera is busy or delivers nothing, 4 when nothing was written.
set -u
OUT=$1; DUR=$2; NODE=$3; W=$4; H=$5; FPS=${6:-30}
COUNT=$((FPS * DUR))

WALL=$(date +%s.%N)
MONO=$(cut -d' ' -f1 /proc/uptime)
if ! v4l2-ctl -d "$NODE" --set-fmt-video="width=$W,height=$H,pixelformat=MJPG" --set-parm="$FPS" >/dev/null 2>&1; then
    echo "CAMERA_BUSY_OR_FAILED: cannot configure $NODE (another program using it?)"
    exit 3
fi
v4l2-ctl -d "$NODE" --stream-mmap --stream-count="$COUNT" --stream-to="$OUT" --verbose >"$OUT.verbose" 2>&1
RC=$?
FRAMES=$(grep -c ' ts: ' "$OUT.verbose" 2>/dev/null || echo 0)
if [ ! -s "$OUT" ] || [ "$FRAMES" -eq 0 ]; then
    echo "CAMERA_BUSY_OR_FAILED: v4l2-ctl rc=$RC, $FRAMES frames from $NODE"
    tail -n 5 "$OUT.verbose" 2>/dev/null
    exit 3
fi
{
    echo "# mono_offset $(awk -v w="$WALL" -v m="$MONO" 'BEGIN { printf "%.6f", w - m }')"
    sed -n 's/.* ts: \([0-9.]*\) .*/\1/p' "$OUT.verbose"
} > "$OUT.ts"
rm -f "$OUT.verbose"
LAST=$(tail -n 1 "$OUT.ts")
ELAPSED=$(awk -v a="$MONO" -v b="$LAST" 'BEGIN { printf "%.2f", b - a }')
echo "RECORDING_DONE frames $FRAMES  $(awk -v f="$FRAMES" -v e="$ELAPSED" 'BEGIN { printf "%.1f", (e > 0 ? f / e : 0) }') fps  ${ELAPSED} s  ${W}x${H} @${FPS} requested  $(wc -c < "$OUT") bytes  -> $OUT"
