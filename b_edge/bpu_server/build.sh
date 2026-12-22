#!/usr/bin/env bash
# Run ON the X3, from scripts/deploy_x3.sh (never when the bridge starts up, see
# design.md 4.3): build bpu_server and the smoke program against the vendor's
# libdnn.  Plain g++, no OpenCV, no ROS environment needed.
#
#   bash b_edge/bpu_server/build.sh
#
set -euo pipefail
cd "$(dirname "$0")/../.."   # repo root on the board

OUT=b_edge/bpu_server
CXX="${CXX:-g++}"
FLAGS=(-O2 -std=c++17 -Wall -Wextra)
LIBS=(-L/usr/lib/hbbpu -ldnn -lpthread -ldl -lrt)

"$CXX" "${FLAGS[@]}" -o "$OUT/bpu_server" "$OUT/bpu_server.cpp" "${LIBS[@]}"
echo "built $OUT/bpu_server"
if [[ -f scripts/x3_probe/smoke_kps.cpp ]]; then
    "$CXX" "${FLAGS[@]}" -o "$OUT/smoke_kps" scripts/x3_probe/smoke_kps.cpp "${LIBS[@]}"
    echo "built $OUT/smoke_kps"
fi
