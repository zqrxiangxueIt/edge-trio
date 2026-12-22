#!/usr/bin/env bash
# Run FROM the PC (Git Bash): make an RDK X3 come up on the network by itself after a
# power cut, and keep it on the access point's better cell.
#
#   bash scripts/x3_setup/install.sh                      # everything
#   bash scripts/x3_setup/install.sh --good-bssid xx:..   # name the preferred cell yourself
#   bash scripts/x3_setup/install.sh --no-wifi-guard      # only the clock/Tailscale part
#
# What it installs on the board (all under x3_dir's owner, root):
#   /usr/local/sbin/boot_time_sync.py, wait_sane_clock.py  + boot-time-sync.service
#       the X3 has no battery-backed clock: on every power-on the time restarts at
#       the image date (2025-06) and tailscaled then fails every TLS handshake until
#       the clock is fixed.  The service does one SNTP exchange once the network is
#       up and steps the clock (≈17 s after power-on, measured).
#   tailscaled.service.d/10-wait-for-clock.conf
#       tailscaled starts after that service and waits for a plausible clock.
#   two NTP servers reachable from China appended to /etc/ntp.conf (backup kept).
#   wifi-guard.sh + wifi-guard.service/.timer + /etc/default/wifi-guard
#       once a minute: if wlan0 is not on the preferred cell, or is losing packets,
#       re-associate; unpin after 4 min without association; reboot after 7 min,
#       at most twice in six hours.  The preferred cell defaults to the strongest
#       2.4 GHz BSS of the board's current SSID; pass --good-bssid to choose.
# Addresses, user and key come from config.local.json (x3_user, x3_host, x3_key, x3_dir).
set -euo pipefail
export MSYS_NO_PATHCONV=1
cd "$(dirname "$0")/../.."

PY=.venv/Scripts/python
[[ -x "$PY" ]] || PY=python
eval "$("$PY" -c "from common.config import shell_exports; print(shell_exports('x3_'))")"
: "${X3_USER:?not set: fill config.local.json (see config.example.json)}"
: "${X3_HOST:?not set: fill config.local.json}"
: "${X3_KEY:?not set: fill config.local.json}"
: "${X3_DIR:?not set: fill config.local.json}"

GOOD_ARG=""
WIFI_GUARD=yes
while [[ $# -gt 0 ]]; do
    case "$1" in
        --good-bssid) GOOD_ARG=$2; shift 2 ;;
        --no-wifi-guard) WIFI_GUARD=no; shift ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

SSH=(ssh -i "$X3_KEY" -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=10)
SCP=(scp -q -i "$X3_KEY" -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=10)
REMOTE="$X3_USER@$X3_HOST"
TMP="$X3_DIR/.x3_setup"

echo ">> uploading the setup files to $REMOTE:$TMP"
"${SSH[@]}" "$REMOTE" "mkdir -p '$TMP'"
"${SCP[@]}" scripts/x3_setup/boot_time_sync.py scripts/x3_setup/wait_sane_clock.py \
    scripts/x3_setup/boot-time-sync.service scripts/x3_setup/tailscaled-wait-for-clock.conf "$REMOTE:$TMP/"
"${SSH[@]}" "$REMOTE" "cd '$TMP' && for f in *; do tr -d '\r' < \"\$f\" > \"\$f.lf\" && mv \"\$f.lf\" \"\$f\"; done"

echo ">> installing the clock sync and the tailscaled ordering"
"${SSH[@]}" "$REMOTE" "set -e; cd '$TMP'
install -m 755 boot_time_sync.py /usr/local/sbin/boot_time_sync.py
install -m 755 wait_sane_clock.py /usr/local/sbin/wait_sane_clock.py
install -m 644 boot-time-sync.service /etc/systemd/system/boot-time-sync.service
mkdir -p /etc/systemd/system/tailscaled.service.d
install -m 644 tailscaled-wait-for-clock.conf /etc/systemd/system/tailscaled.service.d/10-wait-for-clock.conf
grep -q 'ntp.aliyun.com' /etc/ntp.conf || { cp -n /etc/ntp.conf /etc/ntp.conf.bak-x3setup; sed -i '/^driftfile/a server ntp.aliyun.com iburst\nserver ntp.tencent.com iburst' /etc/ntp.conf; }
systemctl daemon-reload
systemctl enable boot-time-sync.service >/dev/null 2>&1
systemctl is-enabled boot-time-sync.service"

if [[ $WIFI_GUARD == yes ]]; then
    echo ">> installing the Wi-Fi guard"
    "${SCP[@]}" scripts/x3_setup/wifi-guard.sh scripts/x3_setup/wifi-guard.service scripts/x3_setup/wifi-guard.timer "$REMOTE:$TMP/"
    "${SSH[@]}" "$REMOTE" "set -e; cd '$TMP'; for f in wifi-guard.sh wifi-guard.service wifi-guard.timer; do tr -d '\r' < \"\$f\" > \"\$f.lf\" && mv \"\$f.lf\" \"\$f\"; done
install -m 755 wifi-guard.sh /usr/local/sbin/wifi-guard.sh
install -m 644 wifi-guard.service /etc/systemd/system/wifi-guard.service
install -m 644 wifi-guard.timer /etc/systemd/system/wifi-guard.timer
systemctl daemon-reload
CON=\$(nmcli -t -f NAME,TYPE,DEVICE con show --active | awk -F: '\$2==\"802-11-wireless\"{print \$1; exit}')
GW=\$(ip route | awk '/^default/{print \$3; exit}')
GOOD=\$(echo '$GOOD_ARG' | tr 'A-F' 'a-f')
if [ -z \"\$GOOD\" ]; then
    # strongest 2.4 GHz BSS (channel <= 14) of the SSID the board is on right now
    GOOD=\$(nmcli -t -f SSID,BSSID,CHAN,SIGNAL dev wifi list | awk -F: -v s=\"\$CON\" 'toupper(\$1)==toupper(s) && \$3<=14 {print \$4, tolower(\$2)}' | sort -rn | head -n 1 | cut -d' ' -f2)
fi
[ -n \"\$CON\" ] && [ -n \"\$GOOD\" ] && [ -n \"\$GW\" ]
printf '# written by scripts/x3_setup/install.sh: the connection to guard, its preferred cell, the gateway\nCON=\"%s\"\nGOOD=\"%s\"\nGW=\"%s\"\n' \"\$CON\" \"\$GOOD\" \"\$GW\" > /etc/default/wifi-guard
systemctl enable --now wifi-guard.timer >/dev/null 2>&1
cat /etc/default/wifi-guard"
fi

"${SSH[@]}" "$REMOTE" "rm -rf '$TMP'; echo '>> done'; systemctl is-enabled boot-time-sync.service tailscaled.service wifi-guard.timer 2>&1 | tr '\n' ' '; echo"
echo ">> the guard acts within a minute; watch it with: journalctl -u wifi-guard.service -f"
