#!/bin/sh
# wifi-guard: keep this RDK X3 on the access point's clean 2.4 GHz cell and recover
# by itself when the link dies.  Started once a minute by wifi-guard.timer, as root.
#
# Why (measured 2026-12-22/23 at the board's spot): the access point has two cells.
# The 2.4 GHz one is -41 dBm with 0 % loss; the 5 GHz one is -50..-52 dBm, link
# quality 74, with 20-66 % loss to the PC and ~50 % to the Raspberry Pi.  The AP's
# band steering keeps moving the board between the two, so a one-off re-association
# is not enough.
#
# What it does, once a minute:
#   healthy (on the good cell, <= 10 % loss to the gateway)  -> nothing
#   on the bad cell, or > 10 % loss                          -> pin the profile to the
#       good cell and re-activate it (at most once per 2 minutes; at most 2 failed
#       attempts per hour, then it leaves the link alone for an hour)
#   not associated for 2+ minutes                            -> re-activate
#   not associated for 4+ minutes                            -> unpin (the AP may be
#       refusing the 2.4 GHz cell), re-activate
#   not associated for 7+ minutes                            -> reboot (the last
#       resort; Wi-Fi, the clock and Tailscale all come up by themselves at boot)
# Log: /var/log/wifi-guard.log (one line per event only).
# Site values (the connection name CON, the preferred cell GOOD, the gateway GW)
# live in /etc/default/wifi-guard, written by scripts/x3_setup/install.sh on the
# board; nothing machine-specific is in this file.
[ -r /etc/default/wifi-guard ] && . /etc/default/wifi-guard
RUN=/run/wifi-guard
LOG=/var/log/wifi-guard.log

CON="${CON:-$(nmcli -t -f NAME,TYPE,DEVICE con show --active 2>/dev/null | awk -F: '$2=="802-11-wireless"{print $1; exit}')}"
GW="${GW:-$(ip route 2>/dev/null | awk '/^default/{print $3; exit}')}"
[ -z "$GOOD" ] && exit 0        # no preferred cell configured: nothing to guard
mkdir -p "$RUN"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
rd() { cat "$RUN/$1" 2>/dev/null || echo 0; }
wr() { echo "$2" > "$RUN/$1"; }
assoc() { iw dev wlan0 link 2>/dev/null | sed -n 's/^Connected to \([0-9a-fA-F:]*\).*/\1/p' | tr 'A-F' 'a-f'; }
loss() { ping -c 10 -i 0.2 -W 1 "$GW" 2>/dev/null | sed -n 's/.* \([0-9][0-9]*\)% packet loss.*/\1/p'; }
pin()   { nmcli con modify "$CON" 802-11-wireless.band bg 802-11-wireless.bssid "$GOOD" connection.autoconnect-retries 0; }
unpin() { nmcli con modify "$CON" 802-11-wireless.band "" 802-11-wireless.bssid "" connection.autoconnect-retries -1; }

cur="$(assoc)"
if [ -z "$cur" ]; then
    n=$(( $(rd fail) + 1 ))
    wr fail "$n"
    case "$n" in
        1) log "not associated; re-activating"; nmcli con up "$CON" >/dev/null 2>&1 ;;
        4) log "not associated for 4 minutes; unpinning and re-activating"; unpin; nmcli con up "$CON" >/dev/null 2>&1 ;;
        7) # last resort, but never an endless reboot loop: at most two in six hours
           now=$(date +%s)
           lr=$(cat /var/lib/wifi-guard.lastreboot 2>/dev/null || echo 0)
           cnt=$(cat /var/lib/wifi-guard.reboots 2>/dev/null || echo 0)
           [ $(( now - lr )) -ge 21600 ] && cnt=0
           if [ "$cnt" -ge 2 ]; then
               log "not associated for 7 minutes, but already rebooted twice within 6 hours; unpinning and re-activating instead"
               unpin; nmcli con up "$CON" >/dev/null 2>&1
           else
               log "not associated for 7 minutes; rebooting"
               echo "$now" > /var/lib/wifi-guard.lastreboot
               echo $(( cnt + 1 )) > /var/lib/wifi-guard.reboots
               reboot
           fi
           wr fail 0 ;;
    esac
    exit 0
fi
wr fail 0

l="$(loss)"
[ -z "$l" ] && l=100
if [ "$cur" = "$GOOD" ] && [ "$l" -le 10 ]; then
    wr bad 0
    exit 0
fi

# on the bad cell, or lossy: at most one pin attempt per 2 minutes
now=$(date +%s)
if [ $(( now - $(rd last) )) -lt 120 ]; then exit 0; fi
wr last "$now"
if [ "$cur" = "$GOOD" ]; then
    # on the good cell but lossy (the gateway ping is the yardstick): re-associate in
    # place twice, and only give the cell up for an hour if that did not help
    b=$(( $(rd bad) + 1 )); wr bad "$b"
    log "on the good cell but ${l}% loss ($b)"
    if [ "$b" -le 4 ]; then
        nmcli con up "$CON" >/dev/null 2>&1
    else
        log "the good cell stays lossy; unpinning and leaving the link alone for an hour"
        wr giveup "$now"; unpin; nmcli con up "$CON" >/dev/null 2>&1; wr bad 0
    fi
    exit 0
fi
if [ $(( now - $(rd giveup) )) -lt 3600 ] && [ "$(rd giveup)" != 0 ]; then
    exit 0        # two pin attempts already failed within the hour: leave it alone
fi
if [ $(( now - $(rd hour) )) -ge 3600 ] || [ "$(rd hour)" = 0 ]; then wr hour "$now"; wr tries 0; fi
t=$(( $(rd tries) + 1 )); wr tries "$t"
if [ "$t" -gt 2 ]; then
    log "two pin attempts failed within the hour; leaving the link alone until the next hour"
    wr giveup "$now"
    exit 0
fi
log "on the bad cell ${cur} with ${l}% loss; pinning to ${GOOD} and re-activating (attempt $t)"
pin
nmcli con up "$CON" >/dev/null 2>&1
log "after re-activation: associated to $(assoc), ${l}% loss before"
