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
#   on the bad cell                                          -> pin the profile to the
#       good cell and re-activate it (at most once per 2 minutes; at most 2 failed
#       attempts per hour, then it leaves the link alone for an hour)
#   on the good cell but lossy                               -> wait; after 5 lossy
#       minutes re-associate in place, then at most every 10 minutes (loss under
#       load is not cured by bouncing the link, and a bounce costs a few seconds)
#   not associated for 1+ minute                             -> re-activate
#   not associated for 4+ minutes                            -> unpin (the AP may be
#       refusing the 2.4 GHz cell), re-activate
#   not associated for 7+ minutes                            -> reboot (the last
#       resort; Wi-Fi, the clock and Tailscale all come up by themselves at boot)
# Logs: /var/log/wifi-guard.log (one line per event only) and /var/log/wifi-link.log
#       (one line per run: cell, signal, rates, missed beacons, the Realtek driver's
#       own power-save counters -- the evidence for telling an access-point decision
#       from a weak link; see docs/board-notes.md).
# Site values (the connection name CON, the preferred cell GOOD, the gateway GW)
# live in /etc/default/wifi-guard, written by scripts/x3_setup/install.sh on the
# board; nothing machine-specific is in this file.
[ -r /etc/default/wifi-guard ] && . /etc/default/wifi-guard
RUN=/run/wifi-guard
LOG=/var/log/wifi-guard.log
TRACE=/var/log/wifi-link.log

CON="${CON:-$(nmcli -t -f NAME,TYPE,DEVICE con show --active 2>/dev/null | awk -F: '$2=="802-11-wireless"{print $1; exit}')}"
GW="${GW:-$(ip route 2>/dev/null | awk '/^default/{print $3; exit}')}"
[ -z "$GOOD" ] && exit 0        # no preferred cell configured: nothing to guard
mkdir -p "$RUN"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
# field N of a line of `iw dev wlan0 link` that starts with the given label
lf() { printf '%s\n' "$2" | sed -n "s/^[[:space:]]*$1:[[:space:]]*\\(-\\{0,1\\}[0-9.]*\\).*/\\1/p" | head -n 1; }
iwcfg() { iwconfig wlan0 2>/dev/null | sed -n "s/.*$1[=:]\\([0-9]*\\).*/\\1/p" | tr -d ' '; }
lps_enters() { sed -n 's/^ LPS enter count:\([0-9]*\).*/\1/p' /proc/net/rtl8821cs/wlan0/ps_info 2>/dev/null | tr -d ' '; }
trace() {   # one line per run; the file is kept to its last 3000 lines
    [ -f "$TRACE" ] && [ "$(wc -l < "$TRACE")" -gt 4000 ] && { tail -n 3000 "$TRACE" > "$TRACE.tmp"; mv "$TRACE.tmp" "$TRACE"; }
    if [ -n "$1" ]; then
        echo "$(date '+%F %T') $1 sig=$(lf signal "$2") lq=$(iwcfg 'Link Quality') rx=$(lf 'rx bitrate' "$2") tx=$(lf 'tx bitrate' "$2") miss=$(iwcfg 'Missed beacon') retry=$(iwcfg 'Tx excessive retries') lps=$(lps_enters)" >> "$TRACE"
    else
        echo "$(date '+%F %T') not-associated" >> "$TRACE"
    fi
}
rd() { cat "$RUN/$1" 2>/dev/null || echo 0; }
wr() { echo "$2" > "$RUN/$1"; }
loss() { ping -c 10 -i 0.2 -W 1 "$GW" 2>/dev/null | sed -n 's/.* \([0-9][0-9]*\)% packet loss.*/\1/p'; }
pin()   { nmcli con modify "$CON" 802-11-wireless.band bg 802-11-wireless.bssid "$GOOD" connection.autoconnect-retries 0; }
unpin() { nmcli con modify "$CON" 802-11-wireless.band "" 802-11-wireless.bssid "" connection.autoconnect-retries -1; }

LINKDUMP="$(iw dev wlan0 link 2>/dev/null)"
cur="$(printf '%s\n' "$LINKDUMP" | sed -n 's/^[[:space:]]*Connected to \([0-9a-fA-F:]*\).*/\1/p' | head -n 1 | tr 'A-F' 'a-f')"
if [ -z "$cur" ]; then
    n=$(( $(rd fail) + 1 ))
    wr fail "$n"
    trace ""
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
trace "$cur" "$LINKDUMP"

l="$(loss)"
[ -z "$l" ] && l=100
if [ "$cur" = "$GOOD" ] && [ "$l" -le 10 ]; then
    wr bad 0
    exit 0
fi

# on the bad cell, or lossy: at most one action per 2 minutes
now=$(date +%s)
if [ $(( now - $(rd last) )) -lt 120 ]; then exit 0; fi
wr last "$now"
if [ "$cur" = "$GOOD" ]; then
    # on the good cell but lossy (the gateway ping is the yardstick): loss under load
    # is not cured by bouncing the link, so wait 5 lossy minutes before one bounce,
    # then bounce at most every 10 minutes, and never give the cell up
    b=$(( $(rd bad) + 1 )); wr bad "$b"
    if [ "$b" -eq 5 ] || { [ "$b" -gt 5 ] && [ $(( b % 10 )) -eq 0 ]; }; then
        log "on the good cell, lossy for $b minutes (${l}% now); re-associating in place"
        nmcli con up "$CON" >/dev/null 2>&1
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
log "after re-activation: associated to $(iw dev wlan0 link 2>/dev/null | sed -n 's/^[[:space:]]*Connected to \([0-9a-fA-F:]*\).*/\1/p' | head -n 1), ${l}% loss before"
