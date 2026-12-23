#!/bin/sh
# wifi-guard: keep this RDK X3 reachable by itself.  Started once a minute by
# wifi-guard.timer, as root.  POSIX sh only (it runs under dash).
#
# Two radios can be configured, and each one is judged on its own (the ping is bound
# to its interface):
#   wlan0                 the built-in Realtek, pinned to the access point's 2.4 GHz cell
#   IF2 (CON2, GOOD2)     the USB radio, pinned to the 5 GHz cell
# Both stay associated at the same time and both hold a default route; the one with
# the lower route metric carries the traffic (install.sh gives the USB radio 50 and the
# built-in 600), so when one loses its association the other takes over at once,
# without this script.
#
# What the script does, once a minute, for each configured radio:
#   healthy (on its cell, <= 10 % loss to the gateway over that radio)  -> nothing
#   on another cell       -> pin the profile to its cell and re-activate (at most once
#                            per 2 minutes; at most 2 failed attempts per hour, then
#                            it leaves the link alone until the next hour)
#   on its cell but lossy -> count the lossy minutes.  Re-associate in place at minute 5
#                            and again at minute 10 (loss under load is not cured by
#                            bouncing the link, and a bounce costs a few seconds), then
#                            at most every 10 minutes.  The second radio, still lossy at
#                            minute 15, is demoted (route metric 700) so that the other
#                            one carries the traffic; it keeps being re-associated, but
#                            nothing un-demotes it except install.sh --usb-wifi.
#   not associated       -> re-activate; after 4 minutes unpin (the AP may be refusing
#                            that cell) and re-activate; then every 15 minutes
# and for the board as a whole:
#   every present radio unassociated for 7+ minutes -> reboot (the last resort, at
#                            most twice in six hours; Wi-Fi, the clock and Tailscale all
#                            come up by themselves at boot)
# A radio named in the configuration whose interface does not exist (driver not loaded)
# is skipped and does not count as down.  With only CON/GOOD set, this is the
# single-radio version: one radio, reboot after 7 minutes.
#
# Traffic INTO the board: while the USB radio has been healthy for 3 minutes, Tailscale's
# UDP port (41641) is blocked on wlan0 with iptables/ip6tables, because every sender
# picks the board's address by itself and would otherwise keep using the built-in radio,
# which the access point disconnects every ~10 minutes.  The block goes the minute the USB
# radio is not healthy.  Traffic out of the board follows the default route: no rule.
#
# No command may hang: every call to nmcli is cut off after 30 seconds, so one run
# always gets to the end (the systemd unit allows 300 seconds).
#
# Why (measured 2026-12-22/23 at the board's spot; docs/board-notes.md 1.6, 1.9, 1.10):
# the access point has two cells and steers dual-band clients towards 5 GHz, which kept
# moving the built-in radio (weak on 5 GHz) between them; a USB radio hears both cells
# 7-19 dB stronger and is the better default, with the built-in as the fallback.
#
# Logs: /var/log/wifi-guard.log (one line per event only) and /var/log/wifi-link.log
#       (one line per radio per run: cell, signal, rates, missed beacons, the Realtek
#       driver's own power-save counters).
# Site values live in /etc/default/wifi-guard, written by scripts/x3_setup/install.sh
# on the board; nothing machine-specific is in this file.
# The paths can be overridden only for the sake of tests/test_wifi_guard.py; the timer sets nothing.
[ -r "${WIFI_GUARD_CONF:-/etc/default/wifi-guard}" ] && . "${WIFI_GUARD_CONF:-/etc/default/wifi-guard}"
RUN="${WIFI_GUARD_RUN:-/run/wifi-guard}"
LOG="${WIFI_GUARD_LOG:-/var/log/wifi-guard.log}"
TRACE="${WIFI_GUARD_TRACE:-/var/log/wifi-link.log}"
STATE="${WIFI_GUARD_STATE:-/var/lib}"       # the reboot counters live outside /run: they must survive a reboot
SYSNET="${SYSNET:-/sys/class/net}"

GW="${GW:-$(ip route 2>/dev/null | awk '/^default/{print $3; exit}')}"
[ -z "$GW" ] && exit 0        # no gateway yet (just booted): try again next minute
mkdir -p "$RUN"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
nmc() { timeout -k 5 30 nmcli "$@"; }       # a wedged NetworkManager must not stall this run
# Tailscale's UDP port on the built-in radio (see the block further down)
TS_PORT="${TS_PORT:-41641}"
TS_RULE="-i wlan0 -p udp --dport $TS_PORT -j DROP"
# On the board's image the rules live in the legacy iptables tables and the default
# (nf_tables) binary cannot add to them ("RULE_INSERT failed ... rule in chain INPUT");
# it then prints a warning about legacy tables, which is how the legacy binary is picked.
IP4=iptables; IP6=ip6tables
if [ -x /usr/sbin/iptables-legacy ] && iptables -S INPUT 2>&1 | grep -q "iptables-legacy tables present"; then
    IP4=/usr/sbin/iptables-legacy
    [ -x /usr/sbin/ip6tables-legacy ] && IP6=/usr/sbin/ip6tables-legacy
fi
ts_blocked() { $IP4 -C INPUT $TS_RULE >/dev/null 2>&1; }
ts_block()   { $IP4 -I INPUT 1 $TS_RULE >/dev/null 2>&1; $IP6 -I INPUT 1 $TS_RULE >/dev/null 2>&1; }
ts_unblock() { while $IP4 -C INPUT $TS_RULE >/dev/null 2>&1; do $IP4 -D INPUT $TS_RULE >/dev/null 2>&1; done
               while $IP6 -C INPUT $TS_RULE >/dev/null 2>&1; do $IP6 -D INPUT $TS_RULE >/dev/null 2>&1; done; }
# field N of a line of `iw dev <if> link` that starts with the given label
lf() { printf '%s\n' "$2" | sed -n "s/^[[:space:]]*$1:[[:space:]]*\\(-\\{0,1\\}[0-9.]*\\).*/\\1/p" | head -n 1; }
iwcfg() { iwconfig "$1" 2>/dev/null | sed -n "s/.*$2[=:]\\([0-9]*\\).*/\\1/p" | tr -d ' '; }
lps_enters() { sed -n 's/^ LPS enter count:\([0-9]*\).*/\1/p' "/proc/net/rtl8821cs/$1/ps_info" 2>/dev/null | tr -d ' '; }
trace() {   # trace <iface> <cell or ""> <link dump>; the file is kept to its last 3000 lines
    [ -f "$TRACE" ] && [ "$(wc -l < "$TRACE")" -gt 4000 ] && { tail -n 3000 "$TRACE" > "$TRACE.tmp"; mv "$TRACE.tmp" "$TRACE"; }
    if [ -n "$2" ]; then
        echo "$(date '+%F %T') $1 $2 sig=$(lf signal "$3") lq=$(iwcfg "$1" 'Link Quality') rx=$(lf 'rx bitrate' "$3") tx=$(lf 'tx bitrate' "$3") miss=$(iwcfg "$1" 'Missed beacon') retry=$(iwcfg "$1" 'Tx excessive retries') lps=$(lps_enters "$1")" >> "$TRACE"
    else
        echo "$(date '+%F %T') $1 not-associated" >> "$TRACE"
    fi
}
loss() { ping -I "$1" -c 10 -i 0.2 -W 1 "$GW" 2>/dev/null | sed -n 's/.* \([0-9][0-9]*\)% packet loss.*/\1/p'; }   # loss <iface>
n_radios=0; n_down7=0   # radios checked this run; of those, the ones unassociated for 7+ minutes

# guard <iface> <connection> <its cell> <band of that cell>
guard() {
    IF=$1; CON=$2; GOOD=$3; BAND=$4
    S="$RUN/$IF"; mkdir -p "$S"
    n_radios=$(( n_radios + 1 )); g_healthy=0      # g_healthy tells the main flow how this radio is
    rd() { cat "$S/$1" 2>/dev/null || echo 0; }
    wr() { echo "$2" > "$S/$1"; }
    pin()   { nmc con modify "$CON" 802-11-wireless.band "$BAND" 802-11-wireless.bssid "$GOOD" connection.autoconnect-retries 0; }
    unpin() { nmc con modify "$CON" 802-11-wireless.band "" 802-11-wireless.bssid "" connection.autoconnect-retries -1; }

    LINKDUMP="$(iw dev "$IF" link 2>/dev/null)"
    cur="$(printf '%s\n' "$LINKDUMP" | sed -n 's/^[[:space:]]*Connected to \([0-9a-fA-F:]*\).*/\1/p' | head -n 1 | tr 'A-F' 'a-f')"
    if [ -z "$cur" ]; then
        n=$(( $(rd fail) + 1 )); wr fail "$n"
        trace "$IF" "" ""
        [ "$n" -ge 7 ] && n_down7=$(( n_down7 + 1 ))      # counted before anything that could stall
        case "$n" in
            1) log "$IF not associated; re-activating $CON"; nmc con up "$CON" >/dev/null 2>&1 ;;
            4) log "$IF not associated for 4 minutes; unpinning $CON and re-activating"; unpin; nmc con up "$CON" >/dev/null 2>&1 ;;
        esac
        if [ "$n" -ge 15 ] && [ $(( n % 15 )) -eq 0 ]; then     # and every 15 minutes for as long as it stays down
            log "$IF not associated for $n minutes; re-activating $CON"
            nmc con up "$CON" >/dev/null 2>&1
        fi
        return 0
    fi
    wr fail 0
    trace "$IF" "$cur" "$LINKDUMP"

    l="$(loss "$IF")"
    [ -z "$l" ] && l=100
    if [ "$cur" = "$GOOD" ] && [ "$l" -le 10 ]; then
        wr bad 0; wr demoted 0; g_healthy=1
        return 0
    fi

    now=$(date +%s)
    if [ "$cur" = "$GOOD" ]; then
        # on its cell but lossy (the gateway ping over this radio is the yardstick):
        # count every lossy minute; bounce at 5 and 10, then every 10 minutes
        b=$(( $(rd bad) + 1 )); wr bad "$b"
        if [ "$b" -ge 15 ] && [ "$IF" = "${IF2:-}" ] && [ -n "$CON0" ] && [ "$(rd demoted)" = 0 ]; then
            # the second radio is still lossy after the two bounces: hand the traffic to
            # the built-in one until someone re-promotes it
            if [ $(( now - $(rd last) )) -ge 120 ]; then
                wr last "$now"; wr demoted 1
                log "$IF still lossy for $b minutes, after two bounces; demoting it (route metric 700) so that wlan0 carries the traffic; re-promote with scripts/x3_setup/install.sh --usb-wifi"
                nmc con modify "$CON" ipv4.route-metric 700 ipv6.route-metric 700
            fi
            return 0
        fi
        if [ "$b" -eq 5 ] || [ "$b" -eq 10 ] || { [ "$b" -gt 10 ] && [ $(( b % 10 )) -eq 0 ]; }; then
            if [ $(( now - $(rd last) )) -ge 120 ]; then
                wr last "$now"
                log "$IF on its cell, lossy for $b minutes (${l}% now); re-associating in place"
                nmc con up "$CON" >/dev/null 2>&1
            fi
        fi
        return 0
    fi

    # on another cell: at most one action per 2 minutes
    if [ $(( now - $(rd last) )) -lt 120 ]; then return 0; fi
    wr last "$now"
    if [ "$(rd giveup)" != 0 ] && [ $(( now - $(rd giveup) )) -lt 3600 ]; then
        return 0        # two pin attempts already failed within the hour: leave it alone
    fi
    if [ "$(rd hour)" = 0 ] || [ $(( now - $(rd hour) )) -ge 3600 ]; then wr hour "$now"; wr tries 0; fi
    t=$(( $(rd tries) + 1 )); wr tries "$t"
    if [ "$t" -gt 2 ]; then
        log "two pin attempts on $IF failed within the hour; leaving the link alone until the next hour"
        wr giveup "$now"
        return 0
    fi
    log "$IF on another cell ${cur} with ${l}% loss; pinning $CON to ${GOOD} and re-activating (attempt $t)"
    pin
    nmc con up "$CON" >/dev/null 2>&1
    log "$IF after re-activation: $(iw dev "$IF" link 2>/dev/null | sed -n 's/^[[:space:]]*Connected to \([0-9a-fA-F:]*\).*/\1/p' | head -n 1), ${l}% loss before"
}

# the built-in radio: the connection named in the configuration, or else the profile of wlan0.
# CON0 keeps its name: guard() reuses the variables CON, GOOD, IF for whichever radio it is on.
CON="${CON:-$(nmc -t -f NAME,TYPE,DEVICE con show 2>/dev/null | awk -F: '$2=="802-11-wireless" && $3=="wlan0"{print $1; exit}')}"
CON0="$CON"
if [ -n "$CON0" ] && [ -n "$GOOD" ]; then
    guard wlan0 "$CON0" "$GOOD" bg
fi
# the USB radio, when it exists
usb_healthy=0
if [ -n "$IF2" ] && [ -n "$CON2" ] && [ -n "$GOOD2" ] && [ -d "$SYSNET/$IF2" ]; then
    guard "$IF2" "$CON2" "$GOOD2" "${BAND2:-a}"
    usb_healthy=$g_healthy
fi
if [ "$n_radios" -eq 0 ]; then     # nothing configured (or the configuration file was lost): say so once per boot
    [ -f "$RUN/no-config-logged" ] || { log "nothing to guard: configuration incomplete (CON='$CON0' GOOD='$GOOD'); run scripts/x3_setup/install.sh"; touch "$RUN/no-config-logged"; }
    exit 0
fi

# Traffic INTO the board: every sender picks the board's address by itself (Tailscale tries
# them all), and as long as the built-in radio is an option the access point's periodic
# disconnects of it still cut every flow into the board.  So while the USB radio has been
# healthy for 3 minutes Tailscale's UDP port is blocked on wlan0; the moment the USB radio
# is not healthy the block goes, and the built-in radio takes over.  The rules do not
# survive a reboot, which is what we want: the block is re-made only once the USB radio
# has proved itself again.  (Traffic OUT of the board needs no rule: it follows the
# default route.)
if [ -n "$IF2" ] && [ -n "$CON2" ] && [ -n "$CON0" ]; then
    if [ "$usb_healthy" = 1 ]; then
        usb_ok=$(( $(cat "$RUN/usb-ok-runs" 2>/dev/null || echo 0) + 1 )); echo "$usb_ok" > "$RUN/usb-ok-runs"
        if [ "$usb_ok" -ge 3 ] && ! ts_blocked; then
            ts_block
            log "USB radio healthy for $usb_ok minutes: blocking Tailscale's port on wlan0 so that traffic into the board comes in over the USB radio"
        fi
    else
        echo 0 > "$RUN/usb-ok-runs"
        if ts_blocked; then
            ts_unblock
            log "USB radio not healthy: Tailscale's port on wlan0 open again"
        fi
    fi
fi

# last resort: every radio that exists has been unassociated for 7 minutes
[ "$n_radios" -eq "$n_down7" ] || exit 0
now=$(date +%s)
lr=$(cat "$STATE/wifi-guard.lastreboot" 2>/dev/null || echo 0)
cnt=$(cat "$STATE/wifi-guard.reboots" 2>/dev/null || echo 0)
[ $(( now - lr )) -ge 21600 ] && cnt=0      # a wrong clock (it resets at every power-on) only means "do not reset yet"
if [ "$cnt" -ge 2 ]; then
    log "no radio associated for 7 minutes, but already rebooted twice within 6 hours; unpinning everything and re-activating"
    for d in "$RUN"/*/; do [ -d "$d" ] && echo 0 > "${d}fail"; done
    # autoconnect-retries stays at 0 (retry forever): a missing or renamed profile must not stop the re-activation
    [ -n "$CON0" ] && { nmc con modify "$CON0" 802-11-wireless.band "" 802-11-wireless.bssid "" >/dev/null 2>&1; nmc con up "$CON0" >/dev/null 2>&1; }
    [ -n "$CON2" ] && [ -d "$SYSNET/$IF2" ] && { nmc con modify "$CON2" 802-11-wireless.band "" 802-11-wireless.bssid "" >/dev/null 2>&1; nmc con up "$CON2" >/dev/null 2>&1; }
    exit 0
fi
log "no radio associated for 7 minutes; rebooting"
echo "$now" > "$STATE/wifi-guard.lastreboot"
echo $(( cnt + 1 )) > "$STATE/wifi-guard.reboots"
reboot
