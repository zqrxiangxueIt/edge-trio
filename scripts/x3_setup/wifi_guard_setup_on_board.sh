#!/bin/bash
# The Wi-Fi guard's installation, run ON the board (`bash -s`, fed by install.sh).
# install.sh defines these three before this text:
#   TMP        a scratch directory holding wifi-guard.sh, wifi-guard.service and .timer
#   GOOD_ARG   the preferred cell for the built-in radio, or empty (then: strongest
#              2.4 GHz cell of the SSID the board is on)
#   USB_WIFI   yes/no: also make a USB Wi-Fi radio the one that carries the traffic
# Nothing is printed that is secret: the Wi-Fi password goes from the existing profile
# into the new one without passing through this output.  The script can be re-run.
set -e
cd "$TMP"
for f in wifi-guard.sh wifi-guard.service wifi-guard.timer; do tr -d '\r' < "$f" > "$f.lf" && mv "$f.lf" "$f"; done
install -m 755 wifi-guard.sh /usr/local/sbin/wifi-guard.sh
install -m 644 wifi-guard.service /etc/systemd/system/wifi-guard.service
install -m 644 wifi-guard.timer /etc/systemd/system/wifi-guard.timer
systemctl daemon-reload

pick() { nmcli -t -f NAME,TYPE,DEVICE con show "$@" | awk -F: '$2=="802-11-wireless" && $3=="wlan0"{print $1; exit}'; }
CON=$(pick --active); [ -n "$CON" ] || CON=$(pick)
GW=$(ip route | awk '/^default/{print $3; exit}')
SSID=$(nmcli -g 802-11-wireless.ssid con show "$CON")
# cells <ifface>: the SSID's cells as "SIGNAL CHAN BSSID", strongest first.  nmcli's terse
# output escapes the colons inside a BSSID as "\:" (so a plain split on ":" is wrong):
# they are turned into "@" for the split and back afterwards.
cells() {
    local out
    out=$(nmcli -t -f SSID,BSSID,CHAN,SIGNAL dev wifi list ifname "$1" --rescan yes 2>/dev/null)
    # NetworkManager refuses a rescan right after another one: then use what it already has
    [ -n "$out" ] || out=$(nmcli -t -f SSID,BSSID,CHAN,SIGNAL dev wifi list ifname "$1" 2>/dev/null)
    printf '%s\n' "$out" | sed 's/\\:/@/g' | awk -F: -v s="$SSID" 'toupper($1)==toupper(s){print $4, $3, $2}' | tr '@' ':' | sort -rn
}
GOOD=$(echo "$GOOD_ARG" | tr 'A-F' 'a-f')
if [ -z "$GOOD" ]; then
    # strongest 2.4 GHz cell (channel <= 14) of the SSID, as the built-in radio sees it
    GOOD=$(cells wlan0 | awk '$2<=14 {print tolower($3); exit}')
fi
if [ -z "$CON" ] || [ -z "$GOOD" ] || [ -z "$GW" ]; then
    echo "could not find the built-in radio's connection, cell or gateway (CON='$CON' GOOD='$GOOD' GW='$GW')" >&2
    exit 1
fi

IF2=""; CON2=""; GOOD2=""; BAND2=""
if [ "$USB_WIFI" = yes ]; then
    IF2=$(nmcli -t -f DEVICE,TYPE,STATE dev status | awk -F: '$2=="wifi" && $1!="wlan0" && $1!~/^p2p-/ && $3!="unavailable"{print $1; exit}')
    if [ -z "$IF2" ]; then echo "--usb-wifi: no second Wi-Fi device on the board (is its driver loaded?)" >&2; exit 1; fi
    # the strongest cell of the same SSID as the USB radio sees it (normally the 5 GHz one)
    BEST=$(cells "$IF2" | head -n 1)
    GOOD2=$(echo "$BEST" | awk '{print tolower($3)}'); CH=$(echo "$BEST" | awk '{print $2}')
    case "$CH" in ''|*[!0-9]*) echo "--usb-wifi: $IF2 does not give a usable cell of the SSID '$SSID' (got '$BEST')" >&2; exit 1 ;; esac
    if [ "$CH" -ge 36 ]; then BAND2=a; else BAND2=bg; fi
    CON2=usb-wifi
    KEYMGMT=$(nmcli -g 802-11-wireless-security.key-mgmt con show "$CON")
    SEC=()
    if [ -n "$KEYMGMT" ]; then
        PSK=$(nmcli -g 802-11-wireless-security.psk con show "$CON" --show-secrets)
        SEC=(wifi-sec.key-mgmt "$KEYMGMT" wifi-sec.psk "$PSK")
    fi
    # The replacement profile is built under a temporary name, not auto-connecting: the
    # working one is deleted only once the new one exists (this nmcli has no --passwd-file,
    # so the password is an argument for an instant, visible to root only).
    if ! nmcli con add type wifi ifname "$IF2" con-name "$CON2.new" ssid "$SSID" "${SEC[@]}" \
            802-11-wireless.band "$BAND2" 802-11-wireless.bssid "$GOOD2" 802-11-wireless.powersave disable \
            connection.autoconnect no connection.autoconnect-priority 10 connection.autoconnect-retries 0 \
            ipv4.route-metric 50 ipv6.route-metric 50 >/dev/null; then
        unset PSK
        nmcli con delete "$CON2.new" >/dev/null 2>&1 || true
        echo "--usb-wifi: could not create the profile for $IF2; the existing setup is unchanged" >&2
        exit 1
    fi
    unset PSK
    nmcli con delete "$CON2" >/dev/null 2>&1 || true
    nmcli con modify "$CON2.new" connection.id "$CON2"
    nmcli con modify "$CON2" connection.autoconnect yes
    # the built-in radio stays associated as the fallback, behind the higher metric
    nmcli con modify "$CON" 802-11-wireless.powersave disable connection.autoconnect-priority 0 ipv4.route-metric 600 ipv6.route-metric 600
else
    # keep what an earlier --usb-wifi run wrote
    grep -E '^(IF2|CON2|GOOD2|BAND2)=' /etc/default/wifi-guard > old.env 2>/dev/null || true
    . ./old.env
fi

{
    echo '# written by scripts/x3_setup/install.sh: the built-in radio (CON, GOOD) and the gateway (GW);'
    echo '# with --usb-wifi also the USB radio that carries the traffic (IF2, CON2, GOOD2, BAND2).'
    printf 'CON="%s"\nGOOD="%s"\nGW="%s"\n' "$CON" "$GOOD" "$GW"
    if [ -n "$IF2" ]; then
        printf 'IF2="%s"\nCON2="%s"\nGOOD2="%s"\nBAND2="%s"\n' "$IF2" "$CON2" "$GOOD2" "$BAND2"
    fi
} > /etc/default/wifi-guard
systemctl enable --now wifi-guard.timer >/dev/null
# the switch itself comes last: from here the USB radio carries the traffic
if [ -n "$CON2" ] && [ "$USB_WIFI" = yes ]; then
    nmcli con up "$CON2" >/dev/null 2>&1 || true
fi
cat /etc/default/wifi-guard
