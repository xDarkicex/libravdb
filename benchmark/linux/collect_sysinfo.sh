#!/bin/sh
# Best effort snapshot; missing commands and restricted counters are expected.
export LC_ALL=C
readfile() { cat "$1" 2>/dev/null || printf 'N/A'; }
line() { printf '%s\t%s\n' "$1" "${2:-N/A}"; }
power_profile() {
	for d in /sys/class/power_supply/*; do
		[ -e "$d/type" ] || continue
		printf '%s online=%s capacity=%s%% status=%s; ' "$(cat "$d/type" 2>/dev/null || printf N/A)" "$(cat "$d/online" 2>/dev/null || printf N/A)" "$(cat "$d/capacity" 2>/dev/null || printf N/A)" "$(cat "$d/status" 2>/dev/null || printf N/A)"
	done
	powerprofilesctl get 2>/dev/null || true
}
line 'OS' "$(. /etc/os-release 2>/dev/null; printf '%s' "$PRETTY_NAME")"
line 'Kernel / architecture' "$(uname -srmo 2>/dev/null)"
line 'CPU' "$(awk -F: '/model name/{sub(/^ /,"",$2);print $2;exit}' /proc/cpuinfo)"
line 'CPU cores / threads' "$(lscpu 2>/dev/null | awk -F: '/^Core\(s\) per socket:/{c=$2}/^Socket\(s\):/{s=$2}/^CPU\(s\):/{t=$2}END{if(c&&s) printf "%d / %d",c*s,t}')"
line 'CPU frequency / governor / EPP' "$(lscpu 2>/dev/null | awk -F: '/CPU MHz|CPU max MHz/{gsub(/^ +/,"",$2);printf "%s MHz ",$2}') governor=$(readfile /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) EPP=$(readfile /sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference)"
line 'CPU temperature' "$(sensors 2>/dev/null | head -5 | tr '\n' ' ')"
line 'Power / profile' "$(power_profile)"
line 'Memory / swap' "$(free -h 2>/dev/null | awk '/Mem:|Swap:/{printf "%s total=%s used=%s free=%s; ",$1,$2,$3,$4}')"
line 'Page faults / pressure' "$(awk '/^pgfault |^pgmajfault /{printf "%s=%s ",$1,$2}' /proc/vmstat) $(head -1 /proc/pressure/memory 2>/dev/null)"
line 'Disk model' "$(lsblk -dn -o NAME,MODEL 2>/dev/null | tr '\n' ';')"
line 'Filesystem' "$(df -T "${1:-.}" 2>/dev/null | tail -1)"
line 'Load average' "$(cat /proc/loadavg 2>/dev/null)"
line 'CPU usage' "$(top -bn1 2>/dev/null | awk '/%Cpu/{print;exit}')"
line 'Top CPU processes' "$(ps -eo comm,pcpu --sort=-pcpu 2>/dev/null | head -6 | tr '\n' ';')"
line 'Top IO processes' "$(command -v iotop >/dev/null && iotop -b -n 1 -o 2>/dev/null | head -8 | tr '\n' ';')"
line 'Aggregate CPU counters' "$(head -1 /proc/stat 2>/dev/null)"
line 'Aggregate IO counters' "$(awk '{r+=$3;w+=$7} END {printf "read_sectors=%.0f write_sectors=%.0f",r,w}' /sys/block/*/stat 2>/dev/null)"
