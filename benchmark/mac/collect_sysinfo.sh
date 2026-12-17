#!/bin/sh
line() { printf '%s\t%s\n' "$1" "${2:-N/A}"; }
line 'OS' "$(sw_vers 2>/dev/null | tr '\n' ';')"
line 'Kernel / architecture' "$(uname -srmo 2>/dev/null)"
line 'CPU' "$(sysctl -n machdep.cpu.brand_string 2>/dev/null)"
line 'CPU cores / threads' "$(sysctl -n hw.physicalcpu hw.logicalcpu 2>/dev/null | tr '\n' '/')"
line 'CPU frequency / governor / EPP' "$(sysctl -n hw.cpufrequency 2>/dev/null)"
line 'CPU temperature' ''
line 'Power / profile' "$(pmset -g batt 2>/dev/null | tr '\n' ';') $(pmset -g 2>/dev/null | tr '\n' ';')"
line 'Memory / swap' "$(vm_stat 2>/dev/null | tr '\n' ';') $(sysctl -n hw.memsize vm.swapusage 2>/dev/null | tr '\n' ';')"
line 'Page faults / pressure' "$(memory_pressure 2>/dev/null | tail -4 | tr '\n' ';')"
line 'Disk model' "$(system_profiler SPNVMeDataType 2>/dev/null | head -25 | tr '\n' ';')"
line 'Filesystem' "$(device=$(df -P "${1:-.}" 2>/dev/null | awk 'END {print $1}'); mount=$(df -P "${1:-.}" 2>/dev/null | awk 'END {print $6}'); [ -n "$device" ] && [ -n "$mount" ] && printf '%s mounted at %s; ' "$device" "$mount"; [ -n "$device" ] && diskutil info "$device" 2>/dev/null | grep 'File System Personality')"
line 'Load average' "$(sysctl -n vm.loadavg 2>/dev/null)"
line 'CPU usage' "$(top -l 1 -n 0 2>/dev/null | grep 'CPU usage')"
line 'Top CPU processes' "$(ps -Arc -o comm,%cpu 2>/dev/null | head -6 | tr '\n' ';')"
line 'Top IO processes' ''
line 'Aggregate CPU counters' ''
line 'Aggregate IO counters' "$(iostat -d 2>/dev/null | tail -3 | tr '\n' ';')"
