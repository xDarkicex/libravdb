package main

import (
	"os"
	"strconv"
	"strings"
	"testing"
)

func residentBytes(t *testing.T) (uint64, uint64) {
	data, err := os.ReadFile("/proc/self/status")
	if err != nil {
		t.Fatal(err)
	}
	var rss, peak uint64
	for line := range strings.SplitSeq(string(data), "\n") {
		if strings.HasPrefix(line, "VmRSS:") || strings.HasPrefix(line, "VmHWM:") {
			v, err := strconv.ParseUint(strings.Fields(line)[1], 10, 64)
			if err != nil {
				t.Fatal(err)
			}
			if strings.HasPrefix(line, "VmRSS:") {
				rss = v * 1024
			} else {
				peak = v * 1024
			}
		}
	}
	if rss == 0 || peak == 0 {
		t.Fatal("missing RSS counters")
	}
	return rss, peak
}
