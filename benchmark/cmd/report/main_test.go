package main

import "testing"

func TestPercentileNearestRank(t *testing.T) {
	samples := make([]int64, 1000)
	for i := range samples {
		samples[i] = int64(i+1) * 1000
	}
	for _, tc := range []struct{ p, want float64 }{{.5, 500}, {.95, 950}, {.99, 990}, {.999, 999}} {
		if got := percentile(samples, tc.p); got != tc.want {
			t.Errorf("percentile(%v) = %v, want %v", tc.p, got, tc.want)
		}
	}
}
