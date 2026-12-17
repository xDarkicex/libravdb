package simd

import (
	"math"
	"testing"
)

var maskSink uint8

func BenchmarkIntegerMasks(b *testing.B) {
	var data [256][8]int64
	for j := range data {
		for i := range data[j] {
			data[j][i] = int64((j*7 + i + 1) % 36)
		}
	}
	for _, tc := range []struct {
		name string
		fn   func(*[8]int64, int64) (uint8, uint8)
	}{{"scalar", compareInt64Scalar}, {"dispatch", CompareInt64}} {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			var result uint8
			for i := range b.N {
				gt, eq := tc.fn(&data[i&255], 18)
				result ^= gt | eq
			}
			maskSink = result
		})
	}
}

func TestIntegerMasks(t *testing.T) {
	for _, limit := range []int64{math.MinInt64, -1, 0, 1, 1<<53 + 1, math.MaxInt64} {
		for pattern := range 6561 {
			p := pattern
			var data [8]int64
			for i := range data {
				data[i] = limit + int64(p%3) - 1
				p /= 3
			}
			g, e := CompareInt64(&data, limit)
			sg, se := compareInt64Scalar(&data, limit)
			if g != sg || e != se || g&e != 0 {
				t.Fatal(data, limit, g, e, sg, se)
			}
		}
	}
}

func TestIntegerMasksMixedExtremes(t *testing.T) {
	const limit = 1<<53 + 1
	data := [8]int64{math.MaxInt64, math.MinInt64, limit, limit - 1, limit + 1, -1, limit, math.MaxInt64}
	gt, eq := CompareInt64(&data, limit)
	if gt != 0b10010001 || eq != 0b01000100 {
		t.Fatalf("got gt=%08b eq=%08b, want gt=10010001 eq=01000100", gt, eq)
	}
}
