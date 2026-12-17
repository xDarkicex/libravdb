package simd

import "golang.org/x/sys/cpu"

func compareInt64(values *[8]int64, threshold int64) (gt, eq uint8) {
	if cpu.X86.HasAVX2 {
		g, e := compareInt64AVX2(values, threshold)
		return uint8(g), uint8(e)
	}
	return compareInt64Scalar(values, threshold)
}
