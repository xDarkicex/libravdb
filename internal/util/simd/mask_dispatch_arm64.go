package simd

func compareInt64(values *[8]int64, threshold int64) (gt, eq uint8) {
	masks := compareInt64NEON(values, threshold)
	return uint8(masks), uint8(masks >> 8)
}

//go:noescape
func compareInt64NEON(values *[8]int64, threshold int64) (masks uint16)
