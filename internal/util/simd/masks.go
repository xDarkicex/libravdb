package simd

// CompareInt64 returns greater-than and equality masks in input order.
// Callers mask invalid lanes after composing the requested predicate.
func CompareInt64(values *[8]int64, threshold int64) (gt, eq uint8) {
	if hasMaskAVX2() {
		g, e := compareInt64AVX2(values, threshold)
		return uint8(g), uint8(e)
	}
	return compareInt64Scalar(values, threshold)
}

func compareInt64Scalar(values *[8]int64, threshold int64) (gt, eq uint8) {
	for i, x := range values {
		if x > threshold {
			gt |= 1 << i
		} else if x == threshold {
			eq |= 1 << i
		}
	}
	return
}
