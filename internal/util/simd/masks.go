package simd

// CompareInt64 returns greater-than and equality masks in input order.
// Callers mask invalid lanes after composing the requested predicate.
func CompareInt64(values *[8]int64, threshold int64) (gt, eq uint8) {
	return compareInt64(values, threshold)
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
