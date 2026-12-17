//go:build !amd64 && !arm64

package simd

func compareInt64(values *[8]int64, threshold int64) (gt, eq uint8) {
	return compareInt64Scalar(values, threshold)
}
