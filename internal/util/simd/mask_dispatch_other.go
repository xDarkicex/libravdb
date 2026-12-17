//go:build !amd64

package simd

func hasMaskAVX2() bool { return false }
func compareInt64AVX2(values *[8]int64, threshold int64) (uint32, uint32) {
	gt, eq := compareInt64Scalar(values, threshold)
	return uint32(gt), uint32(eq)
}
