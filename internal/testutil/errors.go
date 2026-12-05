// Package testutil contains helpers shared by LibraVDB tests.
package testutil

import "testing"

// CheckError reports an unexpected error without stopping the test goroutine.
func CheckError(tb testing.TB, err error) {
	tb.Helper()
	if err != nil {
		tb.Errorf("unexpected error: %v", err)
	}
}
