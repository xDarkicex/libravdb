//go:build !darwin && !linux

package singlefile

import "os"

func pinGeneration(*os.File, int64) *os.File    { return nil }
func olderGenerationsIdle(*os.File, int64) bool { return false }
