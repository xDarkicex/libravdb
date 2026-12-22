//go:build !darwin && !linux

package singlefile

import "os"

func mapSnapshot(*os.File, int64, int) *pageRegion { return nil }
