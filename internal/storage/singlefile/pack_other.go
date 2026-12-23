//go:build !darwin && !linux

package singlefile

import "os"

func cloneForPack(*os.File, string) (*os.File, error) { return nil, os.ErrInvalid }
