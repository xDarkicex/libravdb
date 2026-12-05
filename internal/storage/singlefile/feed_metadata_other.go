//go:build !darwin && !linux

package singlefile

import (
	"fmt"
	"os"
)

func requirePlainFileMetadata(*os.File) error {
	return fmt.Errorf("database upgrade metadata checks are unavailable on this platform")
}
