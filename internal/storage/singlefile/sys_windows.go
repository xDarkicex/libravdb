//go:build windows

package singlefile

import (
	"fmt"
	"os"
)

const oNoFollow = 0

func requireSingleLink(os.FileInfo) error {
	return fmt.Errorf("database replacement metadata checks are unavailable on Windows")
}
func verifyUpgradeOwnership(os.FileInfo, *os.File) error {
	return fmt.Errorf("database replacement metadata checks are unavailable on Windows")
}
