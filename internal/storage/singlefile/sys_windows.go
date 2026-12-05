//go:build windows

package singlefile

import (
	"fmt"
	"os"
)

const (
	oNoFollow = 0
	oNonBlock = 0
)

func requireSingleLink(os.FileInfo) error {
	return fmt.Errorf("database upgrade fencing is unavailable on Windows")
}

func verifyMarkerLinkCount(os.FileInfo) error {
	return nil
}

func lockUpgradeCandidate(*os.File) error {
	return fmt.Errorf("database upgrade fencing is unavailable on Windows")
}

func verifyUpgradeOwnership(os.FileInfo, *os.File) error {
	return fmt.Errorf("database upgrade fencing is unavailable on Windows")
}
