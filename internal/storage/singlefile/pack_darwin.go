package singlefile

import (
	"crypto/rand"
	"os"
	"path/filepath"

	"golang.org/x/sys/unix"
)

// APFS clones the existing base without copying its data on the CLI path.
func cloneForPack(src *os.File, path string) (*os.File, error) {
	if _, err := inspectLegacyUpgradeSource(src); err != nil {
		return nil, err
	}
	dst := filepath.Join(filepath.Dir(path), ".libravdb-compact-"+rand.Text())
	if err := unix.Fclonefileat(int(src.Fd()), unix.AT_FDCWD, dst, 0); err != nil {
		return nil, err
	}
	f, err := openDatabaseFile(dst, os.O_RDWR, 0)
	if err != nil {
		os.Remove(dst)
	}
	return f, err
}
