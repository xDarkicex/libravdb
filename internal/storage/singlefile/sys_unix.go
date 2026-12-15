//go:build !windows

package singlefile

import (
	"fmt"
	"os"
	"syscall"
	"time"
)

const (
	defaultCommitWindow    = time.Millisecond
	defaultMaxCommitWindow = 5 * time.Millisecond
	oNoFollow              = syscall.O_NOFOLLOW
	oNonBlock              = syscall.O_NONBLOCK
)

func storeFileIdentity(file *os.File, path string) (int64, bool, error) {
	held, err := file.Stat()
	if err != nil {
		return 0, false, err
	}
	current, err := os.Stat(path)
	if err != nil {
		return 0, false, err
	}
	return held.Size(), os.SameFile(held, current), nil
}

func openDatabaseFile(path string, flag int, perm os.FileMode) (*os.File, error) {
	return os.OpenFile(path, flag|oNoFollow, perm)
}

func createTempDatabaseFile(dir, prefix string) (*os.File, error) {
	return os.CreateTemp(dir, prefix+"*")
}

func lockFileExclusive(file *os.File) error {
	return syscall.Flock(int(file.Fd()), syscall.LOCK_EX)
}

func tryLockFileExclusive(file *os.File) error {
	return syscall.Flock(int(file.Fd()), syscall.LOCK_EX|syscall.LOCK_NB)
}

func unlockFileHandle(file *os.File) error {
	return syscall.Flock(int(file.Fd()), syscall.LOCK_UN)
}

func requireSingleLink(_ *os.File, info os.FileInfo) error {
	stat, ok := info.Sys().(*syscall.Stat_t)
	if !ok || stat.Nlink != 1 {
		return fmt.Errorf("database upgrade requires exactly one hard link")
	}
	return nil
}

func verifyMarkerLinkCount(_ string, info os.FileInfo) error {
	stat, ok := info.Sys().(*syscall.Stat_t)
	if !ok || stat.Nlink != 1 {
		return fmt.Errorf("migration marker must have a single hard link")
	}
	return nil
}

func lockUpgradeCandidate(file *os.File) error {
	return lockFileExclusive(file)
}

func verifyUpgradeOwnership(_ *os.File, original os.FileInfo, candidate *os.File) error {
	info, err := candidate.Stat()
	if err != nil {
		return fmt.Errorf("inspect upgrade candidate: %w", err)
	}
	a, aOK := original.Sys().(*syscall.Stat_t)
	b, bOK := info.Sys().(*syscall.Stat_t)
	if !aOK || !bOK || a.Uid != b.Uid || a.Gid != b.Gid || original.Mode().Perm() != info.Mode().Perm() || original.Mode()&(os.ModeSetuid|os.ModeSetgid|os.ModeSticky) != 0 {
		return fmt.Errorf("database upgrade cannot preserve ownership or special permission bits")
	}
	return nil
}
