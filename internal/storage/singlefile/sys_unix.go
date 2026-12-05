//go:build !windows

package singlefile

import (
	"fmt"
	"os"
	"syscall"
)

const oNoFollow = syscall.O_NOFOLLOW

func requireSingleLink(info os.FileInfo) error {
	stat, ok := info.Sys().(*syscall.Stat_t)
	if !ok || stat.Nlink != 1 {
		return fmt.Errorf("database replacement requires exactly one hard link")
	}
	return nil
}

func verifyUpgradeOwnership(original os.FileInfo, candidate *os.File) error {
	info, err := candidate.Stat()
	if err != nil {
		return fmt.Errorf("inspect replacement candidate: %w", err)
	}
	a, aOK := original.Sys().(*syscall.Stat_t)
	b, bOK := info.Sys().(*syscall.Stat_t)
	if !aOK || !bOK || a.Uid != b.Uid || a.Gid != b.Gid || original.Mode().Perm() != info.Mode().Perm() || original.Mode()&(os.ModeSetuid|os.ModeSetgid|os.ModeSticky) != 0 {
		return fmt.Errorf("database replacement cannot preserve ownership or special permission bits")
	}
	return nil
}
