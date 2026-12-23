//go:build !windows && !darwin

package singlefile

import (
	"os"
	"syscall"
)

func lockFileExclusive(file *os.File) error {
	return syscall.Flock(int(file.Fd()), syscall.LOCK_EX)
}

func tryLockFileExclusive(file *os.File) error {
	return syscall.Flock(int(file.Fd()), syscall.LOCK_EX|syscall.LOCK_NB)
}

func unlockFileHandle(file *os.File) error {
	return syscall.Flock(int(file.Fd()), syscall.LOCK_UN)
}
