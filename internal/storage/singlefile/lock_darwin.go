package singlefile

import (
	"errors"
	"os"
	"runtime"
	"syscall"
)

// Darwin flock covers the entire file and conflicts with OFD reader pins.
// Byte zero serializes commits and still conflicts with older flock writers.
const ofdSetLock = 90
const ofdSetLockWait = 91

func lockFileExclusive(f *os.File) error {
	defer runtime.KeepAlive(f)
	for {
		err := syscall.FcntlFlock(f.Fd(), ofdSetLockWait, &syscall.Flock_t{Type: syscall.F_WRLCK, Len: 1})
		if !errors.Is(err, syscall.EINTR) {
			return err
		}
	}
}
func tryLockFileExclusive(f *os.File) error { return rangeLock(f, 0, 1, syscall.F_WRLCK) }
func unlockFileHandle(f *os.File) error     { return rangeLock(f, 0, 1, syscall.F_UNLCK) }
