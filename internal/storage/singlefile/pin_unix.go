//go:build darwin || linux

package singlefile

import (
	"os"
	"runtime"
	"syscall"
)

func rangeLock(f *os.File, start, length int64, kind int16) error {
	defer runtime.KeepAlive(f)
	return syscall.FcntlFlock(f.Fd(), ofdSetLock, &syscall.Flock_t{Type: kind, Start: start, Len: length})
}

// A separate open description keeps the generation pinned for the lifetime
// of the mapping, even when a reader outlives the engine's file handle.
func pinGeneration(f *os.File, off int64) *os.File {
	pin, err := openDatabaseFile(f.Name(), os.O_RDONLY, 0)
	if err != nil {
		return nil
	}
	held, err := f.Stat()
	candidate, pinErr := pin.Stat()
	if err != nil || pinErr != nil || !os.SameFile(held, candidate) || rangeLock(pin, off, 1, syscall.F_RDLCK) != nil {
		_ = pin.Close()
		return nil
	}
	return pin
}

// Called under the writer lock. Future opens can only pin the current root
// or a newer one. Never include the caller's own generation in the probe.
func olderGenerationsIdle(f *os.File, current int64) bool {
	if current <= 1 || rangeLock(f, 1, current-1, syscall.F_WRLCK) != nil {
		return false
	}
	return rangeLock(f, 1, current-1, syscall.F_UNLCK) == nil
}
