//go:build darwin || linux

package singlefile

import (
	"os"
	"runtime"
	"syscall"
)

// Background captures and readers may outlive the engine's file descriptor.
// The last payload reference owns the mapping, even across vacuum or close.
func mapSnapshot(file *os.File, offset int64, size int) *pageRegion {
	delta := int(offset % int64(os.Getpagesize()))
	data, err := syscall.Mmap(int(file.Fd()), offset-int64(delta), delta+size, syscall.PROT_READ, syscall.MAP_PRIVATE)
	runtime.KeepAlive(file)
	if err != nil {
		return nil
	}
	region := &pageRegion{data: data[delta:]}
	runtime.AddCleanup(region, func(b []byte) { _ = syscall.Munmap(b) }, data)
	return region
}
