//go:build darwin

package singlefile

import (
	"encoding/binary"
	"fmt"
	"os"
	"runtime"
	"syscall"
	"unsafe"

	"golang.org/x/sys/unix"
)

type upgradeAttrList struct {
	bitmapCount uint16
	reserved    uint16
	common      uint32
	volume      uint32
	directory   uint32
	file        uint32
	fork        uint32
}

// An empty extended-security attribute has length zero; a nonempty one holds
// the file's ACL. Refuse either source or candidate metadata we cannot copy.
func requirePlainFileMetadata(file *os.File) error {
	attrs := upgradeAttrList{bitmapCount: 5, common: unix.ATTR_CMN_EXTENDED_SECURITY}
	var data [12]byte
	_, _, errno := syscall.Syscall6(syscall.SYS_FGETATTRLIST, file.Fd(), uintptr(unsafe.Pointer(&attrs)), uintptr(unsafe.Pointer(&data[0])), uintptr(len(data)), 0, 0)
	runtime.KeepAlive(file)
	if errno != 0 {
		return fmt.Errorf("inspect database access control list: %w", errno)
	}
	if binary.LittleEndian.Uint32(data[:4]) < 12 || binary.LittleEndian.Uint32(data[8:12]) != 0 {
		return fmt.Errorf("database upgrade does not preserve access control lists")
	}
	return nil
}
