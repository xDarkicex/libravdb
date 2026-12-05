package fsdurability

import (
	"encoding/binary"
	"fmt"
	"strings"
	"unicode/utf16"
)

const (
	fileRenameFlagReplaceIfExists uint32 = 0x00000001
	fileRenameFlagPOSIXSemantics  uint32 = 0x00000002
)

// encodeFileRenameInfoEx encodes a Win32 FILE_RENAME_INFO buffer for
// SetFileInformationByHandle(FileRenameInfoEx) with RootDirectory = 0.
// ptrSize is the target pointer width in bytes (4 or 8).
func encodeFileRenameInfoEx(dstPath string, flags uint32, ptrSize int) ([]byte, error) {
	if dstPath == "" {
		return nil, fmt.Errorf("encode file rename info: destination path is empty")
	}
	if strings.ContainsRune(dstPath, 0) {
		return nil, fmt.Errorf("encode file rename info: destination path contains NUL")
	}
	if ptrSize != 4 && ptrSize != 8 {
		return nil, fmt.Errorf("encode file rename info: unsupported pointer size %d", ptrSize)
	}
	units := utf16.Encode([]rune(dstPath))
	nameBytes := len(units) * 2
	// Layout of FILE_RENAME_INFO:
	//   uint32  Flags           @ 0
	//   [pad to ptrSize]
	//   HANDLE  RootDirectory   @ ptrSize (0 for absolute destination path)
	//   uint32  FileNameLength  @ 2*ptrSize (byte length without trailing NUL)
	//   uint16  FileName[]      @ 2*ptrSize+4 (UTF-16LE + trailing NUL)
	nameOffset := 2*ptrSize + 4
	buf := make([]byte, nameOffset+nameBytes+2)
	binary.LittleEndian.PutUint32(buf[0:4], flags)
	binary.LittleEndian.PutUint32(buf[2*ptrSize:nameOffset], uint32(nameBytes))
	for i, u := range units {
		off := nameOffset + i*2
		binary.LittleEndian.PutUint16(buf[off:off+2], u)
	}
	return buf, nil
}
