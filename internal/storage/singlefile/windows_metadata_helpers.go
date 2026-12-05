package singlefile

import (
	"encoding/binary"
	"fmt"
	"strings"
	"unicode/utf16"
)

const (
	winAttrArchive           uint32 = 0x00000020
	winAttrNormal            uint32 = 0x00000080
	winAttrNotContentIndexed uint32 = 0x00002000

	// Fail-closed allowlist of benign Windows file attributes that do not carry
	// special semantics (encryption, compression, sparse, reparse, integrity,
	// pinning, readonly/hidden/system, etc.) lost across copy-and-replace.
	winAllowedPlainAttrs = winAttrArchive | winAttrNormal | winAttrNotContentIndexed

	fileStreamInfoHeaderSize = 24
)

// isPlainWindowsAttributes reports whether Windows file attributes contain only
// benign regular-file flags without special metadata that replacement discards.
func isPlainWindowsAttributes(attrs uint32) bool {
	return attrs&^winAllowedPlainAttrs == 0
}

// parseWindowsStreamNames parses a Win32 FILE_STREAM_INFO buffer and returns
// every non-default alternate data stream name (excluding "::$DATA").
func parseWindowsStreamNames(buf []byte) ([]string, error) {
	if len(buf) == 0 {
		return nil, nil
	}
	var streams []string
	offset := 0
	for {
		name, next, err := decodeStreamInfoEntry(buf, offset)
		if err != nil {
			return nil, err
		}
		if name != "" && !strings.EqualFold(name, "::$DATA") {
			streams = append(streams, name)
		}
		if next == 0 {
			return streams, nil
		}
		offset += next
	}
}

func decodeStreamInfoEntry(buf []byte, offset int) (string, int, error) {
	if offset < 0 || len(buf)-offset < fileStreamInfoHeaderSize {
		return "", 0, fmt.Errorf("truncated windows stream info header")
	}
	rawNext := binary.LittleEndian.Uint32(buf[offset : offset+4])
	rawNameLen := binary.LittleEndian.Uint32(buf[offset+4 : offset+8])
	nameStart := offset + fileStreamInfoHeaderSize
	availName := uint64(len(buf) - nameStart)
	if rawNameLen%2 != 0 || uint64(rawNameLen) > availName {
		return "", 0, fmt.Errorf("malformed windows stream name length")
	}
	minNext := uint64(fileStreamInfoHeaderSize) + uint64(rawNameLen)
	if rawNext != 0 && (uint64(rawNext) < minNext || uint64(rawNext) > uint64(len(buf)-offset)) {
		return "", 0, fmt.Errorf("malformed windows stream info next offset")
	}
	nameLen := int(rawNameLen)
	units := make([]uint16, nameLen/2)
	for i := range units {
		pos := nameStart + i*2
		units[i] = binary.LittleEndian.Uint16(buf[pos : pos+2])
	}
	return string(utf16.Decode(units)), int(rawNext), nil
}
