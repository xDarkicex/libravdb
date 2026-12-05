package fsdurability

import (
	"encoding/binary"
	"testing"
	"unicode/utf16"
)

func TestEncodeFileRenameInfoExLayout(t *testing.T) {
	cases := []struct {
		name       string
		ptrSize    int
		dstPath    string
		nameOffset int
	}{
		{
			name:       "64bit_ascii",
			ptrSize:    8,
			dstPath:    `C:\data\relay.libravdb`,
			nameOffset: 20,
		},
		{
			name:       "32bit_unicode",
			ptrSize:    4,
			dstPath:    `C:\tmp\café-δ.libravdb`,
			nameOffset: 12,
		},
	}
	flags := fileRenameFlagReplaceIfExists | fileRenameFlagPOSIXSemantics
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			buf, err := encodeFileRenameInfoEx(tc.dstPath, flags, tc.ptrSize)
			if err != nil {
				t.Fatalf("encodeFileRenameInfoEx: %v", err)
			}
			wantUnits := utf16.Encode([]rune(tc.dstPath))
			wantBytes := len(wantUnits) * 2
			if len(buf) != tc.nameOffset+wantBytes+2 {
				t.Fatalf("len(buf) = %d, want %d", len(buf), tc.nameOffset+wantBytes+2)
			}
			if got := binary.LittleEndian.Uint32(buf[0:4]); got != flags {
				t.Fatalf("flags = %#x, want %#x", got, flags)
			}
			if got := binary.LittleEndian.Uint32(buf[2*tc.ptrSize : tc.nameOffset]); got != uint32(wantBytes) {
				t.Fatalf("FileNameLength = %d, want %d", got, wantBytes)
			}
			gotUnits := make([]uint16, len(wantUnits))
			for i := range gotUnits {
				off := tc.nameOffset + i*2
				gotUnits[i] = binary.LittleEndian.Uint16(buf[off : off+2])
			}
			if got := string(utf16.Decode(gotUnits)); got != tc.dstPath {
				t.Fatalf("decoded path = %q, want %q", got, tc.dstPath)
			}
			if nul := binary.LittleEndian.Uint16(buf[len(buf)-2:]); nul != 0 {
				t.Fatalf("trailing NUL = %#x, want 0", nul)
			}
		})
	}
}

func TestEncodeFileRenameInfoExRejectsInvalidInput(t *testing.T) {
	if _, err := encodeFileRenameInfoEx("", fileRenameFlagReplaceIfExists, 8); err == nil {
		t.Fatal("expected error for empty destination path")
	}
	if _, err := encodeFileRenameInfoEx("C:\\a\x00b", fileRenameFlagReplaceIfExists, 8); err == nil {
		t.Fatal("expected error for NUL byte in destination path")
	}
	if _, err := encodeFileRenameInfoEx(`C:\a`, fileRenameFlagReplaceIfExists, 6); err == nil {
		t.Fatal("expected error for unsupported pointer size")
	}
}
