package singlefile

import (
	"encoding/binary"
	"slices"
	"testing"
	"unicode/utf16"
)

func TestIsPlainWindowsAttributes(t *testing.T) {
	allowed := []uint32{
		0,
		winAttrNormal,
		winAttrArchive,
		winAttrNotContentIndexed,
		winAttrArchive | winAttrNotContentIndexed,
	}
	for _, attrs := range allowed {
		if !isPlainWindowsAttributes(attrs) {
			t.Fatalf("expected attributes %#x to be plain", attrs)
		}
	}
	rejected := []uint32{
		0x00000001, // FILE_ATTRIBUTE_READONLY
		0x00000002, // FILE_ATTRIBUTE_HIDDEN
		0x00000004, // FILE_ATTRIBUTE_SYSTEM
		0x00000010, // FILE_ATTRIBUTE_DIRECTORY
		0x00000040, // FILE_ATTRIBUTE_DEVICE
		0x00000100, // FILE_ATTRIBUTE_TEMPORARY
		0x00000200, // FILE_ATTRIBUTE_SPARSE_FILE
		0x00000400, // FILE_ATTRIBUTE_REPARSE_POINT
		0x00000800, // FILE_ATTRIBUTE_COMPRESSED
		0x00001000, // FILE_ATTRIBUTE_OFFLINE
		0x00004000, // FILE_ATTRIBUTE_ENCRYPTED
		0x00008000, // FILE_ATTRIBUTE_INTEGRITY_STREAM
		0x00020000, // FILE_ATTRIBUTE_NO_SCRUB_DATA
		0x00040000, // FILE_ATTRIBUTE_RECALL_ON_OPEN
		0x00080000, // FILE_ATTRIBUTE_PINNED
		0x00100000, // FILE_ATTRIBUTE_UNPINNED
		0x00400000, // FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS
		0x80000000, // unknown future bit
	}
	for _, attrs := range rejected {
		if isPlainWindowsAttributes(attrs | winAttrArchive) {
			t.Fatalf("expected attributes %#x to be rejected", attrs)
		}
	}
}

func TestParseWindowsStreamNames(t *testing.T) {
	defaultOnly := encodeTestStreamInfo([]string{"::$DATA"})
	got, err := parseWindowsStreamNames(defaultOnly)
	if err != nil {
		t.Fatalf("parseWindowsStreamNames(defaultOnly): %v", err)
	}
	if len(got) != 0 {
		t.Fatalf("got streams %v, want empty", got)
	}

	withADS := encodeTestStreamInfo([]string{"::$data", ":Zone.Identifier:$DATA", ":custom:$DATA"})
	got, err = parseWindowsStreamNames(withADS)
	if err != nil {
		t.Fatalf("parseWindowsStreamNames(withADS): %v", err)
	}
	want := []string{":Zone.Identifier:$DATA", ":custom:$DATA"}
	if !slices.Equal(got, want) {
		t.Fatalf("got streams %v, want %v", got, want)
	}

	if got, err := parseWindowsStreamNames(nil); err != nil || len(got) != 0 {
		t.Fatalf("parseWindowsStreamNames(nil) = (%v, %v), want (nil, nil)", got, err)
	}
}

func TestParseWindowsStreamNamesRejectsMalformedBuffers(t *testing.T) {
	cases := []struct {
		name string
		buf  func() []byte
	}{
		{
			name: "truncated_header",
			buf:  func() []byte { return make([]byte, 8) },
		},
		{
			name: "odd_name_length",
			buf: func() []byte {
				b := make([]byte, fileStreamInfoHeaderSize+4)
				binary.LittleEndian.PutUint32(b[4:8], 3)
				return b
			},
		},
		{
			name: "huge_name_length_32bit_overflow",
			buf: func() []byte {
				b := make([]byte, fileStreamInfoHeaderSize+4)
				binary.LittleEndian.PutUint32(b[4:8], 0x7FFFFFFE)
				return b
			},
		},
		{
			name: "max_uint32_name_length",
			buf: func() []byte {
				b := make([]byte, fileStreamInfoHeaderSize+4)
				binary.LittleEndian.PutUint32(b[4:8], 0xFFFFFFFF)
				return b
			},
		},
		{
			name: "next_offset_smaller_than_header",
			buf: func() []byte {
				b := make([]byte, fileStreamInfoHeaderSize+4)
				binary.LittleEndian.PutUint32(b[0:4], 8)
				return b
			},
		},
		{
			name: "next_offset_overlaps_stream_name",
			buf: func() []byte {
				b := make([]byte, fileStreamInfoHeaderSize+32)
				binary.LittleEndian.PutUint32(b[0:4], fileStreamInfoHeaderSize+4)
				binary.LittleEndian.PutUint32(b[4:8], 8)
				return b
			},
		},
		{
			name: "next_offset_out_of_bounds",
			buf: func() []byte {
				b := make([]byte, fileStreamInfoHeaderSize+4)
				binary.LittleEndian.PutUint32(b[0:4], 1024)
				return b
			},
		},
		{
			name: "next_offset_32bit_overflow",
			buf: func() []byte {
				b := make([]byte, fileStreamInfoHeaderSize+4)
				binary.LittleEndian.PutUint32(b[0:4], 0x7FFFFFFE)
				return b
			},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := parseWindowsStreamNames(tc.buf()); err == nil {
				t.Fatalf("expected error for malformed buffer %s", tc.name)
			}
		})
	}
}

func encodeTestStreamInfo(names []string) []byte {
	var out []byte
	for i, name := range names {
		units := utf16.Encode([]rune(name))
		nameBytes := len(units) * 2
		entryLen := (fileStreamInfoHeaderSize + nameBytes + 7) &^ 7
		entry := make([]byte, entryLen)
		if i+1 < len(names) {
			binary.LittleEndian.PutUint32(entry[0:4], uint32(entryLen))
		}
		binary.LittleEndian.PutUint32(entry[4:8], uint32(nameBytes))
		for j, u := range units {
			off := fileStreamInfoHeaderSize + j*2
			binary.LittleEndian.PutUint16(entry[off:off+2], u)
		}
		out = append(out, entry...)
	}
	return out
}
