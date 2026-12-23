package singlefile

import (
	"bytes"
	"encoding/binary"
	"hash/crc32"
	"testing"
)

func TestPackWALChecksumsAndBoundaries(t *testing.T) {
	mk := func(typ uint16, body []byte) []byte {
		b := make([]byte, 56+len(body))
		le := binary.LittleEndian
		le.PutUint32(b, chunkMagic)
		le.PutUint16(b[4:], chunkTypeWAL)
		le.PutUint32(b[8:], uint32(len(body)+40))
		le.PutUint16(b[22:], typ)
		le.PutUint64(b[24:], 42)
		le.PutUint32(b[48:], uint32(len(body)))
		le.PutUint32(b[52:], crc32.Checksum(body, castagnoli))
		copy(b[56:], body)
		le.PutUint32(b[12:], crc32.Checksum(b[16:], castagnoli))
		return b
	}
	body := bytes.Repeat([]byte("sample"), 1000)
	put := mk(recordTypeRecordPut, body)
	begin, end := mk(recordTypeTxBegin, nil), mk(recordTypeTxCommit, []byte{3, 4, 5})
	src := bytes.Join([][]byte{begin, put, end}, nil)
	packed, changed, err := packWAL(src)
	if err != nil || !changed || len(packed) >= len(src) || !bytes.HasPrefix(packed, begin) || !bytes.HasSuffix(packed, end) {
		t.Fatalf("packing failed %v", err)
	}
	record, rest, err := nextGraphFrame(packed[len(begin):])
	if err != nil || record.Header.LSN != 42 || !bytes.Equal(record.Payload, body) || !bytes.Equal(rest, end) {
		t.Fatalf("bad round trip %v", err)
	}
	again, _, err := packWAL(packed)
	if err != nil || !bytes.Equal(packed, again) {
		t.Fatal("recompressed a packed record")
	}
	for _, bad := range [][]byte{src[:len(src)-1], src[:2], append(bytes.Clone(src[:100]), src[101:]...)} {
		if _, _, err := packWAL(bad); err == nil {
			t.Fatal("accepted invalid WAL")
		}
	}
	if _, err := expandPackedPut([]byte{packedPut, 255, 255, 255, 255}); err == nil {
		t.Fatal("accepted impossible size")
	}
}
