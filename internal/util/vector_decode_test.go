package util

import (
	"encoding/binary"
	"math"
	"testing"
)

func TestReadVectorOwnershipAndBounds(t *testing.T) {
	data := []byte{0}
	for _, word := range []uint32{2, 0x80000000, 0x7fc00001, 42} {
		data = binary.LittleEndian.AppendUint32(data, word)
	}
	for end := 1; end < 13; end++ {
		dec := BinaryDecoder{Data: data[:end], Off: 1}
		if _, err := dec.ReadVector(); err == nil {
			t.Fatalf("accepted truncated vector at %d", end)
		}
	}
	dec := BinaryDecoder{Data: data, Off: 1}
	v, err := dec.ReadVector()
	if err != nil {
		t.Fatal(err)
	}
	if n, err := dec.ReadUint32(); err != nil || n != 42 {
		t.Fatalf("following field %d, %v", n, err)
	}
	clear(data)
	if len(v) != 2 || math.Float32bits(v[0]) != 0x80000000 || math.Float32bits(v[1]) != 0x7fc00001 {
		t.Fatalf("changed float bits: %v", v)
	}
}
