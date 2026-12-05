package util

import (
	"encoding/binary"
	"fmt"
	"strings"
	"testing"
)

var decodedStringSink string

func BenchmarkBinaryDecoderReadString(b *testing.B) {
	data := make([]byte, 4, 260)
	binary.LittleEndian.PutUint32(data, 256)
	data = append(data, strings.Repeat("x", 256)...)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		dec := BinaryDecoder{Data: data}
		value, err := dec.ReadString()
		if err != nil {
			b.Fatal(err)
		}
		decodedStringSink = value
	}
}

func TestBinaryDecoderReadStringMatchesReadBytes(t *testing.T) {
	cases := [][]byte{
		nil, {1, 0}, {0, 0, 0, 0}, {3, 0, 0, 0, 'a'},
		{1, 0, 0, 0, 'x', 'y'}, {1, 0, 4, 0},
	}
	for i, data := range cases {
		t.Run(fmt.Sprint(i), func(t *testing.T) {
			stringsDecoder := BinaryDecoder{Data: data}
			bytesDecoder := BinaryDecoder{Data: data}
			got, gotErr := stringsDecoder.ReadString()
			want, wantErr := bytesDecoder.ReadBytes()
			if fmt.Sprint(gotErr) != fmt.Sprint(wantErr) || got != string(want) || stringsDecoder.Off != bytesDecoder.Off {
				t.Fatalf("string=(%q,%v,%d), bytes=(%q,%v,%d)", got, gotErr, stringsDecoder.Off, want, wantErr, bytesDecoder.Off)
			}
		})
	}
}

func TestBinaryDecoderReadStringOwnership(t *testing.T) {
	data := []byte{3, 0, 0, 0, 'a', 'b', 'c'}
	dec := BinaryDecoder{Data: data}
	value, err := dec.ReadString()
	if err != nil {
		t.Fatal(err)
	}
	clear(data)
	if value != "abc" || dec.Off != 7 {
		t.Fatalf("got %q at offset %d", value, dec.Off)
	}
}
