package util

import (
	"testing"
)

func TestSkipMetadataWireParity(t *testing.T) {
	values := []any{nil, JSONNull{}, false, "str", int(4), int64(-2), uint64(9), float32(7), float64(1), []byte{1, 2}, []string{"a", "b"}, []any{"a", true, nil}, map[string]any{"n": int64(1)}}
	for _, v := range values {
		var enc BinaryEncoder
		if err := enc.WriteMetadata(map[string]any{"k": v}); err != nil {
			t.Fatal(err)
		}
		enc.AppendByte(42)
		d := BinaryDecoder{Data: enc.Buf}
		if err := d.SkipMetadata(); err != nil {
			t.Fatal(err)
		}
		eager := BinaryDecoder{Data: enc.Buf}
		if _, err := eager.ReadMetadata(); err != nil {
			t.Fatal(err)
		}
		if d.Off != eager.Off || d.Off != len(enc.Buf)-1 {
			t.Fatalf("%T ended at %d, want %d", v, d.Off, eager.Off)
		}
	}
}

func TestSkipMetadataRejectsInvalidWire(t *testing.T) {
	for _, kind := range []byte{255, valueTypeBytes, valueTypeStringSlice, valueTypeMap, valueTypeInterfaceSlice} {
		var enc BinaryEncoder
		enc.WriteUint32(1)
		enc.WriteString("k")
		enc.AppendByte(kind)
		enc.WriteUint32(^uint32(0))
		d := BinaryDecoder{Data: enc.Buf}
		if err := d.SkipMetadata(); err == nil {
			t.Fatalf("accepted invalid kind or length for %d", kind)
		}
	}
}

func TestMetadataStringMismatch(t *testing.T) {
	var enc BinaryEncoder
	enc.WriteUint32(3)
	enc.WriteString("nested")
	if err := enc.WriteValue([]any{map[string]any{"kind": "ROW"}, true}); err != nil {
		t.Fatal(err)
	}
	enc.WriteString("page")
	if err := enc.WriteValue(8); err != nil {
		t.Fatal(err)
	}
	enc.WriteString("kind")
	if err := enc.WriteValue("CELL"); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		key, want string
		mismatch  bool
	}{
		{"kind", "ROW", true}, {"kind", "CELL", false}, {"KIND", "ROW", false},
		{"page", "9", false}, {"nested", "ROW", false}, {"missing", "", false},
	} {
		d := BinaryDecoder{Data: enc.Buf}
		if d.MetadataStringMismatch(tc.key, tc.want) != tc.mismatch {
			t.Errorf("unexpected predicate for %q = %q", tc.key, tc.want)
		}
	}
	for i := range enc.Buf {
		d := BinaryDecoder{Data: enc.Buf[:i]}
		if d.MetadataStringMismatch("kind", "ROW") {
			t.Fatalf("rejected incomplete input at %d", i)
		}
	}
}
