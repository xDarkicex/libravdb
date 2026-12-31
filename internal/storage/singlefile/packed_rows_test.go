package singlefile

import (
	"bytes"
	"runtime"
	"slices"
	"testing"

	"github.com/xDarkicex/libravdb/internal/util"
)

func TestDenseGraphOrder(t *testing.T) {
	keys := []uint64{3, 0, 1, 0, 3, 3, 1, 2}
	counts := []uint32{111, 222, 0, 1}
	order := make([]uint32, len(keys))
	denseGraphOrder(order, keys, counts)
	if !slices.Equal(order, []uint32{1, 3, 2, 6, 7, 0, 4, 5}) {
		t.Fatal(order)
	}
}

func TestPackedRowEncoding(t *testing.T) {
	values := [][]byte{[]byte(""), []byte("a"), []byte("abc"), []byte("z"), []byte("b"), []byte("xyz")}
	rows := PackRows([]string{"z", "id", "a"}, []int{2, 0}, values)
	if len(rows) != 2 {
		t.Fatal("missing rows")
	}
	clear(values)
	runtime.GC()
	defer runtime.KeepAlive(rows)
	for i, m := range []map[string]any{{"z": "", "a": "abc"}, {"z": "z", "a": "xyz"}} {
		var enc util.BinaryEncoder
		if err := enc.WriteMetadata(m); err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(rows[i].MetadataBytes(), enc.Buf) {
			t.Fatal("wire mismatch")
		}
		for k, v := range m {
			d := util.BinaryDecoder{Data: rows[i].MetadataBytes()}
			b, ok := d.MetadataText(k)
			if !ok || string(b) != v {
				t.Fatalf("%s=%q", k, b)
			}
		}
	}
}
