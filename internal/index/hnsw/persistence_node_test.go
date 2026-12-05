package hnsw

import (
	"bytes"
	"context"
	"encoding/binary"
	"runtime"
	"testing"

	"github.com/xDarkicex/libravdb/internal/util"
)

func TestReadNodesOwnsOffHeapMemory(t *testing.T) {
	idx, err := NewHNSW(&Config{Dimension: 2, M: 8, EfConstruction: 32, EfSearch: 16, ML: 1, Metric: util.L2Distance})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := idx.Close(); err != nil {
			t.Error(err)
		}
	})
	var data bytes.Buffer
	for _, value := range []any{uint32(1), uint8(1), uint32(0), uint32(1), uint8('a'), uint32(2), float32(1), float32(2), uint32(0)} {
		if err := binary.Write(&data, binary.LittleEndian, value); err != nil {
			t.Fatal(err)
		}
	}
	if err := idx.readNodes(context.Background(), &data); err != nil {
		t.Fatal(err)
	}
	runtime.GC()
	if node := idx.nodes.Get(0); node == nil || node.Ordinal != 0 || node.Level != 0 {
		t.Fatalf("invalid restored node: %+v", node)
	}
}
