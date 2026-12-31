package graph

import (
	"testing"

	"github.com/xDarkicex/libravdb/internal/storage"
)

func TestInitialBulkEpoch(t *testing.T) {
	store, err := NewGraph(DefaultGraphConfig())
	if err != nil {
		t.Fatal(err)
	}
	g := store.(*graphStore)
	defer g.Close()
	tx := g.BeginTxnFor("rows")
	for i := uint64(1); i <= 4096; i++ {
		if err := tx.AddEdgeWithPropertiesJSON(i, i+1, 2, 1, []byte{1, '{', '}'}); err != nil {
			t.Fatal(err)
		}
	}
	tx.RemapNodeIDs(map[uint64]uint64{999999: 5})
	if tx.orderedOps != nil {
		t.Fatal("unrelated record allocated an edge log")
	}
	if err := tx.ApplyInMemoryAtLSN(10); err != nil {
		t.Fatal(err)
	}
	if len(g.checkpoint.batches) != 1 || g.checkpoint.batches[0].bulk == nil || g.index.Lookup(1) != nil {
		t.Fatal("expected arena-backed initial epoch")
	}
	clear(tx.adds[0].Properties)
	if before, err := g.InboundNeighborsAtLSNWithProperties(2, 9); err != nil || len(before) != 0 {
		t.Fatal(before, err)
	}
	if err := g.ReplayEdgeRemove(1, 2, 1, 20); err != nil {
		t.Fatal(err)
	}
	old, err := g.NeighborsAtLSNWithProperties(1, 10)
	if err != nil || len(old) != 1 || string(old[0].Properties) != "\x01{}" {
		t.Fatal(old, err)
	}
	if now, err := g.InboundNeighbors(2); err != nil || len(now) != 0 {
		t.Fatal(now, err)
	}
	if err := g.ReplayNodeEdgeDrop(4096, 30); err != nil {
		t.Fatal(err)
	}
	if last, err := g.Neighbors(4095); err != nil || len(last) != 0 {
		t.Fatal(last, err)
	}
}

func TestSparseBulkFallback(t *testing.T) {
	rows := make([]storage.GraphEdgeOp, 4096)
	rows[len(rows)-1].Tgt = 1 << 60
	if new(graphStore).publishInitialEdges(rows, 42) {
		t.Fatal("sparse endpoints accepted")
	}
}

func BenchmarkInitialBulkEpoch(b *testing.B) {
	rows := make([]storage.GraphEdgeOp, 65536)
	for i := range rows {
		rows[i] = storage.GraphEdgeOp{Collection: "rows", Src: uint64(i + 1), Tgt: uint64(i + 2), Weight: 1, Kind: 2, Properties: []byte{1, '{', '}'}}
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		b.StopTimer()
		store, err := NewGraph(DefaultGraphConfig())
		if err != nil {
			b.Fatal(err)
		}
		tx := store.(*graphStore).BeginTxnFor("rows")
		if err := tx.TakePreparedEdges(rows); err != nil {
			b.Fatal(err)
		}
		b.StartTimer()
		if err := tx.ApplyInMemoryAtLSN(10); err != nil {
			b.Fatal(err)
		}
		b.StopTimer()
		if err := store.Close(); err != nil {
			b.Fatal(err)
		}
		b.StartTimer()
	}
}
