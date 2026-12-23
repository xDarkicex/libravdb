package graph

import (
	"sync"
	"testing"

	"github.com/xDarkicex/libravdb/internal/storage"
)

func restoredChain(t *testing.T) *graphStore {
	t.Helper()
	graph, err := NewGraph(DefaultGraphConfig())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { graph.Close() })
	g := graph.(*graphStore)
	rows := make([]storage.GraphRow, 4096)
	for i := range rows {
		rows[i] = storage.GraphRow{Src: uint64(i + 1), Tgt: uint64(i + 2), Weight: 2, Kind: 1, LSN: 10}
	}
	rows[0].Data = []byte{1, '{', '}'}
	if err := g.RestoreGraphRows(rows); err != nil {
		t.Fatal(err)
	}
	if g.index.Lookup(1) != nil || len(g.temporalEdges) != 0 {
		t.Fatal("eager checkpoint expansion")
	}
	return g
}

func TestCheckpointDirectionalHistory(t *testing.T) {
	g := restoredChain(t)
	before, err := g.InboundNeighborsAtLSNWithProperties(2, 9)
	if err != nil || len(before) != 0 {
		t.Fatalf("future edge %v %v", before, err)
	}
	if err := g.ReplayEdgeRemove(1, 2, 1, 20); err != nil {
		t.Fatal(err)
	}
	old, err := g.NeighborsAtLSNWithProperties(1, 10)
	if err != nil || len(old) != 1 || len(old[0].Properties) != 3 {
		t.Fatalf("lost interval %+v %v", old, err)
	}
	now, err := g.InboundNeighbors(2)
	if err != nil || len(now) != 0 {
		t.Fatalf("removed edge %+v %v", now, err)
	}
}

func TestCheckpointAppendAndDrop(t *testing.T) {
	g := restoredChain(t)
	if err := g.ReplayEdgeAdd(2, 7, 3, 2, nil, 20); err != nil {
		t.Fatal(err)
	}
	edges, err := g.NeighborsAtLSN(2, 15)
	if err != nil || len(edges) != 1 || edges[0].Target != 3 {
		t.Fatalf("bad snapshot %v %v", edges, err)
	}
	if err := g.ReplayNodeEdgeDrop(2, 30); err != nil {
		t.Fatal(err)
	}
	for _, id := range []uint64{1, 2} {
		out, err := g.Neighbors(id)
		if err != nil || len(out) != 0 {
			t.Fatalf("drop %d: %v %v", id, out, err)
		}
	}
}

func TestCheckpointBFS(t *testing.T) {
	g := restoredChain(t)
	b, err := g.GetBitset()
	if err != nil {
		t.Fatal(err)
	}
	defer g.PutBitset(b)
	f, err := g.GetFrontierBuf()
	if err != nil {
		t.Fatal(err)
	}
	defer g.PutFrontierBuf(f)
	count := 0
	err = g.BFS(1, 3, func(_ uint64, _, _ int) bool { count++; return true }, b, f)
	if err != nil || count != 4 {
		t.Fatalf("BFS visited %d: %v", count, err)
	}
	if score := g.CentralityAtLSN(904, 10); score != 1 {
		t.Fatalf("degree %f", score)
	}
}

func TestCheckpointConcurrentExpansion(t *testing.T) {
	g := restoredChain(t)
	var wg sync.WaitGroup
	for i := range 12 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			var edges []Edge
			var err error
			if i%2 == 0 {
				edges, err = g.NeighborsAtLSN(88, 10)
			} else {
				edges, err = g.InboundNeighborsAtLSN(89, 10)
			}
			if err != nil || len(edges) != 1 {
				t.Errorf("%v %v", edges, err)
			}
		}()
	}
	wg.Wait()
	if n := len(g.temporalEdges[edgeTemporalKey{Src: 88, Tgt: 89, Kind: 1}].Versions); n != 1 {
		t.Fatalf("versions %d", n)
	}
}

func TestCheckpointClosedEdgeHistory(t *testing.T) {
	g := restoredChain(t)
	row := storage.GraphRow{Src: 5000, Tgt: 1, Weight: 3, Kind: 1, Data: []byte{1, '{', '}'}, LSN: 40}
	if !g.RestoreClosedEdge(row, 50) {
		t.Fatal("closed interval rejected")
	}
	for _, s := range []struct {
		lsn  uint64
		want int
	}{{39, 0}, {40, 1}, {49, 1}, {50, 0}} {
		out, err := g.NeighborsAtLSNWithProperties(5000, s.lsn)
		if err != nil || len(out) != s.want {
			t.Fatalf("outbound %d: %v %v", s.lsn, out, err)
		}
		in, err := g.InboundNeighborsAtLSNWithProperties(1, s.lsn)
		if err != nil || len(in) != s.want {
			t.Fatalf("inbound %d: %v %v", s.lsn, in, err)
		}
	}
	if live, err := g.Neighbors(5000); err != nil || len(live) != 0 {
		t.Fatal("expired edge in live adjacency")
	}
}
