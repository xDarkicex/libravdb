package graph

import (
	"github.com/xDarkicex/libravdb/internal/storage"
	"testing"
)

func TestHistoryVersionUpperBound(t *testing.T) {
	g := &graphStore{}
	for i := uint64(1); i <= 512; i++ {
		g.RecordEdgeAddLSN(1, 2, float32(i), 1, nil, 4*i)
		if i%3 == 0 {
			g.RecordEdgeAddLSN(1, 2, -float32(i), 1, nil, 4*i)
		}
		if i%5 == 0 {
			g.RecordEdgeRemoveLSN(1, 2, 1, 4*i+2)
		}
	}
	state := g.temporalEdges[edgeTemporalKey{Src: 1, Tgt: 2, Kind: 1}]
	for lsn := uint64(0); lsn <= 2051; lsn++ {
		i := lsn / 4
		want := float32(i)
		if i%3 == 0 {
			want = -want
		}
		visible := i != 0 && (i%5 != 0 || lsn%4 < 2)
		v, ok := visibleEdgeVersion(state, lsn)
		if ok != visible || ok && v.Weight != want {
			t.Fatalf("LSN %d: %v %v want %v %v", lsn, v, ok, want, visible)
		}
	}
}

func TestHistoryHubRefresh(t *testing.T) {
	store, err := NewGraph(testConfig())
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	g := store.(*graphStore)
	check := func(lsn uint64, out, in int) {
		t.Helper()
		for _, reverse := range []bool{false, true} {
			want := out
			if reverse {
				want = in
			}
			got, err := g.orientedAtLSN(1, lsn, reverse)
			if err != nil || len(got) != want {
				t.Fatalf("LSN %d reverse %v: got %d want %d err %v", lsn, reverse, len(got), want, err)
			}
			for i, v := range got {
				if i > 0 && v.Edge.Target >= got[i-1].Edge.Target {
					t.Fatal("duplicate or reordered target", v)
				}
			}
		}
	}
	for i := uint64(1); i <= 64; i++ {
		g.RecordEdgeAddLSN(1, i, 1, 2, nil, 10)
	}
	check(10, 64, 1)
	g.RecordEdgeAddLSN(1, 65, 1, 2, nil, 10)
	check(10, 65, 1)
	g.SetEdgeKindDirection(2, true)
	check(10, 65, 65)
	g.RecordEdgeAddLSN(1, 66, 1, 1, nil, 11)
	check(11, 66, 65)
	g.RecordEdgeRemoveLSN(1, 2, 2, 12)
	check(12, 65, 64)
	g.SetEdgeKindDirection(2, false)
	check(10, 65, 1)
	check(9, 0, 0)
}

func TestHistoryCentralityInvalidation(t *testing.T) {
	g := &graphStore{}
	check := func(lsn uint64, want ...float64) {
		t.Helper()
		for i, w := range want {
			if got := g.CentralityAtLSN(uint64(i+1), lsn); got != w {
				t.Fatalf("LSN %d node %d: %v want %v", lsn, i+1, got, w)
			}
		}
	}
	check(10, 0, 0, 0)
	g.RecordEdgeAddLSN(1, 2, 1, 1, nil, 10)
	check(10, 0, 1, 0)
	g.RecordEdgeAddLSN(1, 2, 1, 2, nil, 10)
	g.RecordEdgeAddLSN(3, 3, 1, 1, nil, 10)
	check(10, 0, 1, 0.5)
	g.RecordEdgeRemoveLSN(1, 2, 1, 10)
	check(10, 0, 1, 1)
	g.recordEdgeCommitLSN(10, []storage.GraphEdgeOp{{Src: 2, Tgt: 3, Kind: 1}}, nil, nil)
	check(10, 0, 0.5, 1)
	check(9, 0, 0, 0)
	check(11, 0, 0.5, 1)
	g.recordEdgeCommitLSN(11, nil, nil, []storage.GraphNodeDropOp{{NodeID: 3}})
	check(11, 0, 1, 0)
	check(10, 0, 0.5, 1)
}
