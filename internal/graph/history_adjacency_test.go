package graph

import (
	"fmt"
	"testing"

	"github.com/xDarkicex/libravdb/internal/storage"
)

func BenchmarkHistoryAdjacency(b *testing.B) {
	for _, size := range []int{128, 32768} {
		store, err := NewGraph(testConfig())
		if err != nil {
			b.Fatal(err)
		}
		g := store.(*graphStore)
		for i := uint64(1); i <= uint64(size); i++ {
			g.RecordEdgeAddLSN(i, i+1, 1, 1, nil, 10)
			g.RecordEdgeRemoveLSN(i, i+1, 1, 20)
		}
		for _, dir := range []string{"Out", "In", "Drop"} {
			b.Run(fmt.Sprintf("%s/%d", dir, size), func(b *testing.B) {
				read := g.NeighborsAtLSNWithProperties
				if dir == "In" {
					read = g.InboundNeighborsAtLSNWithProperties
				}
				if dir == "Drop" {
					for b.Loop() {
						g.recordEdgeCommitLSN(30, nil, nil, []storage.GraphNodeDropOp{{NodeID: 2}})
					}
					return
				}
				for b.Loop() {
					edges, err := read(2, 15)
					if err != nil || len(edges) != 1 {
						b.Fatalf("%v %v", edges, err)
					}
				}
			})
		}
		store.Close()
	}
}
func BenchmarkHistoryBuild(b *testing.B) {
	b.Run("Replay4096", func(b *testing.B) {
		for b.Loop() {
			g := &graphStore{}
			for i := uint64(0); i < 4096; i++ {
				g.RecordEdgeAddLSN(i, i+1, 1, 1, nil, 10)
			}
		}
	})
}

func TestHistoricalAdjacencyMatchesScan(t *testing.T) {
	store, err := NewGraph(testConfig())
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	g := store.(*graphStore)
	// Replay starts out of order. The second insertion promotes page 1.
	for i, pair := range [][2]uint64{{65, 66}, {1, 65}, {65, 65}, {66, 65}, {1, 2}, {2, 1}, {2, 2}} {
		for _, kind := range []uint8{1, 2} {
			g.RecordEdgeAddLSN(pair[0], pair[1], float32(i+1), kind, []byte{byte(i)}, 10)
		}
	}
	g.SetEdgeKindDirection(2, true)
	g.RecordEdgeRemoveLSN(1, 65, 1, 15)
	g.recordEdgeCommitLSN(20, []storage.GraphEdgeOp{{Src: 1, Tgt: 65, Kind: 1, Weight: 9, Properties: []byte{99}}, {Src: 2, Tgt: 66, Kind: 1, Weight: 5}}, []storage.GraphEdgeOp{{Src: 2, Tgt: 1, Kind: 1}}, nil)
	g.recordEdgeCommitLSN(25, nil, nil, []storage.GraphNodeDropOp{{NodeID: 65}})
	g.RecordEdgeAddLSN(65, 66, 8, 2, []byte{44}, 30)
	for key, s := range g.temporalEdges {
		if key.Src == 65 || key.Tgt == 65 {
			for _, v := range s.Versions {
				if v.BeginLSN < 25 && (v.EndLSN == 0 || v.EndLSN > 25) {
					t.Fatalf("drop missed %v", key)
				}
			}
		}
	}
	type entry struct {
		target     uint64
		kind       uint8
		weight     float32
		properties string
	}
	for _, node := range []uint64{1, 2, 3, 65, 66} {
		for _, inbound := range []bool{false, true} {
			for lsn := uint64(9); lsn <= 31; lsn++ {
				want := map[entry]int{}
				for k, s := range g.temporalEdges {
					from, to := k.Src, k.Tgt
					if inbound {
						from, to = to, from
					}
					if from != node {
						if k.Kind != 2 || to != node {
							continue
						}
						to = from
					}
					for _, v := range s.Versions {
						if v.BeginLSN <= lsn && (v.EndLSN == 0 || lsn < v.EndLSN) {
							want[entry{to, k.Kind, v.Weight, string(v.Properties)}]++
						}
					}
				}
				read := g.NeighborsAtLSNWithProperties
				if inbound {
					read = g.InboundNeighborsAtLSNWithProperties
				}
				views, err := read(node, lsn)
				if err != nil {
					t.Fatal(err)
				}
				for _, v := range views {
					key := entry{v.Edge.Target, v.Edge.GetKind(), v.Edge.Weight, string(v.Properties)}
					want[key]--
					if len(v.Properties) > 0 {
						v.Properties[0] ^= 255
					}
				}
				for key, n := range want {
					if n != 0 {
						t.Fatalf("node %d inbound %t LSN %d edge %+v discrepancy %d", node, inbound, lsn, key, n)
					}
				}
			}
		}
	}
}

func TestHistoricalSparseHeads(t *testing.T) {
	var g graphStore
	const high = ^uint64(0)
	for _, node := range []uint64{129, high, 65, 0, 64, 128, high} {
		g.RecordEdgeAddLSN(node, node, 1, 1, nil, 1)
	}
	if len(g.temporalHeads.pages) != 3 || len(g.temporalHeads.sparse) != 1 {
		t.Fatal("unexpected page migration")
	}
	for key, s := range g.temporalEdges {
		if g.temporalHeads.head(key.Src) != s || s.nextAt(key.Src) != nil {
			t.Fatalf("duplicate or missing loop %v", key)
		}
	}
}

func TestHistoricalAdjacencyLiveAndDeleted(t *testing.T) {
	store, err := NewGraph(testConfig())
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	g := store.(*graphStore)
	for _, lsn := range []uint64{10, 20, 30} {
		tx := g.BeginTxn()
		if lsn == 20 {
			err = tx.RemoveEdge(1, 2, 1)
		} else {
			err = tx.AddEdge(1, 2, float32(lsn), 1)
		}
		if err != nil {
			t.Fatal(err)
		}
		if err = tx.ApplyInMemoryAtLSN(lsn); err != nil {
			t.Fatal(err)
		}
	}
	for _, tc := range []struct {
		lsn    uint64
		weight float32
	}{{9, 0}, {10, 10}, {19, 10}, {20, 0}, {29, 0}, {30, 30}} {
		for _, in := range []bool{false, true} {
			read, node, target := g.NeighborsAtLSNWithProperties, uint64(1), uint64(2)
			if in {
				read, node, target = g.InboundNeighborsAtLSNWithProperties, 2, 1
			}
			got, err := read(node, tc.lsn)
			if err != nil {
				t.Fatal(err)
			}
			if tc.weight == 0 && len(got) == 0 {
				continue
			}
			if tc.weight == 0 || len(got) != 1 || got[0].Edge.Target != target || got[0].Edge.Weight != tc.weight {
				t.Fatalf("LSN %d inbound %t: %v", tc.lsn, in, got)
			}
		}
	}
}
