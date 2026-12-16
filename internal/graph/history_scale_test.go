package graph

import "testing"

func BenchmarkHistoryScale(b *testing.B) {
	store, err := NewGraph(testConfig())
	if err != nil {
		b.Fatal(err)
	}
	defer store.Close()
	g := store.(*graphStore)
	for i := uint64(2); i <= 4097; i++ {
		g.RecordEdgeAddLSN(1, i, 1, 1, nil, 10)
	}
	for _, in := range []bool{false, true} {
		name, read, want := "FanOut", g.NeighborsAtLSNWithProperties, 4096
		if in {
			name, read, want = "Reverse", g.InboundNeighborsAtLSNWithProperties, 0
		}
		b.Run(name, func(b *testing.B) {
			for b.Loop() {
				edges, err := read(1, 10)
				if err != nil || len(edges) != want {
					b.Fatal(err, len(edges))
				}
			}
		})
	}
	for i := uint64(1); i <= 4096; i++ {
		g.RecordEdgeAddLSN(2, 3, float32(i), 1, nil, i)
	}
	for _, tc := range []struct {
		name string
		lsn  uint64
	}{{"Old", 2}, {"Middle", 2048}, {"Latest", 4096}} {
		b.Run(tc.name, func(b *testing.B) {
			for b.Loop() {
				edges, err := g.NeighborsAtLSNWithProperties(2, tc.lsn)
				if err != nil || len(edges) != 1 || edges[0].Edge.Weight != float32(tc.lsn) {
					b.Fatal(err, edges)
				}
			}
		})
	}
	b.Run("Versions", func(b *testing.B) {
		for b.Loop() {
			s := &graphStore{}
			for i := uint64(1); i <= 4096; i++ {
				s.RecordEdgeAddLSN(1, 2, 1, 1, nil, i)
			}
		}
	})
	for _, vary := range []bool{false, true} {
		name := "SameSnapshot"
		if vary {
			name = "ChangingSnapshot"
		}
		b.Run(name, func(b *testing.B) {
			lsn := uint64(10)
			for b.Loop() {
				if vary {
					lsn = 21 - lsn
				}
				if g.CentralityAtLSN(2, lsn) != 0.5 {
					b.Fatal("wrong centrality")
				}
			}
		})
	}
}

func BenchmarkHistoryLiveHub(b *testing.B) {
	store, err := NewGraph(DefaultGraphConfig())
	if err != nil {
		b.Fatal(err)
	}
	defer store.Close()
	g := store.(*graphStore)
	tx := g.BeginTxn()
	for i := uint64(2); i < 1026; i++ {
		if err := tx.AddEdge(1, i, 1, 1); err != nil {
			b.Fatal(err)
		}
	}
	if err := tx.ApplyInMemoryAtLSN(10); err != nil {
		b.Fatal(err)
	}
	b.Run("Forward", func(b *testing.B) {
		for b.Loop() {
			v, e := g.NeighborsAtLSNWithProperties(1, 10)
			if e != nil || len(v) != 1024 {
				b.Fatal(e, len(v))
			}
		}
	})
	b.Run("Reverse", func(b *testing.B) {
		for b.Loop() {
			v, e := g.InboundNeighborsAtLSNWithProperties(1, 10)
			if e != nil || len(v) != 0 {
				b.Fatal(e, len(v))
			}
		}
	})
}
