package graph

import (
	"slices"
	"testing"
)

// The tree has unique paths, so even older implementations that fail
// to remember high IDs can be checked for equivalent traversal results.
func BenchmarkTraversalVisited(b *testing.B) {
	for _, name := range []string{"Dense", "Sparse", "Tuple", "Multi", "Variable", "Overflow"} {
		b.Run(name, func(b *testing.B) {
			g, err := NewGraph(testConfig())
			if err != nil {
				b.Fatal(err)
			}
			defer g.Close()
			multi := name == "Multi" || name == "Variable"
			const high = uint64(1) << 22
			root := uint64(1)
			if name == "Sparse" || name == "Tuple" {
				root += high
			}
			add := func(from, to uint64, kind uint8) {
				if e := g.AddEdge(&Txn{ID: 1}, from, to, 1, kind); e != nil {
					b.Fatal(e)
				}
			}
			edges := []EdgePlan{{Dir: 1, KindSet: NewKindSet(1), Min: 1, Max: 1}, {Dir: 1, KindSet: NewKindSet(2), Min: 1, Max: 2}}
			if name == "Tuple" {
				edges = edges[:1]
				edges[0].Max = 2
			}
			if name == "Variable" {
				edges[0].Max = 2
			}
			for i := uint64(1); i <= 64; i++ {
				add(root, root+i, 1)
				kind := uint8(1)
				if multi {
					kind = 2
				}
				add(root+i, root+64+i, kind)
				if multi {
					add(root+64+i, root+128+i, 2)
				}
			}
			var n int
			var sum uint64
			visitor := func(id uint64, band, step int) bool {
				if !multi || band == 1 && step > 0 {
					n++
					sum += id - root
				}
				return true
			}
			run := func() bool {
				bs, e := g.GetBitset()
				if e != nil {
					b.Fatal(e)
				}
				defer g.PutBitset(bs)
				if name == "Overflow" {
					bs.Clear()
					for i := uint64(0); i < 512; i++ {
						bs.Set(high + i*131)
					}
					for i := uint64(0); i < 512; i++ {
						if !bs.Test(high + i*131) {
							return false
						}
					}
					return true
				}
				f, e := g.GetFrontierBuf()
				if e != nil {
					b.Fatal(e)
				}
				defer g.PutFrontierBuf(f)
				n = 0
				sum = 0
				if name == "Tuple" || multi {
					e = g.BFSPattern(root, edges, 3, visitor, bs, f)
				} else {
					e = g.BFS(root, 2, visitor, bs, f)
				}
				if e != nil {
					b.Fatal(e)
				}
				if multi {
					return n == 128 && sum == (65+192)*64
				}
				return n == 129 && sum == 128*129/2
			}
			for range 32 {
				if !run() {
					b.Fatalf("incomplete %s results: n=%d sum=%d", name, n, sum)
				}
			}
			samples := make([]int64, b.N)
			b.ResetTimer()
			for i := range samples {
				start := frontierClock()
				if !run() {
					b.Fatal("incorrect result")
				}
				samples[i] = frontierClock() - start
			}
			b.StopTimer()
			slices.Sort(samples)
			for q, label := range map[int]string{500: "p50-ns", 950: "p95-ns", 990: "p99-ns", 999: "p999-ns"} {
				b.ReportMetric(float64(samples[(len(samples)*q-1)/1000]), label)
			}
		})
	}
}
