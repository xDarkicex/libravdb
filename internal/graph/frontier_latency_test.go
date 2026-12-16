package graph

import (
	"slices"
	"testing"
	"time"
)

var frontierClock = func() int64 { return time.Now().UnixNano() }

func BenchmarkTraversalLease(b *testing.B) {
	g, err := NewGraph(testConfig())
	if err != nil {
		b.Fatal(err)
	}
	defer g.Close()
	for i := uint64(1); i <= 32; i++ {
		if err := g.AddEdge(&Txn{ID: 1}, i, i+1, 1, 1); err != nil {
			b.Fatal(err)
		}
	}
	for i := uint64(1); i <= 4000; i++ {
		if err := g.AddEdge(&Txn{ID: 1}, 5000, 5000+i, 1, 1); err != nil {
			b.Fatal(err)
		}
	}
	for _, name := range []string{"Star4000", "Lease", "Chain", "Width4000", "Width12000", "Entry4000", "Entry12000"} {
		b.Run(name, func(b *testing.B) {
			n := 0
			visit := func(id uint64, _, _ int) bool { n++; return true }
			run := func() bool {
				bs, e := g.GetBitset()
				if e != nil {
					b.Fatal(e)
				}
				f, e := g.GetFrontierBuf()
				if e != nil {
					b.Fatal(e)
				}
				defer g.PutBitset(bs)
				defer g.PutFrontierBuf(f)
				switch name {
				case "Star4000":
					n = 0
					e = g.BFS(5000, 1, visit, bs, f)
					if e != nil || n != 4001 {
						b.Fatal(e, n)
					}
				case "Chain":
					n = 0
					e = g.BFS(1, 32, visit, bs, f)
					if e != nil || n != 33 {
						b.Fatal(e, n)
					}
				case "Width4000", "Width12000":
					width := 4000
					if name == "Width12000" {
						width = 12000
					}
					for i := 0; i < width; i++ {
						if !f.Push(uint64(i), 1, i) {
							return false
						}
					}
					for i := 0; i < width; i++ {
						id, band, step := f.Pop()
						if id != uint64(i) || band != 1 || step != i {
							b.Fatal(i, id, band, step)
						}
					}
				case "Entry4000", "Entry12000":
					width := 4000
					if name == "Entry12000" {
						width = 12000
					}
					for i := 0; i < width; i++ {
						if !f.PushEntry(NodeDepth{uint64(i), 1, int32(i)}) {
							return false
						}
					}
					for i := 0; i < width; i++ {
						id, band, step := f.Pop()
						if id != uint64(i) || band != 1 || step != i {
							b.Fatal(i, id, band, step)
						}
					}
				}
				return true
			}
			for range 32 {
				if !run() {
					b.Skip("capacity exceeded")
				}
			}
			samples := make([]int64, b.N)
			b.ResetTimer()
			for i := range samples {
				start := frontierClock()
				if !run() {
					b.Fatal("lost item")
				}
				samples[i] = frontierClock() - start
			}
			b.StopTimer()
			slices.Sort(samples)
			for _, q := range []int{500, 950, 990, 999} {
				b.ReportMetric(float64(samples[(len(samples)*q-1)/1000]), map[int]string{500: "p50-ns", 950: "p95-ns", 990: "p99-ns", 999: "p999-ns"}[q])
			}
		})
	}
}
