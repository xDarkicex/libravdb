package hnsw

import "testing"

func BenchmarkGreedyDistance(b *testing.B) {
	v := benchmarkVectors(1024, 42)
	h := buildBenchmarkIndex(b, v, benchmarkIDs(len(v)))
	defer h.Close()
	queries := benchmarkVectors(64, 99)
	ep := h.getEntryPoint()
	ctx := b.Context()
	for _, parallel := range []bool{false, true} {
		name := "Serial"
		if parallel {
			name = "Parallel"
		}
		b.Run(name, func(b *testing.B) {
			h.ResetDistanceToQueryCount()
			run := func(i int) {
				if _, ok, err := h.greedySearchLevelValue(ctx, queries[i%len(queries)], ep, 1, nil); err != nil || !ok {
					b.Error(err)
				}
			}
			if parallel {
				b.RunParallel(func(pb *testing.PB) {
					for i := 0; pb.Next(); i++ {
						run(i)
					}
				})
			} else {
				for i := 0; i < b.N; i++ {
					run(i)
				}
			}
			b.ReportMetric(float64(h.DistanceToQueryCount())/float64(b.N), "distances/op")
		})
	}
}

func TestGreedyDistanceAccounting(t *testing.T) {
	v := benchmarkVectors(256, 42)
	h := buildBenchmarkIndex(t, v, benchmarkIDs(len(v)))
	defer h.Close()
	distance := h.distance
	var calls int64
	h.distance = func(a, b []float32) float32 { calls++; return distance(a, b) }
	h.ResetDistanceToQueryCount()
	for _, q := range benchmarkVectors(16, 99) {
		got, ok, err := h.greedySearchLevelValue(t.Context(), q, h.getEntryPoint(), 1, nil)
		if err != nil || !ok {
			t.Fatal(err)
		}
		if want := distance(q, h.nodes.Get(got.ID).Vector); got.Distance != want {
			t.Fatalf("distance %v want %v", got.Distance, want)
		}
		if count := h.DistanceToQueryCount(); count != calls || calls == 0 {
			t.Fatalf("counter %d, calls %d", count, calls)
		}
	}
}
