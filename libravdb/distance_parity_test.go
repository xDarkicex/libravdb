package libravdb

import (
	"slices"
	"testing"
)

func TestDistanceParity(t *testing.T) {
	for _, n := range []int{1, 17, 64, 129, 512} {
		g := denseGraph(n)
		a, b := make([]DistanceCentrality, n), make([]DistanceCentrality, n)
		if e := g.queueDistances(t.Context(), a); e != nil {
			t.Fatal(e)
		}
		if e := g.packedDistances(t.Context(), b); e != nil {
			t.Fatal(e)
		}
		if !slices.Equal(a, b) {
			t.Fatal(n)
		}
	}
}
func BenchmarkDistanceDenseCold(b *testing.B) {
	g := denseGraph(512)
	for b.Loop() {
		g.measured = false
		g.in = nil
		g.dense = false
		if _, e := g.centrality(b.Context()); e != nil {
			b.Fatal(e)
		}
	}
}
