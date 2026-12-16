package libravdb

import (
	"math/rand"
	"testing"
)

func denseGraph(n int) *packedGraph {
	g := &packedGraph{out: make([][]int, n)}
	for i := range g.out {
		for j := range g.out {
			if (i+j)%4 != 0 {
				g.out[i] = append(g.out[i], j)
			}
		}
	}
	return g
}
func BenchmarkPackedDense(b *testing.B) {
	g := denseGraph(512)
	for b.Loop() {
		if _, err := g.walk(b.Context(), 0, 64, 0, 8, nil); err != nil {
			b.Fatal(err)
		}
	}
}
func BenchmarkPackedDenseCold(b *testing.B) {
	g := denseGraph(512)
	for b.Loop() {
		g.measured = false
		if _, err := g.walk(b.Context(), 0, 64, 0, 8, nil); err != nil {
			b.Fatal(err)
		}
	}
}
func TestPackedReference(t *testing.T) {
	r := rand.New(rand.NewSource(17))
	for _, degree := range []int{2, 18, 58} {
		g := &packedGraph{out: make([][]int, 73)}
		for i := range g.out {
			for range degree {
				g.out[i] = append(g.out[i], r.Intn(73))
			}
		}
		for lower := 0; lower <= 5; lower++ {
			got, err := g.walk(t.Context(), 0, 64, lower, 5, nil)
			if err != nil {
				t.Fatal(err)
			}
			for s := 0; s < 64; s++ {
				cur := map[int]bool{s: true}
				want := map[int]bool{}
				for d := 0; d <= 5; d++ {
					next := map[int]bool{}
					for i := range cur {
						if d >= lower {
							want[i] = true
						}
						for _, j := range g.out[i] {
							next[j] = true
						}
					}
					cur = next
				}
				for i, m := range got {
					if (m&(1<<s) != 0) != want[i] {
						t.Fatal(degree, lower, i, s)
					}
				}
			}
		}
	}
}
