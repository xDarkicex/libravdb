package hnsw

import (
	"fmt"
	"github.com/xDarkicex/libravdb/internal/quant"
	"github.com/xDarkicex/libravdb/internal/util"
	"math"
	"math/rand"
	"slices"
	"testing"
)

func navigationFixture(b testing.TB, metric util.DistanceMetric) (*Index, [][]float32) {
	r := rand.New(rand.NewSource(33))
	h, err := NewHNSW(&Config{Dimension: 64, M: 12, EfConstruction: 32, EfSearch: 64, ML: 1 / math.Log(12), RandomSeed: 42, Metric: metric, Quantization: &quant.QuantizationConfig{Type: quant.ScalarQuantization, Bits: 4, TrainRatio: .2}})
	if err != nil {
		b.Fatal(err)
	}
	b.Cleanup(func() { h.Close() })
	vs := make([][]float32, 544)
	for i := range vs {
		v := make([]float32, 64)
		var norm float64
		for j := range v {
			v[j] = float32(r.NormFloat64())
			norm += float64(v[j] * v[j])
		}
		if metric == util.CosineDistance {
			for j := range v {
				v[j] /= float32(math.Sqrt(norm))
			}
		}
		vs[i] = v
		if i < 512 {
			if err := h.Insert(b.Context(), &VectorEntry{ID: fmt.Sprint(i), Vector: v}); err != nil {
				b.Fatal(err)
			}
		}
	}
	return h, vs
}
func TestRerankBudget(t *testing.T) {
	h, v := navigationFixture(t, util.L2Distance)
	for _, n := range []int{1, 32, 64, 0} {
		got, e := h.SearchIDsWithEf(WithRerankBudget(t.Context(), n), v[512], 10, 64, nil)
		if e != nil || len(got) != 10 {
			t.Fatal(n, e)
		}
		for i, r := range got {
			if r.Score != h.distance(v[512], v[r.Ordinal]) || i > 0 && r.Score < got[i-1].Score {
				t.Fatal(n, i, r)
			}
		}
	}
}
func BenchmarkBudget(b *testing.B) {
	h, v := navigationFixture(b, util.L2Distance)
	for _, budget := range []int{0, 32} {
		b.Run(fmt.Sprint(budget), func(b *testing.B) {
			ctx := WithRerankBudget(b.Context(), budget)
			i := 0
			for b.Loop() {
				if _, e := h.SearchIDsWithEf(ctx, v[512+i%32], 10, 64, nil); e != nil {
					b.Fatal(e)
				}
				i++
			}
		})
	}
}
func BenchmarkNavigationMetrics(b *testing.B) {
	for _, metric := range []util.DistanceMetric{util.L2Distance, util.CosineDistance, util.InnerProduct} {
		b.Run(fmt.Sprint(metric), func(b *testing.B) {
			h, v := navigationFixture(b, metric)
			i := 0
			for b.Loop() {
				got, e := h.SearchIDsWithEf(b.Context(), v[512+i%32], 10, 64, nil)
				if e != nil || len(got) != 10 {
					b.Fatal(e, len(got))
				}
				i++
			}
		})
	}
}

// Use the actual level-zero search and its visit generation. Upper-layer
// routing is excluded from V, since only level zero supplies the final beam.
func TestNavigationCoverage(t *testing.T) {
	for _, metric := range []util.DistanceMetric{util.L2Distance, util.CosineDistance, util.InnerProduct} {
		h, v := navigationFixture(t, metric)
		scratch := h.acquireSearchScratchWithEF(64)
		var losses [5]int
		for _, q := range v[512:] {
			truth := make([]util.Candidate, 512)
			for i, x := range v[:512] {
				truth[i] = util.Candidate{ID: uint32(i), Distance: h.distance(q, x)}
			}
			slices.SortFunc(truth, compareCandidateValues)
			state := h.quantizer.PrepareQuery(q)
			ep := h.getEntryPoint()
			for level := h.getMaxLevel(); level > 0; level-- {
				c, ok, e := h.greedySearchLevelValue(t.Context(), q, ep, level, state)
				if e != nil {
					t.Fatal(e)
				}
				if ok {
					ep = h.nodes.Get(c.ID)
				}
			}
			beam, e := h.searchLevelValuesWithScratch(t.Context(), q, ep, 64, 0, true, scratch, state, nil, true)
			if e != nil {
				t.Fatal(e)
			}
			contains := func(set []util.Candidate, id uint32) bool {
				for _, c := range set {
					if c.ID == id {
						return true
					}
				}
				return false
			}
			selected := slices.Clone(beam[:min(32, len(beam))])
			h.rerankSearchCandidateValues(q, selected)
			for _, x := range truth[:10] {
				switch {
				case scratch.visitedMarks[x.ID] != scratch.visitMark:
					losses[0]++
				case !contains(beam, x.ID):
					losses[1]++
				case !contains(selected, x.ID):
					losses[2]++
				case !contains(selected[:min(10, len(selected))], x.ID):
					losses[3]++
				default:
					losses[4]++
				}
			}
		}
		h.releaseSearchScratch(scratch)
		t.Logf("metric=%v traversal/retention/budget/scoring/hits=%v", metric, losses)
		if losses[3] != 0 || losses[4] < 310 {
			t.Fatal(losses)
		}
	}
}

func TestNavigationMetricScale(t *testing.T) {
	for _, m := range []util.DistanceMetric{util.CosineDistance, util.InnerProduct} {
		h, v := navigationFixture(t, m)
		n := h.nodes.Get(500)
		if n.CompressedVector == nil {
			t.Fatal("untrained")
		}
		d, e := h.distanceToNode(v[512], n, nil)
		if e != nil || d != h.distance(v[512], v[500]) {
			t.Fatal(d, e)
		}
		compressed := &Node{Slot: SentinelNodeID, CompressedVector: n.CompressedVector}
		x, e := h.getNodeVector(compressed)
		if e != nil {
			t.Fatal(e)
		}
		if m == util.CosineDistance && math.Abs(float64(util.InnerProduct_func(x, x))+1) > 1e-5 {
			t.Fatal("norm")
		}
		d, e = h.distanceToNode(v[512], compressed, nil)
		if e != nil || d != h.distance(v[512], x) {
			t.Fatal(d, e)
		}
	}
}
