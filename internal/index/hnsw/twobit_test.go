package hnsw

import (
	"github.com/xDarkicex/libravdb/internal/util"
	"math"
	"math/rand"
	"slices"
	"testing"
)

func TestTwoBit(t *testing.T) {
	r := rand.New(rand.NewSource(4))
	for _, n := range []int{1, 63, 64, 65, 129} {
		v, w := make([]float32, n), make([]float32, n)
		for i := range v {
			v[i] = float32(r.NormFloat64())
			w[i] = float32(r.NormFloat64())
		}
		a, b := encodeTwoBit(v), encodeTwoBit(w)
		decode := func(c *twoBit, i int) float64 {
			p := c.planes[i/64]
			k := i % 64
			y := c.level[(p[1]>>k)&1]
			if p[0]&(1<<k) != 0 {
				return -y
			}
			return y
		}
		var dot, l2 float64
		for i := range v {
			x, y := decode(a, i), decode(b, i)
			dot += x * y
			l2 += (x - y) * (x - y)
		}
		for metric, want := range map[util.DistanceMetric]float64{util.L2Distance: l2, util.InnerProduct: -dot, util.CosineDistance: 1 - dot/math.Sqrt(a.norm2*b.norm2)} {
			if math.Abs(float64(a.distance(b, metric))-want) > 1e-5*max(1, math.Abs(want)) {
				t.Fatal(n, metric)
			}
		}
	}
	for _, metric := range []util.DistanceMetric{0, 1, 2} {
		h, v := navigationFixture(t, metric)
		hits := 0
		for _, q := range v[512:] {
			got, e := h.SearchIDsWithEf(WithTwoBitNavigation(t.Context()), q, 10, 64, nil)
			if e != nil || len(got) != 10 {
				t.Fatal(e)
			}
			truth := make([]float32, 512)
			for i, x := range v[:512] {
				truth[i] = h.distance(q, x)
			}
			slices.Sort(truth)
			for _, r := range got {
				if r.Score != h.distance(q, v[r.Ordinal]) {
					t.Fatal(r)
				}
				if r.Score <= truth[9] {
					hits++
				}
			}
		}
		t.Log(metric, hits)
		if hits < 200 {
			t.Fatal(hits)
		}
	}
}
func BenchmarkTwoBit(b *testing.B) {
	h, v := navigationFixture(b, util.L2Distance)
	ctx := WithTwoBitNavigation(b.Context())
	i := 0
	for b.Loop() {
		if _, e := h.SearchIDsWithEf(ctx, v[512+i%32], 10, 64, nil); e != nil {
			b.Fatal(e)
		}
		i++
	}
}
