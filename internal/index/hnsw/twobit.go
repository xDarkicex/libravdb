package hnsw

import (
	"context"
	"github.com/xDarkicex/libravdb/internal/util"
	"math"
	"math/bits"
)

type twoBitKey struct{}

func WithTwoBitNavigation(ctx context.Context) context.Context {
	return context.WithValue(ctx, twoBitKey{}, true)
}

// Sign and magnitude planes. Magnitudes use the centroids on either
// side of the mean absolute coordinate. Tail bits are masked in dot.
type twoBit struct {
	planes [][2]uint64
	level  [2]float64
	norm2  float64
	n      int
}

func encodeTwoBit(v []float32) *twoBit {
	c := &twoBit{planes: make([][2]uint64, (len(v)+63)/64), n: len(v)}
	var mean float64
	for _, x := range v {
		mean += math.Abs(float64(x))
	}
	mean /= float64(len(v))
	var counts [2]int
	for i, x := range v {
		p := &c.planes[i/64]
		mask := uint64(1) << uint(i%64)
		if x < 0 {
			p[0] |= mask
		}
		a := math.Abs(float64(x))
		k := 0
		if a > mean {
			k = 1
			p[1] |= mask
		}
		counts[k]++
		c.level[k] += a
	}
	for k, n := range counts {
		if n != 0 {
			c.level[k] /= float64(n)
			c.norm2 += float64(n) * c.level[k] * c.level[k]
		}
	}
	return c
}
func (c *twoBit) distance(x *twoBit, metric util.DistanceMetric) float32 {
	var sums [4]int
	for i, a := range c.planes {
		b := x.planes[i]
		diff := a[0] ^ b[0]
		valid := ^uint64(0) >> uint(max(0, 64*(i+1)-c.n))
		for k, m := range [4]uint64{valid &^ (a[1] | b[1]), b[1] &^ a[1], a[1] &^ b[1], a[1] & b[1]} {
			sums[k] += bits.OnesCount64(m) - 2*bits.OnesCount64(m&diff)
		}
	}
	var dot float64
	for k, s := range sums {
		dot += float64(s) * c.level[k/2] * x.level[k%2]
	}
	switch metric {
	case util.InnerProduct:
		return float32(-dot)
	case util.CosineDistance:
		if c.norm2*x.norm2 == 0 {
			return 1
		}
		return float32(max(0, 1-dot/math.Sqrt(c.norm2*x.norm2)))
	default:
		return float32(max(0, c.norm2+x.norm2-2*dot))
	}
}
