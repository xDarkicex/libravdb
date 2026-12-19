package util

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
)

func TestL2DistancePreservesSumOrder(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	a, b := make([]float32, 1025), make([]float32, 1025)
	for i := range a {
		a[i], b[i] = rng.Float32(), rng.Float32()
	}
	for n := 0; n <= len(a); n++ {
		var want float32
		for i := 0; i < n; i++ {
			d := a[i] - b[i]
			want += d * d
		}
		got := L2Distance_func(a[:n:n], b[:n:n])
		if math.Float32bits(got) != math.Float32bits(want) {
			t.Fatalf("dimension %d: got %v, want %v", n, got, want)
		}
	}
}

func TestCosineDistance_Identical(t *testing.T) {
	v := []float32{1, 2, 3}
	d := CosineDistance_func(v, v)
	if math.Abs(float64(d)) > 1e-6 {
		t.Errorf("identical vectors: want distance ~0, got %v", d)
	}
}

func TestCosineDistance_Opposite(t *testing.T) {
	a := []float32{1, 0, 0}
	b := []float32{-1, 0, 0}
	d := CosineDistance_func(a, b)
	if math.Abs(float64(d-2.0)) > 1e-6 {
		t.Errorf("opposite vectors: want distance 2.0, got %v", d)
	}
}

func TestCosineDistance_Orthogonal(t *testing.T) {
	a := []float32{1, 0, 0}
	b := []float32{0, 1, 0}
	d := CosineDistance_func(a, b)
	if math.Abs(float64(d-1.0)) > 1e-6 {
		t.Errorf("orthogonal vectors: want distance 1.0, got %v", d)
	}
}

func TestCosineDistance_ZeroVectorUsesNormalizedDotContract(t *testing.T) {
	a := []float32{1, 2, 3}
	zero := []float32{0, 0, 0}
	for _, pair := range [][2][]float32{{a, zero}, {zero, a}, {zero, zero}} {
		d := CosineDistance_func(pair[0], pair[1])
		if d != 1 {
			t.Errorf("zero vector pair %v: want normalized-dot distance 1, got %v", pair, d)
		}
	}
}

func TestDistanceFunctionsRejectMismatchedDimensions(t *testing.T) {
	metrics := []DistanceMetric{L2Distance, InnerProduct, CosineDistance}
	for _, metric := range metrics {
		metric := metric
		t.Run(fmt.Sprint(metric), func(t *testing.T) {
			distance, err := GetDistanceFunc(metric)
			if err != nil {
				t.Fatalf("GetDistanceFunc: %v", err)
			}
			defer func() {
				if recover() == nil {
					t.Fatal("mismatched dimensions did not panic")
				}
			}()
			distance([]float32{1, 2, 3, 4}, []float32{1})
		})
	}
}
