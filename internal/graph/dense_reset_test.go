package graph

import (
	"math/rand"
	"testing"
)

func TestDenseResetLeaseBoundaries(t *testing.T) {
	g, err := NewGraph(testConfig())
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	b, err := g.GetBitset()
	if err != nil {
		t.Fatal(err)
	}
	limit := uint64(len(b.data)) * 64
	sets := [][]uint64{
		{limit - 1, limit - 64, limit - 65},
		{63, 0, 64, 127, 128},
		{limit/2 + 1, limit / 2, limit/2 + 1},
		{limit / 2, limit - 1, 0, limit, ^uint64(0)},
		{limit, limit + 1, ^uint64(0)}, nil,
	}
	for _, ids := range sets {
		for _, id := range ids {
			b.Set(id)
		}
		for _, id := range ids {
			if !b.Test(id) {
				t.Fatalf("missing mark %d", id)
			}
		}
		if len(ids) > 0 {
			b.ClearBit(ids[0])
			if b.Test(ids[0]) {
				t.Fatal("rollback failed")
			}
		}
		if b.Err() != nil {
			t.Fatal(b.Err())
		}
		g.PutBitset(b)
		b, err = g.GetBitset()
		if err != nil {
			t.Fatal(err)
		}
		for _, id := range ids {
			if b.Test(id) {
				t.Fatalf("stale mark %d", id)
			}
		}
	}
	g.PutBitset(b)
}

// Compare reset against an independent bitmap, including out-of-order
// writes and rollback of either endpoint of the touched range.
func TestDenseResetModel(t *testing.T) {
	b := newHeapBitset()
	r := rand.New(rand.NewSource(4092))
	for trial := range 128 {
		base := r.Intn(len(b.data)-64) * 64
		want := make([]bool, 4096)
		for range 512 {
			i := r.Intn(len(want))
			id := uint64(base + i)
			if r.Intn(3) == 0 {
				b.ClearBit(id)
				want[i] = false
			} else {
				b.Set(id)
				want[i] = true
			}
		}
		for i, v := range want {
			if b.Test(uint64(base+i)) != v {
				t.Fatal(trial, i)
			}
		}
		b.Clear()
		b.Clear()
		for i, w := range b.data {
			if w != 0 {
				t.Fatal("uncleared word", trial, i)
			}
		}
	}
}
