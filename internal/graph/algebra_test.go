package graph

import "testing"

func TestAlgebraMin(t *testing.T) {
	g, e := NewGraph(testConfig())
	if e != nil {
		t.Fatal(e)
	}
	defer g.Close()
	for _, p := range [][2]uint64{{1, 4}, {1, 2}, {2, 3}, {3, 4}} {
		if e = g.AddEdge(&Txn{ID: 1}, p[0], p[1], 1, 1); e != nil {
			t.Fatal(e)
		}
	}
	found := false
	e = g.BFSPattern(1, []EdgePlan{{Dir: 1, Min: 3, Max: 3}}, 3, func(id uint64, b, s int) bool {
		if id == 4 && s == 3 {
			found = true
		}
		return true
	}, newHeapBitset(), newHeapFrontierBuf())
	if e != nil || !found {
		t.Fatal("lost three-hop witness", e)
	}
}
func BenchmarkAlgebra(b *testing.B) {
	g, e := NewGraph(testConfig())
	if e != nil {
		b.Fatal(e)
	}
	defer g.Close()
	for i := uint64(1); i <= 128; i++ {
		if e = g.AddEdge(&Txn{ID: 1}, i, i+1, 1, 1); e != nil {
			b.Fatal(e)
		}
	}
	bits, q := newHeapBitset(), newHeapFrontierBuf()
	for b.Loop() {
		if e := g.BFSPattern(1, []EdgePlan{{Dir: 1, Min: 3, Max: 128}}, 128, func(uint64, int, int) bool { return true }, bits, q); e != nil {
			b.Fatal(e)
		}
	}
}

func TestAlgebraOverflow(t *testing.T) {
	b := newHeapBitset()
	b.BeginPattern([]EdgePlan{{Min: 3}, {Min: 2}})
	for _, id := range []uint64{0, 1, 1 << 63, ^uint64(0)} {
		for band := 0; band < 2; band++ {
			for step := 0; step < 3; step++ {
				k := b.PatternKey(id, band, step)
				if b.Test(k) {
					t.Fatal("collision")
				}
				b.Set(k)
				if !b.Test(k) {
					t.Fatal("lost mark")
				}
			}
		}
	}
	b.Clear()
	if b.Test(^uint64(0)) {
		t.Fatal("uncleared")
	}
	q := newHeapFrontierBuf()
	for i := 0; i < 12000; i++ {
		q.Push(uint64(i), 0, 0)
	}
	for i := 0; i < 12000; i++ {
		n, _, _ := q.Pop()
		if n != uint64(i) {
			t.Fatal(i, n)
		}
	}
}
