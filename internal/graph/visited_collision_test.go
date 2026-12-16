package graph

import (
	"errors"
	"testing"

	"github.com/xDarkicex/memory"
)

// Manufacture identical hash inputs to force repeated child probes.
// The full tuple must remain the equality predicate even across slabs.
func TestVisitedStateCollisionAndRollback(t *testing.T) {
	cfg := testConfig()
	cfg.BitsetPoolSize = 1
	g, err := NewGraph(cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	b, err := g.GetBitset()
	if err != nil {
		t.Fatal(err)
	}
	defer g.PutBitset(b)
	f, err := g.GetFrontierBuf()
	if err != nil {
		t.Fatal(err)
	}
	defer g.PutFrontierBuf(f)
	b.BeginPattern([]EdgePlan{{}, {Min: 1, Max: 150}})
	id := func(step int) uint64 { return uint64(step) * 0xd6e8feb86659fd93 }
	saved := 0
	for i := 1; i <= 144; i++ {
		if i == 61 {
			saved = f.tail
		}
		key := b.PatternKey(id(i), 1, i)
		if b.Test(key) || !f.PushEntry(NodeDepth{id(i), 1, int32(i)}) {
			t.Fatal(i, f.Err())
		}
		b.Set(key)
	}
	if b.Err() != nil || g.Stats().BitsetPoolSegments < 3 {
		t.Fatal("missing collision chain", b.Err())
	}
	f.rollback(saved, b)
	for i := 144; i > 0; i-- {
		if b.Test(b.PatternKey(id(i), 1, i)) != (i <= 60) {
			t.Fatal("rollback mismatch", i)
		}
	}
}

func TestVisitedStateGrowthFailure(t *testing.T) {
	cfg := testConfig()
	cfg.BitsetPoolSize = 1
	g, e := NewGraph(cfg)
	if e != nil {
		t.Fatal(e)
	}
	defer g.Close()
	b, e := g.GetBitset()
	if e != nil {
		t.Fatal(e)
	}
	defer g.PutBitset(b)
	const first = uint64(1) << 40
	b.Set(first)
	if b.Err() != nil {
		t.Fatal(b.Err())
	}
	pool := g.(*graphStore).bitsetPool
	original := pool.newSegment
	sentinel := errors.New("state pool exhausted")
	pool.newSegment = func() (*memory.ShardedFreeList, error) { return nil, sentinel }
	i := uint64(1)
	for ; i <= 4096; i++ {
		b.Set(first + 64*i)
		if b.Err() != nil {
			break
		}
	}
	if !errors.Is(b.Err(), sentinel) {
		t.Fatal("failure not propagated", b.Err())
	}
	for j := uint64(0); j < i; j++ {
		if !b.Test(first + j*64) {
			t.Fatal("lost prior mark", j)
		}
	}
	pool.newSegment = original
	b.Clear()
	for j := uint64(0); j <= 4096; j++ {
		b.Set(first + 64*j)
	}
	if b.Err() != nil || !b.Test(first+4096*64) {
		t.Fatal("failed retry", b.Err())
	}
}
