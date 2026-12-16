package graph

import (
	"errors"
	"math/rand"
	"testing"

	"github.com/xDarkicex/memory"
)

func TestVisitedStateSparseReuse(t *testing.T) {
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
	r := rand.New(rand.NewSource(48))
	ids := make([]uint64, 20000)
	for i := range ids {
		ids[i] = r.Uint64()
	}
	boundary := uint64(len(b.data)) * 64
	copy(ids, []uint64{0, 1, 63, 64, boundary - 1, boundary, boundary + 1, 1 << 63, ^uint64(0), ^uint64(1)})
	for _, id := range ids {
		b.Set(id)
	}
	if e = b.Err(); e != nil {
		t.Fatal(e)
	}
	segments := g.Stats().BitsetPoolSegments
	if segments < 3 {
		t.Fatal("expected multi-segment growth", segments)
	}
	for i, id := range ids {
		if !b.Test(id) {
			t.Fatal("lost", i, id)
		}
		if i%3 == 0 {
			b.ClearBit(id)
		}
	}
	for i, id := range ids {
		if b.Test(id) != (i%3 != 0) {
			t.Fatal("clear affected a different bit", id)
		}
	}
	// Simulate a full generation cycle. Stale generation-one entries must
	// be invalidated even in the oldest overflow block.
	b.states.generation = ^uint32(0)
	b.Clear()
	for _, id := range ids {
		if b.Test(id) {
			t.Fatal("generation wrap", id)
		}
	}
	allocs := testing.AllocsPerRun(5, func() {
		b.Clear()
		for _, id := range ids {
			b.Set(id)
		}
		for _, id := range ids {
			if !b.Test(id) {
				t.Fatal("lost mark", id)
			}
		}
	})
	if allocs != 0 || g.Stats().BitsetPoolSegments != segments {
		t.Fatal("growth after warmup", allocs, segments, g.Stats().BitsetPoolSegments)
	}
}

func TestVisitedStateTupleIdentity(t *testing.T) {
	g, e := NewGraph(testConfig())
	if e != nil {
		t.Fatal(e)
	}
	defer g.Close()
	b, e := g.GetBitset()
	if e != nil {
		t.Fatal(e)
	}
	defer g.PutBitset(b)
	b.BeginPattern([]EdgePlan{{Min: 3, Max: 8}, {Min: 0, Max: 5000}})
	top := ^uint64(0)
	for step := 0; step < 5000; step++ {
		k := b.PatternKey(top, 1, step)
		if b.Test(k) {
			t.Fatalf("aliased step %d", step)
		}
		b.Set(k)
	}
	for step := 4999; step >= 0; step-- {
		k := b.PatternKey(top, 1, step)
		if !b.Test(k) {
			t.Fatal("unstable key", step)
		}
		b.ClearBit(k)
	}
	if b.PatternKey(top, 0, 3) != b.PatternKey(top, 0, 7) {
		t.Fatal("first-band FIFO dominance")
	}
	if b.Err() != nil {
		t.Fatal(b.Err())
	}
}

func TestVisitedStateFailure(t *testing.T) {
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
	f, e := g.GetFrontierBuf()
	if e != nil {
		t.Fatal(e)
	}
	defer g.PutFrontierBuf(f)
	pool := g.(*graphStore).bitsetPool
	original := pool.newSegment
	sentinel := errors.New("no state slot")
	pool.newSegment = func() (*memory.ShardedFreeList, error) { return nil, sentinel }
	visit := func(uint64, int, int) bool { t.Fatal("visited after failure"); return true }
	if err := g.BFS(1<<23, 2, visit, b, f); !errors.Is(err, sentinel) {
		t.Fatal(err)
	}
	if err := g.BFSPattern(1<<23, []EdgePlan{{Dir: 1, Min: 1, Max: 2}}, 2, visit, b, f); !errors.Is(err, sentinel) {
		t.Fatal(err)
	}
	pool.newSegment = original
	b.Clear()
	b.Set(^uint64(0))
	if b.Err() != nil || !b.Test(^uint64(0)) {
		t.Fatal("reuse after failed allocation", b.Err())
	}
}
