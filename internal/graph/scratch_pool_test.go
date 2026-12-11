package graph

import (
	"errors"
	"sync"
	"testing"

	"github.com/xDarkicex/memory"
)

func TestScratchSlabSlots_ExactDivisor(t *testing.T) {
	cases := []struct {
		segmentSlots int
		wantSlab     int
	}{
		{1, 1},
		{2, 2},
		{4, 4},
		{7, 7},
		{8, 8},
		{10, 2},
		{12, 4},
		{13, 13},
		{16, 8},
		{32, 8},
		{64, 8},
		{128, 8},
		{1009, 1009},
	}
	for _, tc := range cases {
		got := scratchSlabSlots(tc.segmentSlots)
		if got != tc.wantSlab {
			t.Errorf("scratchSlabSlots(%d) = %d, want %d", tc.segmentSlots, got, tc.wantSlab)
		}
		if got <= 0 || tc.segmentSlots%got != 0 {
			t.Errorf("scratchSlabSlots(%d) = %d does not evenly divide segmentSlots", tc.segmentSlots, got)
		}
	}
}

func TestScratchPool_SegmentedGrowthAndReuse(t *testing.T) {
	cfg := testConfig()
	cfg.BitsetPoolSize = 2
	cfg.FrontierPoolSize = 2

	store, err := NewGraph(cfg)
	if err != nil {
		t.Fatalf("NewGraph: %v", err)
	}
	defer store.Close()

	txn := &Txn{ID: 1}
	for i := uint64(1); i <= 10; i++ {
		if err := store.AddEdge(txn, i, i+1, 1.0, 1); err != nil {
			t.Fatalf("AddEdge(%d->%d): %v", i, i+1, err)
		}
	}

	const concurrent = 24
	bitsets := make([]*Bitset, concurrent)
	frontiers := make([]*FrontierBuf, concurrent)
	errs := make([]error, concurrent)

	var wg sync.WaitGroup
	start := make(chan struct{})
	for i := 0; i < concurrent; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			<-start
			bs, err := store.GetBitset()
			if err != nil {
				errs[idx] = err
				return
			}
			fb, err := store.GetFrontierBuf()
			if err != nil {
				store.PutBitset(bs)
				errs[idx] = err
				return
			}
			bitsets[idx] = bs
			frontiers[idx] = fb
		}(i)
	}
	close(start)
	wg.Wait()

	for i := 0; i < concurrent; i++ {
		if errs[i] != nil {
			t.Fatalf("goroutine %d failed: %v", i, errs[i])
		}
		if bitsets[i] == nil || bitsets[i].slot == nil || bitsets[i].pool == nil {
			t.Fatalf("goroutine %d got non-pooled bitset: %+v", i, bitsets[i])
		}
		if frontiers[i] == nil || frontiers[i].slot == nil || frontiers[i].pool == nil {
			t.Fatalf("goroutine %d got non-pooled frontier: %+v", i, frontiers[i])
		}
	}

	stats := store.Stats()
	if stats.BitsetPoolSegments < 2 {
		t.Fatalf("BitsetPoolSegments = %d, want >= 2 after %d concurrent leases with segment size 2", stats.BitsetPoolSegments, concurrent)
	}
	if stats.FrontierPoolSegments < 2 {
		t.Fatalf("FrontierPoolSegments = %d, want >= 2 after %d concurrent leases with segment size 2", stats.FrontierPoolSegments, concurrent)
	}
	if stats.BitsetPoolGrows == 0 || stats.FrontierPoolGrows == 0 {
		t.Fatalf("expected pool growth counters > 0, got bitset=%d frontier=%d", stats.BitsetPoolGrows, stats.FrontierPoolGrows)
	}
	if stats.BitsetFallbacks != 0 || stats.FrontierFallbacks != 0 {
		t.Fatalf("expected 0 heap fallbacks during off-heap growth, got bitset=%d frontier=%d", stats.BitsetFallbacks, stats.FrontierFallbacks)
	}
	if stats.OffHeapMemory == 0 {
		t.Fatal("expected non-zero OffHeapMemory with active scratch leases")
	}

	// Verify BFS works across all concurrently leased buffers.
	for i := 0; i < concurrent; i++ {
		visited := 0
		if err := store.BFS(1, 20, func(uint64, int, int) bool {
			visited++
			return true
		}, bitsets[i], frontiers[i]); err != nil {
			t.Fatalf("BFS[%d]: %v", i, err)
		}
		if visited != 11 {
			t.Fatalf("BFS[%d] visited = %d, want 11", i, visited)
		}
	}

	// Return every buffer (including an idempotent duplicate return).
	for i := 0; i < concurrent; i++ {
		store.PutBitset(bitsets[i])
		store.PutBitset(bitsets[i])
		store.PutFrontierBuf(frontiers[i])
		store.PutFrontierBuf(frontiers[i])
	}

	// Subsequent single-lease reuse must not grow further.
	growsBefore := store.Stats()
	for i := 0; i < 64; i++ {
		bs, err := store.GetBitset()
		if err != nil {
			t.Fatalf("reuse GetBitset[%d]: %v", i, err)
		}
		fb, err := store.GetFrontierBuf()
		if err != nil {
			store.PutBitset(bs)
			t.Fatalf("reuse GetFrontierBuf[%d]: %v", i, err)
		}
		store.PutBitset(bs)
		store.PutFrontierBuf(fb)
	}
	growsAfter := store.Stats()
	if growsAfter.BitsetPoolGrows != growsBefore.BitsetPoolGrows || growsAfter.FrontierPoolGrows != growsBefore.FrontierPoolGrows {
		t.Fatalf("steady-state reuse unexpectedly grew pools: before=%+v after=%+v", growsBefore, growsAfter)
	}
}

func TestScratchPool_HeapFallbackOnSegmentCreateFailure(t *testing.T) {
	cfg := testConfig()
	cfg.BitsetPoolSize = 1
	cfg.FrontierPoolSize = 1

	store, err := NewGraph(cfg)
	if err != nil {
		t.Fatalf("NewGraph: %v", err)
	}
	defer store.Close()

	txn := &Txn{ID: 1}
	if err := store.AddEdge(txn, 1, 2, 1.0, 1); err != nil {
		t.Fatal(err)
	}
	if err := store.AddEdge(txn, 2, 3, 1.0, 1); err != nil {
		t.Fatal(err)
	}

	// Exhaust segment 0 (capacity 1) while segment creation is injected to fail.
	gs := store.(*graphStore)
	bsHeld, err := store.GetBitset()
	if err != nil {
		t.Fatalf("first GetBitset: %v", err)
	}
	defer store.PutBitset(bsHeld)

	fbHeld, err := store.GetFrontierBuf()
	if err != nil {
		t.Fatalf("first GetFrontierBuf: %v", err)
	}
	defer store.PutFrontierBuf(fbHeld)

	simErr := errors.New("simulated mmap limit")
	gs.bitsetPool.newSegment = func() (*memory.ShardedFreeList, error) { return nil, simErr }
	gs.frontierPool.newSegment = func() (*memory.ShardedFreeList, error) { return nil, simErr }

	bsFallback, err := store.GetBitset()
	if err != nil {
		t.Fatalf("fallback GetBitset returned error: %v", err)
	}
	if bsFallback == nil || bsFallback.slot != nil || bsFallback.pool != nil {
		t.Fatalf("expected heap fallback bitset (slot=nil, pool=nil), got %+v", bsFallback)
	}

	fbFallback, err := store.GetFrontierBuf()
	if err != nil {
		t.Fatalf("fallback GetFrontierBuf returned error: %v", err)
	}
	if fbFallback == nil || fbFallback.slot != nil || fbFallback.pool != nil {
		t.Fatalf("expected heap fallback frontier (slot=nil, pool=nil), got %+v", fbFallback)
	}

	visited := 0
	if err := store.BFS(1, 10, func(uint64, int, int) bool {
		visited++
		return true
	}, bsFallback, fbFallback); err != nil {
		t.Fatalf("BFS with fallback buffers: %v", err)
	}
	if visited != 3 {
		t.Fatalf("BFS visited = %d, want 3", visited)
	}

	// Put on heap fallback buffers must cleanly no-op.
	store.PutBitset(bsFallback)
	store.PutFrontierBuf(fbFallback)

	stats := store.Stats()
	if stats.BitsetFallbacks != 1 || stats.FrontierFallbacks != 1 {
		t.Fatalf("fallback counters = (bitset:%d, frontier:%d), want (1, 1)", stats.BitsetFallbacks, stats.FrontierFallbacks)
	}
}

func TestScratchPool_ClosedGraphNeverFallsBack(t *testing.T) {
	cfg := testConfig()
	cfg.BitsetPoolSize = 2
	cfg.FrontierPoolSize = 2

	store, err := NewGraph(cfg)
	if err != nil {
		t.Fatalf("NewGraph: %v", err)
	}

	// Lease buffers before Close to verify post-Close Put does not touch freed pools.
	bs, err := store.GetBitset()
	if err != nil {
		t.Fatalf("GetBitset: %v", err)
	}
	fb, err := store.GetFrontierBuf()
	if err != nil {
		t.Fatalf("GetFrontierBuf: %v", err)
	}

	if err := store.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}

	// Returning buffers after Close must safely no-op.
	store.PutBitset(bs)
	store.PutFrontierBuf(fb)
	store.PutBitset(nil)
	store.PutFrontierBuf(nil)

	// Acquiring after Close must return ErrGraphClosed, never a heap fallback.
	if got, err := store.GetBitset(); !errors.Is(err, ErrGraphClosed) || got != nil {
		t.Fatalf("GetBitset after Close = (%v, %v), want (nil, ErrGraphClosed)", got, err)
	}
	if got, err := store.GetFrontierBuf(); !errors.Is(err, ErrGraphClosed) || got != nil {
		t.Fatalf("GetFrontierBuf after Close = (%v, %v), want (nil, ErrGraphClosed)", got, err)
	}
	stats := store.Stats()
	if stats.BitsetFallbacks != 0 || stats.FrontierFallbacks != 0 {
		t.Fatalf("closed graph recorded fallbacks: bitset=%d frontier=%d", stats.BitsetFallbacks, stats.FrontierFallbacks)
	}
}
