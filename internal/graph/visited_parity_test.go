package graph

import (
	"errors"
	"maps"
	"math/rand"
	"sync"
	"testing"

	"github.com/xDarkicex/memory"
)

// Compare all accepting endpoints per band against unpruned walk layers.
// A vertex may be reached via several paths and at different local depths.
func TestVisitedStateWalkParity(t *testing.T) {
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
	f, e := g.GetFrontierBuf()
	if e != nil {
		t.Fatal(e)
	}
	defer g.PutFrontierBuf(f)
	const n = 15
	var ids [n]uint64
	for i := range ids {
		ids[i] = uint64(i + 1)
		if i%2 != 0 {
			ids[i] += 1 << 22
		}
	}
	type edge struct {
		from, to uint64
		kind     uint8
	}
	var links []edge
	for i, id := range ids {
		for j, offset := range []int{1, 3, 7} {
			to := ids[(i+offset)%n]
			kind := uint8(1 + (i+j)%2)
			if e = g.AddEdge(&Txn{ID: 1}, id, to, 1, kind); e != nil {
				t.Fatal(e)
			}
			links = append(links, edge{id, to, kind})
		}
	}
	r := rand.New(rand.NewSource(341))
	type endpoint struct {
		id   uint64
		band int
	}
	for trial := range 300 {
		start := ids[r.Intn(n)]
		plan := make([]EdgePlan, 2+r.Intn(3))
		sources := map[uint64]bool{start: true}
		want := map[endpoint]bool{}
		for band := range plan {
			lo := r.Intn(4)
			hi := lo + r.Intn(4)
			dir := int8(r.Intn(3) - 1)
			kind := uint8(1 + r.Intn(2))
			plan[band] = EdgePlan{Dir: dir, Min: lo, Max: hi, KindSet: NewKindSet(kind)}
			layer := sources
			sources = map[uint64]bool{}
			for d := 0; d <= hi; d++ {
				if d >= lo {
					for id := range layer {
						want[endpoint{id, band}] = true
						sources[id] = true
					}
				}
				next := map[uint64]bool{}
				for _, l := range links {
					if l.kind != kind {
						continue
					}
					if dir >= 0 && layer[l.from] {
						next[l.to] = true
					}
					if dir <= 0 && layer[l.to] {
						next[l.from] = true
					}
				}
				layer = next
			}
		}
		got := map[endpoint]bool{}
		e = g.BFSPattern(start, plan, 24, func(id uint64, band, step int) bool {
			if step >= plan[band].Min {
				got[endpoint{id, band}] = true
			}
			return true
		}, b, f)
		if e != nil || !maps.Equal(want, got) {
			t.Fatalf("trial %d start %d plan %+v: want %v got %v err %v", trial, start, plan, want, got, e)
		}
	}
}

func TestVisitedStateDominance(t *testing.T) {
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
	plan := []EdgePlan{{Min: 1, Max: 1}, {Min: 0, Max: 8}, {Min: 2, Max: 9}}
	b.BeginPattern(plan)
	for i := uint64(0); i < 10000; i++ {
		id := ^i
		if b.Dominated(id, 1, 7) || !b.Dominated(id, 1, 7) || b.Dominated(id, 1, 0) || !b.Dominated(id, 1, 1) {
			t.Fatal("zero or shorter arrival", id)
		}
		if b.Dominated(id, 2, 1) || b.Dominated(id, 2, 3) || !b.Dominated(id, 2, 4) {
			t.Fatal("wrong minimum or band", id)
		}
		k := b.PatternKey(id, 1, 0)
		if b.Test(k) {
			t.Fatal("tuple alias")
		}
		b.Set(k)
	}
	for i := uint64(0); i < 10000; i++ {
		if !b.Dominated(^i, 1, 0) || !b.Test(b.PatternKey(^i, 1, 0)) {
			t.Fatal("lost state", i)
		}
	}
	b.BeginPattern(plan)
	if b.Dominated(^uint64(0), 1, 0) || b.Err() != nil {
		t.Fatal("stale state", b.Err())
	}
}

func TestVisitedStateDominanceFailure(t *testing.T) {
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
	sentinel := errors.New("dominance unavailable")
	g.(*graphStore).bitsetPool.newSegment = func() (*memory.ShardedFreeList, error) { return nil, sentinel }
	// A fixed prefix needs no dominance allocation, even for a variable
	// second band. Allowing one extra hop in the prefix requires tracking.
	if err := g.BFSPattern(1, []EdgePlan{{Min: 0, Max: 0}, {Min: 0, Max: 2}}, 2, func(uint64, int, int) bool { return true }, b, f); err != nil {
		t.Fatal(err)
	}
	e = g.BFSPattern(1, []EdgePlan{{Min: 0, Max: 1}, {Min: 0, Max: 2}}, 2, func(_ uint64, band, _ int) bool {
		if band != 0 {
			t.Fatal("visited failed dominance state")
		}
		return true
	}, b, f)
	if !errors.Is(e, sentinel) {
		t.Fatal(e)
	}
}

func TestVisitedStateLeaseIsolation(t *testing.T) {
	cfg := testConfig()
	cfg.BitsetPoolSize = 2
	g, e := NewGraph(cfg)
	if e != nil {
		t.Fatal(e)
	}
	var ready, done sync.WaitGroup
	release := make(chan struct{})
	for worker := range 8 {
		ready.Add(1)
		done.Add(1)
		go func() {
			defer done.Done()
			b, err := g.GetBitset()
			if err != nil {
				ready.Done()
				t.Error(err)
				return
			}
			defer g.PutBitset(b)
			b.BeginPattern([]EdgePlan{{}, {Min: 0, Max: 12}})
			for i := uint64(0); i < 4096; i++ {
				b.Set(b.PatternKey(^i, 1, worker))
				b.Dominated(^i, 1, worker)
			}
			ready.Done()
			<-release
			for i := uint64(0); i < 4096; i++ {
				if !b.Test(b.PatternKey(^i, 1, worker)) || !b.Dominated(^i, 1, worker) || worker > 0 && b.Dominated(^i, 1, worker-1) {
					t.Error("state leaked", worker, i)
					return
				}
			}
			if b.Err() != nil {
				t.Error(b.Err())
			}
		}()
	}
	ready.Wait()
	e = g.Close()
	close(release)
	done.Wait()
	if e != nil || g.(*graphStore).bitsetPool.segmentCount() != 0 {
		t.Fatal("pool close", e)
	}
}
