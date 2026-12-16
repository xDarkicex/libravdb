package graph

import (
	"errors"
	"github.com/xDarkicex/memory"
	"sync"
	"testing"
)

func TestSegmentedRollbackAndReuse(t *testing.T) {
	cfg := testConfig()
	cfg.FrontierPoolSize = 1
	g, err := NewGraph(cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	f, err := g.GetFrontierBuf()
	if err != nil {
		t.Fatal(err)
	}
	b, err := g.GetBitset()
	if err != nil {
		t.Fatal(err)
	}
	push := func(i int) {
		if !f.Push(uint64(i), 2, i) {
			t.Fatal(f.Err())
		}
		b.Set(uint64(i))
	}
	pop := func(i int) {
		id, band, step := f.Pop()
		if id != uint64(i) || band != 2 || step != i {
			t.Fatal(i, id, band, step)
		}
	}
	for i := 0; i < 3900; i++ {
		push(i)
	}
	for i := 0; i < 3100; i++ {
		pop(i)
	}
	for i := 3900; i < 10500; i++ {
		push(i)
	}
	for i := 3100; i < 4000; i++ {
		pop(i)
	}
	saved := f.tail
	for i := 10500; i < 24000; i++ {
		push(i)
	}
	if f.first == nil || f.first == f.last {
		t.Fatal("missing overflow pages")
	}
	f.rollback(saved, b)
	for i := 4000; i < 24000; i++ {
		if b.Test(uint64(i)) != (i < 10500) {
			t.Fatal("rollback", i)
		}
	}
	for i := 10500; i < 24000; i++ {
		push(i)
	}
	for i := 4000; i < 24000; i++ {
		pop(i)
	}
	if !f.Empty() {
		t.Fatal("not drained")
	}
	b.Set(^uint64(0))
	b.BeginPattern([]EdgePlan{{Min: 2}})
	b.Set(1)
	g.PutFrontierBuf(f)
	g.PutBitset(b)
	before := g.Stats().FrontierPoolSegments
	for range 3 {
		f, err = g.GetFrontierBuf()
		if err != nil {
			t.Fatal(err)
		}
		b, err = g.GetBitset()
		if err != nil {
			t.Fatal(err)
		}
		if b.Test(1) || b.Test(^uint64(0)) || b.pattern != nil || !f.Empty() || f.Err() != nil {
			t.Fatal("dirty lease")
		}
		for i := 0; i < 20000; i++ {
			push(i)
		}
		g.PutFrontierBuf(f)
		g.PutBitset(b)
	}
	if g.Stats().FrontierPoolSegments != before {
		t.Fatal("spill slots were not recycled")
	}
}

func TestSegmentedBFS(t *testing.T) {
	cfg := testConfig()
	cfg.FrontierPoolSize = 1
	g, e := NewGraph(cfg)
	if e != nil {
		t.Fatal(e)
	}
	defer g.Close()
	const width = 4500
	for i := 1; i <= width; i++ {
		if err := g.AddEdge(&Txn{ID: 1}, 0, uint64(i), 1, 1); err != nil {
			t.Fatal(err)
		}
	}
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
	pool := g.(*graphStore).frontierPool
	original := pool.newSegment
	sentinel := errors.New("out of pages")
	pool.newSegment = func() (*memory.ShardedFreeList, error) { return nil, sentinel }
	if e = g.BFS(0, 1, func(uint64, int, int) bool { return true }, b, f); !errors.Is(e, sentinel) {
		t.Fatal("missing allocation failure", e)
	}
	pool.newSegment = original
	for _, direction := range []int8{1, 0} {
		seen := make([]bool, width+1)
		e = g.BFSPattern(0, []EdgePlan{{Dir: direction, Min: 1, Max: 1}}, 1, func(id uint64, band, d int) bool {
			if id > width || seen[id] || d != min(1, int(id)) {
				t.Fatal(id, d)
			}
			seen[id] = true
			return true
		}, b, f)
		if e != nil {
			t.Fatal(e)
		}
		for i, v := range seen {
			if !v {
				t.Fatal("lost vertex", i)
			}
		}
	}
}

func TestSegmentedCloseWithLeases(t *testing.T) {
	g, e := NewGraph(testConfig())
	if e != nil {
		t.Fatal(e)
	}
	var wg, ready sync.WaitGroup
	done := make(chan struct{})
	for k := range 8 {
		ready.Add(1)
		wg.Add(1)
		go func() {
			defer wg.Done()
			f, err := g.GetFrontierBuf()
			if err != nil {
				ready.Done()
				t.Error(err)
				return
			}
			defer g.PutFrontierBuf(f)
			for i := 0; i < 12000; i++ {
				if !f.Push(uint64(i), k, i) {
					ready.Done()
					t.Error(f.Err())
					return
				}
			}
			ready.Done()
			<-done
			for i := 0; i < 12000; i++ {
				id, band, step := f.Pop()
				if id != uint64(i) || band != k || step != i {
					t.Error("cross-lease data")
					return
				}
			}
		}()
	}
	ready.Wait()
	e = g.Close()
	close(done)
	wg.Wait()
	if e != nil {
		t.Fatal(e)
	}
	if g.(*graphStore).frontierPool.segmentCount() != 0 {
		t.Fatal("deferred close leaked segments")
	}
}
