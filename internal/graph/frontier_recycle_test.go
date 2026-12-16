package graph

import "testing"

// Exercise both a drained prefix followed by more spill writes and a fully
// drained spill chain followed by another overflow without clearing the queue.
func TestSegmentedDeferredRecycle(t *testing.T) {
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
	defer g.PutFrontierBuf(f)
	b, err := g.GetBitset()
	if err != nil {
		t.Fatal(err)
	}
	defer g.PutBitset(b)
	page := len(frontierPage{}.entries)
	capacity := len(f.data)
	head, tail := 0, 0
	push := func(n int) {
		for range n {
			if !f.PushEntry(NodeDepth{uint64(tail), int32(tail % 3), int32(tail)}) {
				t.Fatal(f.Err())
			}
			b.Set(uint64(tail))
			tail++
		}
	}
	pop := func(n int) {
		for range n {
			id, band, step := f.Pop()
			if int(id) != head || band != head%3 || step != head {
				t.Fatal(head, id, band, step)
			}
			head++
		}
	}
	push(capacity + 3*page)
	segments := g.Stats().FrontierPoolSegments
	for range 8 {
		pop(2 * page)
		mark := f.tail
		push(2 * page)
		f.rollback(mark, b)
		tail -= 2 * page
		if b.Test(uint64(tail)) || !b.Test(uint64(tail-1)) {
			t.Fatal("wrong rollback boundary")
		}
		push(2 * page)
		pop(3 * page)
		push(3 * page)
	}
	pop(tail - head)
	if !f.Empty() || g.Stats().FrontierPoolSegments != segments {
		t.Fatal("spill slots not reused")
	}
	f.Clear()
	push(capacity + page)
	if g.Stats().FrontierPoolSegments != segments {
		t.Fatal("clear lost drained pages")
	}
	pop(tail - head)
}
