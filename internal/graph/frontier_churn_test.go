package graph

import "testing"

func BenchmarkFrontierChurn(b *testing.B) {
	f := newHeapFrontierBuf()
	for i := 0; i < len(f.data)-1; i++ {
		f.Push(uint64(i), 0, 0)
	}
	for b.Loop() {
		n, _, _ := f.Pop()
		f.Push(n, 0, 0)
	}
}
func TestFrontierWrapRollback(t *testing.T) {
	f := &FrontierBuf{data: make([]NodeDepth, 3)}
	for i := 0; i < 3; i++ {
		f.Push(uint64(i), 0, 0)
	}
	f.Pop()
	f.Pop()
	saved := f.tail
	if !f.Push(3, 0, 0) || !f.Push(4, 0, 0) || f.Push(5, 0, 0) {
		t.Fatal("capacity")
	}
	for i := saved; i < f.tail; i++ {
		if f.data[f.slotIndex(i)].NodeID != uint64(i) {
			t.Fatal("rollback")
		}
	}
	f.tail = saved
	f.Push(6, 1, 2)
	for _, want := range []uint64{2, 6} {
		if got, _, _ := f.Pop(); got != want {
			t.Fatal(got)
		}
	}
	if !f.Empty() {
		t.Fatal("queue not empty")
	}
}
