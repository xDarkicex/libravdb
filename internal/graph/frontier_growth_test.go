package graph

import "testing"

func TestFrontierRepeatedGrowth(t *testing.T) {
	for size := 1; size <= 17; size++ {
		for offset := 0; offset < size; offset++ {
			f := heapQueue(size)
			for i := 0; i < size; i++ {
				f.Push(uint64(i), 0, i)
			}
			for i := 0; i < offset; i++ {
				f.Pop()
			}
			saved := f.tail
			for i := size; i < 16*size; i++ {
				f.Push(uint64(i), 1, i)
			}
			for i := saved; i < f.tail; i++ {
				if f.data[f.slotIndex(i)].NodeID != uint64(i) {
					t.Fatal(size, offset, i)
				}
			}
			f.tail = saved
			for i := size; i < 32*size; i++ {
				f.Push(uint64(i), i%3, i)
			}
			for i := offset; i < 32*size; i++ {
				id, band, step := f.Pop()
				if id != uint64(i) || step != i || i >= size && band != i%3 {
					t.Fatal(size, offset, i, id, band, step)
				}
			}
			if !f.Empty() {
				t.Fatal(size, offset)
			}
		}
	}
}
func BenchmarkFrontierGrowth(b *testing.B) {
	for b.Loop() {
		f := newHeapFrontierBuf()
		for i := 0; i < 12000; i++ {
			f.Push(uint64(i), 0, i)
		}
		for i := 0; i < 12000; i++ {
			if id, _, _ := f.Pop(); id != uint64(i) {
				b.Fatal(i)
			}
		}
	}
}
