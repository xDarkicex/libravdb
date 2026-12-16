package graph

import (
	"math/rand"
	"testing"
)

// Compare mixed operations against an independent slice FIFO. Rollback
// positions, as in the page reader, are saved only across pushes.
func TestFrontierModel(t *testing.T) {
	r := rand.New(rand.NewSource(713))
	for _, size := range []int{0, 1, 3, 7, 32, 4092} {
		f := heapQueue(size)
		var want []NodeDepth
		push := func() {
			v := NodeDepth{NodeID: r.Uint64(), Band: int32(r.Intn(10)), Step: int32(r.Intn(1000))}
			if !f.Push(v.NodeID, int(v.Band), int(v.Step)) {
				t.Fatal("dropped push")
			}
			want = append(want, v)
		}
		pop := func() {
			id, b, s := f.Pop()
			if id != want[0].NodeID || b != int(want[0].Band) || s != int(want[0].Step) {
				t.Fatalf("initial capacity %d: got %d/%d/%d, want %+v", size, id, b, s, want[0])
			}
			want = want[1:]
		}
		for range 50000 {
			switch r.Intn(10) {
			case 0:
				saved, n := f.tail, len(want)
				for count := r.Intn(50); count > 0; count-- {
					push()
				}
				f.tail = saved
				want = want[:n]
			case 1, 2, 3, 4, 5:
				if len(want) > 0 {
					pop()
				}
			default:
				push()
			}
			if f.tail-f.head != len(want) || f.Empty() != (len(want) == 0) {
				t.Fatal("queue length mismatch")
			}
		}
		for len(want) > 0 {
			pop()
		}
	}
}
