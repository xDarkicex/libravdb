package libravdb

import "slices"

// bestK retains the best k items, with the worst retained item at the root.
// Include the input ordinal as the final tie-breaker for stable results.
// Grow with observed rows, never with an unchecked SQL LIMIT.
type bestK[T any] struct {
	k       int
	items   []T
	compare func(T, T) int
}

// offer returns the discarded item for reuse, or zero while filling.
func (h *bestK[T]) offer(v T) T {
	if len(h.items) < h.k {
		h.items = append(h.items, v)
		if len(h.items) == h.k {
			for i := h.k/2 - 1; i >= 0; i-- {
				h.down(i)
			}
		}
		var zero T
		return zero
	}
	if h.compare(v, h.items[0]) < 0 {
		v, h.items[0] = h.items[0], v
		h.down(0)
	}
	return v
}

func (h *bestK[T]) down(i int) {
	for i < len(h.items)/2 {
		child := i*2 + 1
		if child+1 < len(h.items) && h.compare(h.items[child], h.items[child+1]) < 0 {
			child++
		}
		if h.compare(h.items[i], h.items[child]) >= 0 {
			return
		}
		h.items[i], h.items[child] = h.items[child], h.items[i]
		i = child
	}
}

func (h *bestK[T]) sorted() []T {
	slices.SortFunc(h.items, h.compare)
	return h.items
}
