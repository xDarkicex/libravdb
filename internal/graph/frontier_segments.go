package graph

import "unsafe"

// The allocator owns the first 64 bytes. Links point only into other
// leased slots. The segment number identifies the original freelist even
// when another segment becomes active.
type frontierPage struct {
	prev, next           *frontierPage
	segment, read, write int
	entries              [(frontierSlotSize - scratchSlotHeaderSize - 64) / 16]NodeDepth
}

const _ = uint(frontierSlotSize - scratchSlotHeaderSize - int(unsafe.Sizeof(frontierPage{})))

func (f *FrontierBuf) acquirePage() *frontierPage {
	if p := f.idle; p != nil {
		f.idle = p.next
		p.next = nil
		p.read = 0
		p.write = 0
		return p
	}
	pool := f.owner.frontierPool
	seg, slot, grew, err := pool.allocate()
	if err != nil {
		f.err = err
		return nil
	}
	if grew {
		f.owner.metrics.frontierPoolGrows.Add(1)
	}
	p := (*frontierPage)(unsafe.Pointer(&slot[scratchSlotHeaderSize]))
	pool.mu.RLock()
	i := len(pool.segments) - 1
	for pool.segments[i] != seg {
		i--
	}
	pool.mu.RUnlock()
	p.segment = i
	p.next = nil
	p.read = 0
	p.write = 0
	return p
}

func (f *FrontierBuf) releasePages() {
	f.Clear()
	if f.idle == nil {
		return
	}
	pool := f.owner.frontierPool
	pool.mu.RLock()
	defer pool.mu.RUnlock()
	for p := f.idle; p != nil; {
		next := p.next
		slot := unsafe.Slice((*byte)(unsafe.Add(unsafe.Pointer(p), -scratchSlotHeaderSize)), frontierSlotSize)
		_ = pool.segments[p.segment].Deallocate(slot)
		p = next
	}
	f.idle = nil
}

// The first ring always holds the oldest min(size,capacity) entries.
// Spill only the excess. A dequeue refills the vacated slot in O(1).
func (f *FrontierBuf) pushWrapped(item NodeDepth) bool {
	if i := f.tail - f.wrap; i < f.head {
		f.data[i] = item
		f.tail++
		return true
	}
	if f.err != nil {
		return false
	}
	if f.owner == nil {
		// Standalone heap queues have no owning graph or scratch pool.
		old := f.data
		f.data = make([]NodeDepth, max(1, len(old)*2))
		f.wrap = len(f.data)
		copy(f.data, old)
		copy(f.data[len(old):], old[:f.head])
		f.data[f.tail] = item
		f.tail++
		return true
	}
	if f.oldest != f.first {
		f.recycleConsumed()
	}
	p := f.last
	if p == nil || p.write == len(p.entries) {
		n := f.acquirePage()
		if n == nil {
			return false
		}
		n.prev = p
		if p == nil {
			f.first = n
			f.oldest = n
		} else {
			p.next = n
		}
		f.last = n
		p = n
	}
	p.entries[p.write] = item
	p.write++
	f.tail++
	return true
}

// recycleConsumed detaches drained pages before mutating either end.
func (f *FrontierBuf) recycleConsumed() {
	for f.oldest != f.first {
		p := f.oldest
		f.oldest = p.next
		p.next = f.idle
		f.idle = p
	}
	if f.first == nil {
		f.last = nil
	} else {
		f.first.prev = nil
	}
}

// Rollback never crosses a dequeue. Undo exactly the marks added by
// this page, including an incomplete last spill segment.
func (f *FrontierBuf) rollback(saved int, b *Bitset) {
	f.recycleConsumed()
	for f.tail > saved {
		f.tail--
		var nd NodeDepth
		if p := f.last; p != nil {
			p.write--
			nd = p.entries[p.write]
			if p.write == p.read {
				f.last = p.prev
				if f.last == nil {
					f.first = nil
					f.oldest = nil
				} else {
					f.last.next = nil
				}
				p.next = f.idle
				f.idle = p
			}
		} else {
			nd = f.data[f.slotIndex(f.tail)]
		}
		b.ClearBit(b.PatternKey(nd.NodeID, int(nd.Band), int(nd.Step)))
	}
}

// Err reports a failed page acquisition until the next Clear.
func (f *FrontierBuf) Err() error { return f.err }
