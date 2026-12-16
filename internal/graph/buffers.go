package graph

import (
	"unsafe"

	"github.com/xDarkicex/memory"
)

const (
	bitsetSlotSize        = 131072
	frontierSlotSize      = 65536
	scratchSlotHeaderSize = 64
)

// Bitset is an off-heap dense bitset for tracking visited nodes.
type Bitset struct {
	owner  *graphStore
	next   *Bitset
	leased bool
	// Dense marks since Clear lie in [lo,hi). hi == 0 means empty.
	lo, hi      int
	states      visitedState
	interned    uint64
	pattern     []EdgePlan
	stride      uint64
	fifoThrough int
	data        []uint64
	slot        []byte
	pool        *memory.ShardedFreeList
}

func newBitset(slot []byte, pool *memory.ShardedFreeList) *Bitset {
	// user data starts at offset 64
	userData := slot[scratchSlotHeaderSize:]
	// length of user data in uint64s
	ptr := (*uint64)(unsafe.Pointer(&userData[0]))
	data := unsafe.Slice(ptr, len(userData)/8)
	// A new descriptor has no dirty history for the slot it just leased.
	clear(data)
	return &Bitset{data: data, slot: slot, pool: pool}
}

func newHeapBitset() *Bitset {
	return &Bitset{data: make([]uint64, (bitsetSlotSize-scratchSlotHeaderSize)/8)}
}

// Test returns true if the bit for nodeID is set.
func (b *Bitset) Test(nodeID uint64) bool {
	word := nodeID / 64
	bit := nodeID % 64
	if word >= uint64(len(b.data)) {
		v := b.stateValue(stateKey{node: word, band: sparseBand}, false)
		return v != nil && *v&(1<<bit) != 0
	}
	return (b.data[word] & (1 << bit)) != 0
}

// Set marks the bit for nodeID as true.
func (b *Bitset) Set(nodeID uint64) {
	word := nodeID / 64
	bit := nodeID % 64
	if word >= uint64(len(b.data)) {
		if v := b.stateValue(stateKey{node: word, band: sparseBand}, true); v != nil {
			*v |= 1 << bit
		}
		return
	}
	i := int(word)
	if i >= b.hi {
		if b.hi == 0 {
			b.lo = i
		}
		b.hi = i + 1
	} else if i < b.lo {
		b.lo = i
	}
	b.data[i] |= (1 << bit)
}

// Clear zeroes out the entire bitset.
func (b *Bitset) Clear() {
	b.states.reset()
	b.interned = 0
	b.pattern = nil
	b.stride = 1
	b.fifoThrough = 0
	// ClearBit may leave holes after rollback, but can never widen the span.
	if b.hi != 0 {
		clear(b.data[b.lo:b.hi])
		b.lo, b.hi = 0, 0
	}
}

// ClearBit clears a specific bit.
func (b *Bitset) ClearBit(nodeID uint64) {
	word := nodeID / 64
	bit := nodeID % 64
	if word >= uint64(len(b.data)) {
		if v := b.stateValue(stateKey{node: word, band: sparseBand}, false); v != nil {
			*v &^= 1 << bit
		}
		return
	}
	b.data[word] &^= (1 << bit)
}

// BeginPattern tracks local depths independently after the first band.
func (b *Bitset) BeginPattern(edges []EdgePlan) {
	b.Clear()
	b.pattern = edges
	for _, e := range edges {
		if e.Min > 0 && uint64(e.Min) >= b.stride {
			b.stride = uint64(e.Min) + 1
		}
	}
}

// BeginFIFOPattern is for a single seed and a FIFO queue. Every predecessor
// with Min == Max contributes a fixed number of hops plus one transition.
// Thus through the first variable band, dequeue order is nondecreasing in
// local step. Once Min is met, the earliest arrival has the most hops left.
// Later bands may have unequal entry depths and must retain full state.
func (b *Bitset) BeginFIFOPattern(edges []EdgePlan) {
	b.BeginPattern(edges)
	for b.fifoThrough+1 < len(edges) {
		e := edges[b.fifoThrough]
		if e.Min != e.Max {
			break
		}
		b.fifoThrough++
	}
}

func (b *Bitset) PatternKey(node uint64, band, step int) uint64 {
	if len(b.pattern) == 0 {
		return node
	}
	m := b.pattern[band].Min
	if band <= b.fifoThrough && step > m {
		step = m
	}
	if step < 0 {
		step = 0
	}
	bands := uint64(len(b.pattern))
	limit := uint64(len(b.data)) * 64
	if uint64(step) < b.stride && node < limit && bands <= limit && b.stride <= limit {
		base := node*bands + uint64(band)
		if base < limit && base*b.stride+uint64(step) < limit {
			return base*b.stride + uint64(step)
		}
	}
	// Intern oversized tuples outside the dense address range.
	v := b.stateValue(stateKey{node, uint64(band), uint64(step)}, true)
	if v == nil {
		return 0
	} // Err invalidates the traversal.
	if *v == 0 {
		*v = ^b.interned
		b.interned++
	}
	return *v
}

// Dominated checks a dequeued state, after speculative page reads have
// committed. A smaller accepting step leaves more hops for expansion.
func (b *Bitset) Dominated(node uint64, band, step int) bool {
	if band <= b.fifoThrough || step < b.pattern[band].Min || b.pattern[band].Max == b.pattern[band].Min {
		return false
	}
	// The reserved step distinguishes minima from interned tuples.
	// Store step+1 so a legitimate zero-hop arrival is distinct from empty.
	v := b.stateValue(stateKey{node, uint64(band), dominanceStep}, true)
	if v == nil {
		return false
	}
	next := uint64(step) + 1
	if *v != 0 && *v <= next {
		return true
	}
	*v = next
	return false
}

// VisitedKey computes the bitset index for a (node, band) pair.
// numBands is the total number of edge bands in the pattern.
// Index = nodeID * numBands + band.  Callers must ensure the result
// fits within the bitset capacity (1M bits for default slot).
func VisitedKey(nodeID uint64, band int, numBands int) uint64 {
	return nodeID*uint64(numBands) + uint64(band)
}

// NodeDepth represents an entry in the BFS frontier queue.
// Kept at 16 bytes so pool sizing (4096 entries per 65536 B slot) is unchanged.
type NodeDepth struct {
	NodeID uint64
	Band   int32
	Step   int32
}

// FrontierBuf is an off-heap queue for BFS traversal.
type FrontierBuf struct {
	// Keep the read/write cursors together. wrap mirrors len(data) so Pop
	// stays inlineable. Only standalone heap queues can change capacity.
	data             []NodeDepth
	head, tail, wrap int
	first            *frontierPage
	next             *FrontierBuf
	leased           bool
	owner            *graphStore
	// oldest retains the drained prefix until the next spill, rollback or Clear.
	oldest, last, idle *frontierPage
	err                error
	slot               []byte
	pool               *memory.ShardedFreeList
}

func newFrontierBuf(slot []byte, pool *memory.ShardedFreeList) *FrontierBuf {
	userData := slot[scratchSlotHeaderSize:]
	ptr := (*NodeDepth)(unsafe.Pointer(&userData[0]))
	// Calculate how many NodeDepth structs fit into userData
	capacity := len(userData) / int(unsafe.Sizeof(NodeDepth{}))
	data := unsafe.Slice(ptr, capacity)
	return &FrontierBuf{wrap: len(data), data: data, slot: slot, pool: pool}
}

func newHeapFrontierBuf() *FrontierBuf {
	capacity := (frontierSlotSize - scratchSlotHeaderSize) / int(unsafe.Sizeof(NodeDepth{}))
	return heapQueue(capacity)
}

func heapQueue(capacity int) *FrontierBuf {
	return &FrontierBuf{wrap: capacity, data: make([]NodeDepth, capacity)}
}

// Push adds an item, keeping logical offsets stable for page rollback.
func (f *FrontierBuf) Push(nodeID uint64, band, step int) bool {
	return f.PushEntry(NodeDepth{nodeID, int32(band), int32(step)})
}

// PushEntry accepts the stored representation directly so the common
// contiguous write fits the Go inliner budget.
func (f *FrontierBuf) PushEntry(item NodeDepth) bool {
	if f.tail >= f.wrap {
		return f.pushWrapped(item)
	}
	f.data[f.tail] = item
	f.tail++
	return true
}

// Keep logical offsets stable across pushes so BFS can undo a whole page.
func (f *FrontierBuf) slotIndex(i int) int {
	if i >= len(f.data) {
		return i - len(f.data)
	}
	return i
}

// Pop removes and returns the first item in the frontier queue.
func (f *FrontierBuf) Pop() (id uint64, band, step int) {
	if f.head == f.tail {
		return
	}
	item := f.data[f.head]
	if p := f.first; p != nil {
		f.data[f.head] = p.entries[p.read]
		p.read++
		if p.read == p.write {
			f.first = p.next
		}
	}
	f.head++
	if f.head == f.wrap {
		f.tail -= f.head
		f.head = 0
	}
	return item.NodeID, int(item.Band), int(item.Step)
}

// Empty returns true if the queue is empty.
func (f *FrontierBuf) Empty() bool {
	return f.head == f.tail
}

// Clear resets the frontier queue without allocating.
func (f *FrontierBuf) Clear() {
	if f.oldest != nil {
		f.last.next = f.idle
		f.idle = f.oldest
		f.oldest = nil
		f.first = nil
		f.last = nil
	}
	f.err = nil
	f.head = 0
	f.tail = 0
}
