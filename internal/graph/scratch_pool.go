package graph

import (
	"errors"
	"fmt"
	"sync"
	"sync/atomic"

	"github.com/xDarkicex/memory"
)

const defaultScratchSlabMaxSlots = 8

// scratchPool manages a segmented slice of off-heap ShardedFreeList pools for
// query-scoped graph traversal buffers (Bitset and FrontierBuf).
//
// Steady-state allocations hit the lock-free active segment fast path with zero
// Go-heap allocations. Under concurrency spikes that exhaust all existing
// segments, scratchPool appends a new lazily-mapped off-heap segment instead of
// failing with ErrFreelistExhausted.
type scratchPool struct {
	slotSize     uint64
	segmentSlots int
	numShards    int

	active     atomic.Pointer[memory.ShardedFreeList]
	mu         sync.RWMutex
	segments   []*memory.ShardedFreeList
	closed     bool
	newSegment func() (*memory.ShardedFreeList, error)
}

// scratchSlabSlots selects an exact divisor of segmentSlots for each lazily
// mmap'd slab inside a segment so PoolSize is always an exact multiple of
// SlabSize and memory.FreeList.reserve never strands tail slots.
func scratchSlabSlots(segmentSlots int) int {
	if segmentSlots <= defaultScratchSlabMaxSlots {
		return segmentSlots
	}
	for _, divisor := range [...]int{8, 4, 2} {
		if segmentSlots%divisor == 0 {
			return divisor
		}
	}
	return segmentSlots
}

func newScratchSegment(slotSize uint64, segmentSlots, numShards int) (*memory.ShardedFreeList, error) {
	slabSlots := scratchSlabSlots(segmentSlots)
	return memory.NewShardedFreeList(memory.FreeListConfig{
		PoolSize:  uint64(segmentSlots) * slotSize,
		SlotSize:  slotSize,
		SlabSize:  uint64(slabSlots) * slotSize,
		SlabCount: segmentSlots / slabSlots,
		Prealloc:  false,
	}, 64, numShards)
}

func newScratchPool(slotSize uint64, segmentSlots, numShards int) (*scratchPool, error) {
	if segmentSlots <= 0 {
		segmentSlots = 1
	}
	factory := func() (*memory.ShardedFreeList, error) {
		return newScratchSegment(slotSize, segmentSlots, numShards)
	}
	seg0, err := factory()
	if err != nil {
		return nil, err
	}
	p := &scratchPool{
		slotSize:     slotSize,
		segmentSlots: segmentSlots,
		numShards:    numShards,
		segments:     []*memory.ShardedFreeList{seg0},
		newSegment:   factory,
	}
	p.active.Store(seg0)
	return p, nil
}

// allocate leases a slot from an existing off-heap segment or appends a new
// off-heap segment when all existing segments are exhausted.
//
// Any fast-path failure falls through to the locked path so p.closed is always
// checked before surfacing a non-closed error to the caller.
func (p *scratchPool) allocate() (*memory.ShardedFreeList, []byte, bool, error) {
	if seg := p.active.Load(); seg != nil {
		if slot, err := seg.Allocate(); err == nil && slot != nil {
			return seg, slot, false, nil
		}
	}

	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed {
		return nil, nil, false, ErrGraphClosed
	}

	seg, slot, err := p.allocateExistingLocked()
	if err == nil {
		return seg, slot, false, nil
	}
	if !errors.Is(err, memory.ErrFreelistExhausted) {
		return nil, nil, false, err
	}

	seg, slot, err = p.growAndAllocateLocked()
	if err != nil {
		return nil, nil, false, err
	}
	return seg, slot, true, nil
}

func (p *scratchPool) allocateExistingLocked() (*memory.ShardedFreeList, []byte, error) {
	for i := len(p.segments) - 1; i >= 0; i-- {
		seg := p.segments[i]
		slot, err := seg.Allocate()
		if err == nil && slot != nil {
			p.active.Store(seg)
			return seg, slot, nil
		}
		if err != nil && !errors.Is(err, memory.ErrFreelistExhausted) {
			return nil, nil, err
		}
	}
	return nil, nil, memory.ErrFreelistExhausted
}

func (p *scratchPool) growAndAllocateLocked() (*memory.ShardedFreeList, []byte, error) {
	seg, err := p.newSegment()
	if err != nil {
		return nil, nil, err
	}
	slot, err := seg.Allocate()
	if err != nil || slot == nil {
		_ = seg.Free()
		if err == nil {
			err = fmt.Errorf("scratch segment allocate returned nil slot")
		}
		return nil, nil, err
	}
	p.segments = append(p.segments, seg)
	p.active.Store(seg)
	return seg, slot, nil
}

func (p *scratchPool) allocatedBytes() uint64 {
	if p == nil {
		return 0
	}
	p.mu.RLock()
	defer p.mu.RUnlock()
	var total uint64
	for _, seg := range p.segments {
		if seg != nil {
			total += seg.Stats().Allocated
		}
	}
	return total
}

func (p *scratchPool) segmentCount() uint64 {
	if p == nil {
		return 0
	}
	p.mu.RLock()
	defer p.mu.RUnlock()
	return uint64(len(p.segments))
}

func (p *scratchPool) free() error {
	if p == nil {
		return nil
	}
	p.mu.Lock()
	p.closed = true
	p.active.Store(nil)
	segments := p.segments
	p.segments = nil
	p.mu.Unlock()

	var errs []error
	for _, seg := range segments {
		if seg == nil {
			continue
		}
		if err := seg.Free(); err != nil {
			errs = append(errs, err)
		}
	}
	return errors.Join(errs...)
}
