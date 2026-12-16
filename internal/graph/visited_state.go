package graph

import "unsafe"

// Bands and steps are nonnegative ints. The reserved band encodes a
// sparse word without sacrificing any of the 64 bits of a vertex ID.
const (
	sparseBand    = ^uint64(0)
	dominanceStep = ^uint64(0)
)

type stateKey struct{ node, band, step uint64 }
type stateEntry struct {
	key   stateKey
	value uint64
}

const stateSlots = 1024

type stateBlock struct {
	children [2]*stateBlock
	stamps   [stateSlots]uint32
	entries  [stateSlots]stateEntry
}

// Graph-owned slabs use the same lease lifetime as the primary dense slot.
// The pool roots the mappings until all leases return. Links within them
// point only to other off-heap blocks, never to GC-managed objects.
type stateSlab struct {
	previous *stateSlab
	used     int
	blocks   [3]stateBlock
}

const _ = uint(bitsetSlotSize - scratchSlotHeaderSize - int(unsafe.Sizeof(stateSlab{})))

type visitedState struct {
	root       *stateBlock
	slab       *stateSlab
	generation uint32
	err        error
}

// Err reports allocation failure until the next Clear. A traversal with
// a failed mark must not return partial results as a successful query.
func (b *Bitset) Err() error { return b.states.err }

func (s *visitedState) reset() {
	s.err = nil
	if s.root == nil {
		return
	}
	s.generation++
	if s.generation != 0 {
		return
	}
	// Generation zero denotes an empty slot. Never resurrect old keys.
	for slab := s.slab; slab != nil; slab = slab.previous {
		for i := 0; i < slab.used; i++ {
			clear(slab.blocks[i].stamps[:])
		}
	}
	s.generation = 1
}

func (b *Bitset) newStateBlock() *stateBlock {
	s := &b.states
	slab := s.slab
	if slab == nil || slab.used == len(slab.blocks) {
		if b.owner == nil {
			// Standalone test bitsets do not own a graph pool.
			slab = new(stateSlab)
		} else {
			_, slot, grew, err := b.owner.bitsetPool.allocate()
			if err != nil {
				s.err = err
				return nil
			}
			if grew {
				b.owner.metrics.bitsetPoolGrows.Add(1)
			}
			slab = (*stateSlab)(unsafe.Pointer(&slot[scratchSlotHeaderSize]))
		}
		slab.previous = s.slab
		slab.used = 0
		s.slab = slab
	}
	block := &slab.blocks[slab.used]
	slab.used++
	block.children = [2]*stateBlock{}
	clear(block.stamps[:])
	return block
}

// Each level probes a bounded run. A full run routes to a child by
// another hash bit, so growth never relocates earlier entries. Within
// a generation even cleared bits retain their slot to preserve probe chains.
func (b *Bitset) stateValue(key stateKey, create bool) *uint64 {
	s := &b.states
	p := s.root
	if p == nil {
		if !create || s.err != nil {
			return nil
		}
		p = b.newStateBlock()
		if p == nil {
			return nil
		}
		s.root = p
		s.generation = 1
	}
	h := key.node ^ key.band*0x9e3779b97f4a7c15 ^ key.step*0xd6e8feb86659fd93
	h ^= h >> 30
	h *= 0xbf58476d1ce4e5b9
	h ^= h >> 27
	h *= 0x94d049bb133111eb
	h ^= h >> 31
	for {
		for j := uint64(0); j < 12; j++ {
			i := (h + j) & (stateSlots - 1)
			e := &p.entries[i]
			if p.stamps[i] != s.generation {
				if !create {
					return nil
				}
				p.stamps[i] = s.generation
				e.key = key
				e.value = 0
				return &e.value
			}
			if e.key == key {
				return &e.value
			}
		}
		branch := (h >> 10) & 1
		child := p.children[branch]
		if child == nil {
			if !create || s.err != nil {
				return nil
			}
			child = b.newStateBlock()
			if child == nil {
				return nil
			}
			p.children[branch] = child
		}
		p = child
		h = (h >> 11) | (h << 53)
	}
}
