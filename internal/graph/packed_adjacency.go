package graph

import (
	"errors"
	"sync/atomic"
	"unsafe"

	"github.com/xDarkicex/memory"
)

// A bounded direct-mapped copy of validated forward rows. Adjacent node
// IDs occupy adjacent rows. No page pointers or property chains are retained.
// The lifecycle lock protects arena lifetime, temporalMu protects contents.
const packedRows = 512

type packedRow struct {
	node, snapshot, revision uint64
	targets                  [EdgePageInlineCapacity]uint64
	weights                  [EdgePageInlineCapacity]float32
	stamps                   [EdgePageInlineCapacity]uint32
	count                    uint8
	latest                   bool
	pending, adding          bool
	position                 uint8
}

type packedBlock struct {
	arena *memory.Arena
	rows  []packedRow
}

type packedAdjacency struct {
	active atomic.Bool
	blocks [256]packedBlock
}

func (a *packedAdjacency) row(node uint64, create bool) *packedRow {
	b := &a.blocks[(node/packedRows)%uint64(len(a.blocks))]
	if b.rows == nil {
		if !create {
			return nil
		}
		arena, err := memory.NewArena(uint64(unsafe.Sizeof(packedRow{}))*packedRows+64, 64)
		if err != nil {
			return nil
		}
		rows, err := memory.ArenaSlice[packedRow](arena, packedRows)
		if err != nil {
			_ = arena.Free()
			return nil
		}
		b.arena, b.rows = arena, rows[:packedRows]
	}
	return &b.rows[node%packedRows]
}

func (a *packedAdjacency) close() error {
	var err error
	for i, b := range a.blocks {
		if b.arena != nil {
			err = errors.Join(err, b.arena.Free())
			a.blocks[i] = packedBlock{}
		}
	}
	return err
}

// Revision belongs to a direct-mapped slot, not its occupant. A colliding
// mutation may cause a retry, but eviction never resets the generation.
func (a *packedAdjacency) invalidate(node uint64) {
	if r := a.row(node, false); r != nil {
		r.revision++
		if r.node == node {
			r.snapshot = 0
			r.pending = false
		}
	}
}

// Stage a single append or swap-delete under the physical page lock. The
// candidate stays unreadable until its temporal event confirms the key and
// visibility boundary. An intervening read may rebuild it instead.
func (g *graphStore) stagePhysical(node uint64, before uint32, edge Edge, adding bool) {
	if !g.packed.active.Load() {
		return
	}
	g.temporalMu.Lock()
	defer g.temporalMu.Unlock()
	r := g.packed.row(node, false)
	if r == nil {
		return
	}
	r.revision++
	if r.node != node || r.snapshot == 0 {
		return
	}
	if !r.latest || r.pending || uint32(r.count) != before || edge.PropertyRef != 0 || adding && int(r.count) == len(r.targets) {
		r.snapshot = 0
		r.pending = false
		return
	}
	pos := r.count
	for j := range r.count {
		if r.targets[j] == edge.Target && uint8(r.stamps[j]>>24) == edge.GetKind() {
			if adding || pos != r.count {
				r.snapshot = 0
				return
			}
			pos = j
		}
	}
	if adding {
		r.targets[pos], r.stamps[pos] = edge.Target, edge.Stamp
	} else if pos == r.count {
		r.snapshot = 0
		return
	}
	r.pending, r.adding, r.position = true, adding, pos
}

// Called only with temporalMu held. A temporal-only change, out-of-order
// replay or mismatched physical operation requires normal reconstruction.
func (a *packedAdjacency) publish(key edgeTemporalKey, lsn uint64, adding bool, weight float32, properties []byte) {
	r := a.row(key.Src, false)
	if r == nil {
		return
	}
	r.revision++
	if r.node != key.Src {
		return
	}
	pos := r.position
	if !r.pending || r.snapshot == 0 || lsn < r.snapshot || r.adding != adding ||
		len(properties) != 0 || r.targets[pos] != key.Tgt || uint8(r.stamps[pos]>>24) != key.Kind {
		r.snapshot = 0
		r.pending = false
		return
	}
	if adding {
		r.weights[pos] = weight
		r.count++
	} else {
		r.count--
		r.targets[pos], r.weights[pos], r.stamps[pos] = r.targets[r.count], r.weights[r.count], r.stamps[r.count]
	}
	r.snapshot, r.pending = lsn, false
}

// Called under the page lock. Readers release temporalMu before taking
// any page locks, then recheck the sampled generations before publishing.
func (g *graphStore) invalidatePhysical(node uint64) {
	if !g.packed.active.Load() {
		return
	}
	g.temporalMu.Lock()
	g.packed.invalidate(node)
	g.temporalMu.Unlock()
}

type packedRevisions [EdgePageInlineCapacity]uint64

func (g *graphStore) cachedRows(frontier []EdgeView, dst *InlineBatch, snapshot uint64, revisions *packedRevisions) uint8 {
	g.temporalMu.Lock()
	defer g.temporalMu.Unlock()
	if !g.packed.active.Load() {
		g.packed.active.Store(true)
	}
	var hits uint8
	for i, v := range frontier {
		node := v.Edge.Target
		r := g.packed.row(node, true)
		if r == nil {
			continue
		}
		revisions[i] = r.revision
		if r.node != node || r.pending || r.snapshot == 0 || (r.snapshot != snapshot && (!r.latest || snapshot < r.snapshot)) {
			continue
		}
		dst.Counts[i] = r.count
		for j := range r.count {
			dst.Rows[i][j] = Edge{Target: r.targets[j], Weight: r.weights[j], Stamp: r.stamps[j]}
		}
		hits |= 1 << i
	}
	return hits
}
