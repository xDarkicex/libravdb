package graph

import (
	"math"
	"unsafe"

	"github.com/xDarkicex/libravdb/internal/storage"
	"github.com/xDarkicex/memory"
)

// An initial add-only epoch has the same ordering and visibility as one
// restored checkpoint. Keep one copy of its payload and two adjacency
// permutations. Only touched endpoints need mutable pages or version chains.
type bulkCheckpoint struct {
	arena      *memory.Arena
	size, lsn  uint64
	edges      []bulkEdge
	properties []byte
}
type bulkEdge struct {
	src, tgt uint64
	end      uint32
	weight   float32
	kind     uint8
}

func (b *checkpointAdjacency) count() int {
	if b.bulk != nil {
		return len(b.bulk.edges)
	}
	return len(b.rows)
}
func (b *checkpointAdjacency) row(i int) storage.GraphRow {
	if b.bulk == nil {
		return b.rows[i]
	}
	p := b.bulk
	e := p.edges[i]
	var start uint32
	if i > 0 {
		start = p.edges[i-1].end
	}
	var data []byte
	if start < e.end {
		data = p.properties[start:e.end:e.end]
	}
	return storage.GraphRow{Src: e.src, Tgt: e.tgt, Kind: e.kind, Weight: e.weight, Op: storage.GraphAdd, LSN: p.lsn, Data: data}
}

func (g *graphStore) publishInitialEdges(adds []storage.GraphEdgeOp, lsn uint64) bool {
	n := len(adds)
	if n < 4096 || uint64(n) > math.MaxUint32 || g.globalStamp.Load() != 0 {
		return false
	}
	var src, tgt, total uint64
	for i := range adds {
		r := &adds[i]
		src = max(src, r.Src)
		tgt = max(tgt, r.Tgt)
		total += uint64(len(r.Properties))
		if max(src, tgt) > uint64(n)*12 || total > math.MaxUint32 {
			return false
		}
	}
	g.lifecycleMu.Lock()
	defer g.lifecycleMu.Unlock()
	if !g.graphAvailableUnlocked() || g.globalStamp.Load() != 0 || g.metrics.edgesAdded.Load() != 0 || len(g.checkpoint.batches)+len(g.checkpoint.disk) != 0 {
		return false
	}
	// Seven aligned allocations. Offsets and links are relative to this arena.
	size := uint64(n)*(uint64(unsafe.Sizeof(bulkEdge{}))+9) + 4*(src+tgt+2) + total + 7*64
	if size > uint64(math.MaxInt) {
		return false
	}
	a, err := memory.NewArena(size, 64)
	if err != nil {
		return false
	}
	p := &bulkCheckpoint{arena: a, lsn: lsn, size: size}
	b := checkpointAdjacency{bulk: p}
	p.edges, err = memory.ArenaSliceUninitialized[bulkEdge](a, n)
	if err == nil && total > 0 {
		p.properties, err = memory.ArenaSliceUninitialized[byte](a, int(total))
	}
	if err == nil {
		b.visible, err = memory.ArenaSlice[bool](a, n)
	}
	for _, l := range []*checkpointLinks{&b.forward, &b.reverse} {
		high := src
		if l == &b.reverse {
			high = tgt
		}
		if err == nil {
			l.head, err = memory.ArenaSlice[uint32](a, int(high)+1)
		}
		if err == nil {
			l.next, err = memory.ArenaSliceUninitialized[uint32](a, n)
		}
		if err != nil {
			_ = a.Free()
			return false
		}
		l.head = l.head[:high+1]
		l.next = l.next[:n]
	}
	b.visible = b.visible[:n]
	for i := range adds {
		r := &adds[i]
		p.properties = append(p.properties, r.Properties...)
		p.edges = append(p.edges, bulkEdge{r.Src, r.Tgt, uint32(len(p.properties)), r.Weight, r.Kind})
	}
	for i := n - 1; i >= 0; i-- {
		e := p.edges[i]
		b.forward.next[i], b.forward.head[e.src] = b.forward.head[e.src], uint32(i+1)
		b.reverse.next[i], b.reverse.head[e.tgt] = b.reverse.head[e.tgt], uint32(i+1)
	}
	if !g.globalStamp.CompareAndSwap(0, uint32(n)) {
		_ = a.Free()
		return false
	}
	g.checkpoint.batches = append(g.checkpoint.batches, b)
	g.checkpoint.historyComplete = false
	g.metrics.edgesAdded.Add(uint64(n))
	g.metrics.mutationGeneration.Add(1)
	return true
}
