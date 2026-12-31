package graph

import (
	"sync"

	"github.com/xDarkicex/libravdb/internal/storage"
)

// A row belongs to two ordered lists. One-based offsets keep the adjacency
// directory compact and preserve insertion order in each direction.
type checkpointAdjacency struct {
	bulk             *bulkCheckpoint
	rows             []storage.GraphRow
	visible          []bool
	forward, reverse checkpointLinks
	base             uint32
}
type checkpointLinks struct{ head, next []uint32 }

type checkpointPages struct {
	disk            []diskAdjacency
	mu              sync.Mutex
	batches         []checkpointAdjacency
	historyComplete bool
}

func linkCheckpoint(rows []storage.GraphRow, reverse bool) checkpointLinks {
	links := checkpointLinks{next: make([]uint32, len(rows))}
	var maxID uint64
	for _, r := range rows {
		id := r.Src
		if reverse {
			id = r.Tgt
		}
		maxID = max(maxID, id)
	}
	links.head = make([]uint32, maxID+1)
	for i := len(rows) - 1; i >= 0; i-- {
		id := rows[i].Src
		if reverse {
			id = rows[i].Tgt
		}
		links.next[i] = links.head[id]
		links.head[id] = uint32(i + 1)
	}
	return links
}

// Sparse IDs must never size a dense allocation. Mixed histories retain the
// scalar operation ordering, including drops, properties and duplicate keys.
func checkpointEligible(rows []storage.GraphRow) bool {
	if len(rows) < 4096 {
		return false
	}
	for _, r := range rows {
		if r.Op != storage.GraphAdd || max(r.Src, r.Tgt) > uint64(len(rows))*12 {
			return false
		}
	}
	return true
}

func (g *graphStore) RestoreGraphRows(rows []storage.GraphRow) error {
	for len(rows) > 0 {
		n := 0
		for n < len(rows) && rows[n].Op == storage.GraphAdd {
			n++
		}
		if n == 0 {
			n = 1
		}
		if err := g.restoreCheckpointRun(rows[:n:n]); err != nil {
			return err
		}
		rows = rows[n:]
	}
	return nil
}

func (g *graphStore) restoreCheckpointRun(rows []storage.GraphRow) error {
	if !checkpointEligible(rows) {
		for _, r := range rows {
			if err := r.Apply(g); err != nil {
				return err
			}
		}
		return nil
	}
	batch := checkpointAdjacency{rows: rows, visible: make([]bool, len(rows)), forward: linkCheckpoint(rows, false), reverse: linkCheckpoint(rows, true)}
	g.lifecycleMu.Lock()
	defer g.lifecycleMu.Unlock()
	if !g.graphAvailableUnlocked() {
		return ErrGraphClosed
	}
	batch.base = g.globalStamp.Add(uint32(len(rows))) - uint32(len(rows))
	g.checkpoint.historyComplete = false
	g.checkpoint.batches = append(g.checkpoint.batches, batch)
	g.metrics.edgesAdded.Add(uint64(len(rows)))

	return nil
}

// Either endpoint can be touched first. Both directional lists preserve
// commit order for a given key, and only the first installs its version.
func (g *graphStore) installVersion(b *checkpointAdjacency, pos int) {
	if b.visible[pos] {
		return
	}
	r := b.row(int(pos))
	g.RecordEdgeAddLSN(r.Src, r.Tgt, r.Weight, r.Kind, r.Data, r.LSN)
	b.visible[pos] = true
}

// Degree history spans every source, even those not traversed yet.
func (g *graphStore) loadDegreeHistory() {
	g.lifecycleMu.RLock()
	defer g.lifecycleMu.RUnlock()
	g.checkpoint.mu.Lock()
	defer g.checkpoint.mu.Unlock()
	if g.checkpoint.historyComplete {
		return
	}
	for i := range g.checkpoint.batches {
		b := &g.checkpoint.batches[i]
		for j := range b.count() {
			g.installVersion(b, j)
		}
	}
	for i := range g.checkpoint.disk {
		b := &g.checkpoint.disk[i]
		if err := b.pages.VisitEdges(0, false, true, func(pos uint32, r storage.GraphRow) error { b.version(g, pos, r); return nil }); err != nil {
			return
		}
	}
	g.checkpoint.historyComplete = true
}

// Materialize only the requested endpoint. A failed allocation leaves the
// cursor at the first uninstalled row. Never publish a duplicate on retry.
// Caller holds lifecycleMu for the lifetime of the underlying page pools.
func (g *graphStore) loadAdjacency(id uint64, reverse bool) error {
	if len(g.checkpoint.disk) == 0 && len(g.checkpoint.batches) == 0 {
		return nil
	}
	g.checkpoint.mu.Lock()
	defer g.checkpoint.mu.Unlock()
	for i := range g.checkpoint.disk {
		if err := g.checkpoint.disk[i].load(g, id, reverse); err != nil {
			return err
		}
	}
	for i := range g.checkpoint.batches {
		b := &g.checkpoint.batches[i]
		links := b.forward
		if reverse {
			links = b.reverse
		}
		if id >= uint64(len(links.head)) {
			continue
		}
		for links.head[id] != 0 {
			pos := links.head[id] - 1
			if err := g.installRow(b.row(int(pos)), b.base+pos+1, reverse); err != nil {
				return err
			}
			g.installVersion(b, int(pos))
			links.head[id] = links.next[pos]
		}
	}
	return nil
}

func (g *graphStore) installRow(r storage.GraphRow, stamp uint32, reverse bool) error {
	edge := Edge{Target: r.Tgt, Weight: r.Weight}
	edge.SetStamp(stamp)
	edge.SetKind(r.Kind)
	if reverse {
		edge.Target = r.Src
		return g.appendReverse(r.Tgt, edge, r.Data)
	}
	return g.appendPagedEdge(r.Src, edge, r.Data, g.index, g.pagePools[0])
}

func (g *graphStore) loadForwardPages() error {
	for i := range g.checkpoint.disk {
		b := &g.checkpoint.disk[i]
		var last uint64
		if err := b.pages.VisitEdges(0, false, true, func(pos uint32, r storage.GraphRow) error {
			if r.Src == last {
				return nil
			}
			last = r.Src
			return g.loadAdjacency(last, false)
		}); err != nil {
			return err
		}
	}
	for i := range g.checkpoint.batches {
		for node := range g.checkpoint.batches[i].forward.head {
			if err := g.loadAdjacency(uint64(node), false); err != nil {
				return err
			}
		}
	}
	return nil
}

// Both directions use the same stamp and temporal identity. Remember progress
// across retries so a pool allocation failure cannot duplicate earlier edges.
type diskAdjacency struct {
	pages   storage.GraphPages
	base    uint32
	loaded  [2]map[uint64]uint32
	visible map[uint32]bool
}

func (g *graphStore) AttachGraphPages(p storage.GraphPages) error {
	g.lifecycleMu.Lock()
	defer g.lifecycleMu.Unlock()
	if !g.graphAvailableUnlocked() {
		return ErrGraphClosed
	}
	n := p.EdgeCount()
	b := diskAdjacency{pages: p, base: g.globalStamp.Add(n) - n, visible: make(map[uint32]bool)}
	for i := range b.loaded {
		b.loaded[i] = make(map[uint64]uint32)
	}
	g.checkpoint.disk = append(g.checkpoint.disk, b)
	g.metrics.edgesAdded.Add(uint64(n))
	g.checkpoint.historyComplete = false
	return nil
}
func (b *diskAdjacency) version(g *graphStore, pos uint32, r storage.GraphRow) {
	if !b.visible[pos] {
		g.RecordEdgeAddLSN(r.Src, r.Tgt, r.Weight, r.Kind, r.Data, r.LSN)
		b.visible[pos] = true
	}
}
func (b *diskAdjacency) load(g *graphStore, id uint64, reverse bool) error {
	progress := b.loaded[0]
	if reverse {
		progress = b.loaded[1]
	}
	if progress[id] == ^uint32(0) {
		return nil
	}
	err := b.pages.VisitEdges(id, reverse, false, func(pos uint32, r storage.GraphRow) error {
		if pos < progress[id] {
			return nil
		}
		if err := g.installRow(r, b.base+pos+1, reverse); err != nil {
			return err
		}
		b.version(g, pos, r)
		progress[id] = pos + 1
		return nil
	})
	if err == nil {
		progress[id] = ^uint32(0)
	}
	return err
}

// RestoreClosedEdge records a complete historical interval without allocating
// two live adjacency pages just to retire them at the next commit.
func (g *graphStore) RestoreClosedEdge(r storage.GraphRow, end uint64) bool {
	if g.isUndirectedKind(r.Kind) {
		return false
	}
	g.RecordEdgeAddLSN(r.Src, r.Tgt, r.Weight, r.Kind, r.Data, r.LSN)
	g.RecordEdgeRemoveLSN(r.Src, r.Tgt, r.Kind, end)
	return true
}
