package graph

import (
	"errors"
	"sync"

	"github.com/xDarkicex/memory"
)

// ReverseIndex maintains inbound edges symmetrically to the forward index.
// It is used to quickly locate all inbound edges for a node when performing DropNodeEdges.
type ReverseIndex struct {
	singles [64]reverseShard
	locator *EdgeTableIndex
	pool    *memory.ShardedFreeList
}

func newReverseIndex(cfg GraphConfig) (*ReverseIndex, error) {
	pool, err := memory.NewShardedFreeList(memory.FreeListConfig{
		PoolSize:  uint64(cfg.PageSlots * 4096),
		SlotSize:  4096,
		SlabSize:  2 * 1024 * 1024,
		SlabCount: 32,
		Prealloc:  false,
	}, 64, cfg.PageShards)
	if err != nil {
		return nil, err
	}

	return &ReverseIndex{
		locator: NewEdgeTableIndex(1024),
		pool:    pool,
	}, nil
}

func (r *ReverseIndex) Close() error {
	if r == nil {
		return nil
	}
	for i := range r.singles {
		r.singles[i].edges = nil
	}
	var locatorErr, poolErr error
	if r.locator != nil {
		locatorErr = r.locator.Close()
		if locatorErr == nil {
			r.locator = nil
		}
	}
	if r.pool != nil {
		poolErr = r.pool.Free()
		if poolErr == nil {
			r.pool = nil
		}
	}
	return errors.Join(locatorErr, poolErr)
}

// An inbound adjacency with a single property-free edge needs no page.
// Keep the edge by value. Only the paged representation owns property refs.
// The shard lock serializes promotion, removal and retirement of the same ID.
type reverseShard struct {
	sync.RWMutex
	edges map[uint64]Edge
}

func (r *ReverseIndex) shard(id uint64) *reverseShard { return &r.singles[id%uint64(len(r.singles))] }

func (r *ReverseIndex) single(id uint64) (Edge, bool) {
	sh := r.shard(id)
	sh.RLock()
	edge, ok := sh.edges[id]
	sh.RUnlock()
	return edge, ok
}

func (g *graphStore) appendReverse(id uint64, edge Edge, props []byte) error {
	r := g.reverse
	sh := r.shard(id)
	sh.Lock()
	defer sh.Unlock()
	if previous, ok := sh.edges[id]; ok {
		// Publish the original edge first. If the next append fails the
		// existing edge remains visible in its new representation.
		if err := g.appendPagedEdge(id, previous, nil, r.locator, r.pool); err != nil {
			return err
		}
		delete(sh.edges, id)
	} else if len(props) == 0 && edge.PropertyRef == 0 && r.locator.Lookup(id) == nil {
		if sh.edges == nil {
			sh.edges = make(map[uint64]Edge)
		}
		sh.edges[id] = edge
		return nil
	}
	return g.appendPagedEdge(id, edge, props, r.locator, r.pool)
}
