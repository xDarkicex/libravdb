package graph

import (
	"context"
	"slices"

	"github.com/xDarkicex/libravdb/internal/storage"
)

// KindStarts returns a superset of possible starting vertices. Include
// unmaterialized checkpoint rows and historical versions. The transaction
// must still check visibility, direction and properties during expansion.
func (g *graphStore) KindStarts(ctx context.Context, plan EdgePlan) ([]uint64, error) {
	g.lifecycleMu.RLock()
	defer g.lifecycleMu.RUnlock()
	if !g.graphAvailableUnlocked() {
		return nil, ErrGraphClosed
	}
	seen := make(map[uint64]struct{})
	add := func(src, dst uint64, kind uint8) {
		if !plan.KindSet.Has(kind) {
			return
		}
		both := g.isUndirectedKind(kind)
		if plan.Dir >= 0 || both {
			seen[src] = struct{}{}
		}
		if plan.Dir <= 0 || both {
			seen[dst] = struct{}{}
		}
	}
	for _, b := range g.checkpoint.disk {
		if err := b.pages.VisitEdges(0, false, true, func(_ uint32, r storage.GraphRow) error {
			add(r.Src, r.Tgt, r.Kind)
			return ctx.Err()
		}); err != nil {
			return nil, err
		}
	}
	for _, b := range g.checkpoint.batches {
		for i := range b.count() {
			r := b.row(i)
			add(r.Src, r.Tgt, r.Kind)
		}
	}
	var scanErr error
	g.index.Iterate(func(node uint64) {
		if scanErr != nil {
			return
		}
		if scanErr = ctx.Err(); scanErr != nil {
			return
		}
		edges, err := g.neighborsFromTablePaged(node, g.index, g.pagePools[0], g.cfg.PageShards)
		if err != nil {
			scanErr = err
			return
		}
		for _, edge := range edges {
			add(node, edge.Target, edge.GetKind())
		}
	})
	if scanErr != nil {
		return nil, scanErr
	}
	g.temporalMu.Lock()
	for k := range g.temporalEdges {
		add(k.Src, k.Tgt, k.Kind)
	}
	g.temporalMu.Unlock()
	starts := make([]uint64, 0, len(seen))
	for node := range seen {
		starts = append(starts, node)
	}
	slices.Sort(starts)
	return starts, ctx.Err()
}
