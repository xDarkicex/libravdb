package libravdb

import (
	"context"
	"errors"

	"github.com/xDarkicex/libravdb/internal/optimizer"
	"github.com/xDarkicex/libravdb/internal/storage/singlefile"
)

// graphJoinRun reuses traversal buffers across the sources in one statement.
type graphJoinRun struct {
	executor *Executor
	plan     *optimizer.PhysicalPlan
	inputs   graphJoinInputs
	g        Graph
	bitset   *Bitset
	frontier *FrontierBuf
	results  []*SearchResult
}

func (r *graphJoinRun) full() bool { return r.plan.Limit > 0 && len(r.results) >= r.plan.Limit }

func canPackJoin(edges []EdgePlan, n int, join optimizer.GraphJoinPlan, predicates []optimizer.RelationalPredicate, limit int) bool {
	return len(edges) == 1 && edges[0].Max >= 3 && edges[0].Max <= 128 && n >= 32 && n <= 8192 && len(predicates) == 0 && len(join.SeedLabels) == 0 && limit <= 0
}

func (r *graphJoinRun) expand(ctx context.Context, join optimizer.GraphJoinPlan) error {
	predicates := graphJoinSourcePredicates(r.plan.Predicates, join, r.plan.CollectionName)
	edges := make([]EdgePlan, len(join.GraphEdges))
	for i, edge := range join.GraphEdges {
		edges[i] = graphEdgePlanForTraversal(edge)
	}
	packed := r.pack(ctx, join, edges, predicates)
	rows := r.inputs.seeds
	var masks []uint64
	for pos, row := range rows {
		if packed != nil && pos%64 == 0 {
			var err error
			masks, err = packed.walk(ctx, pos, min(pos+64, len(rows)), edges[0].Min, edges[0].Max, nil)
			if err != nil {
				return err
			}
		}
		if !r.inputs.matches(ctx, row, predicates) {
			continue
		}
		if err := r.expandSeed(ctx, join, row, edges, packed, masks, pos); err != nil {
			return err
		}
		if r.full() {
			break
		}
	}
	return nil
}

func (in graphJoinInputs) matches(ctx context.Context, row Record, predicates []optimizer.RelationalPredicate) bool {
	return in.live != nil || len(predicates) == 0 || recordMatchesPredicatesTracked(ctx, row, predicates)
}

func (r *graphJoinRun) expandSeed(ctx context.Context, join optimizer.GraphJoinPlan, row Record, edges []EdgePlan, packed *packedGraph, masks []uint64, pos int) error {
	node, err := r.executor.db.GetNodeID(ctx, r.plan.CollectionName, row.ID)
	if errors.Is(err, singlefile.ErrPageCorrupt) {
		return err
	}
	if err != nil {
		r.unmatched(join, row)
		return nil
	}
	if len(join.SeedLabels) > 0 && !graphLabelsMatch(r.g, node, join.SeedLabels) {
		return nil
	}
	reached, err := r.reachable(ctx, node, edges, join.MaxHops, packed, masks, pos)
	if err != nil {
		return err
	}
	before := len(r.results)
	for vid, final := range reached {
		if err := r.emit(ctx, join, row, vid, final); err != nil {
			return err
		}
		if r.full() {
			break
		}
	}
	if len(r.results) == before {
		r.unmatched(join, row)
	}
	return nil
}

func (r *graphJoinRun) unmatched(join optimizer.GraphJoinPlan, row Record) {
	if join.JoinType == 1 { // parser.JoinLeft
		r.appendResult(join, row, nil, row.ID+"|")
	}
}

func (r *graphJoinRun) appendResult(join optimizer.GraphJoinPlan, row Record, target *Record, id string) {
	r.results = append(r.results, &SearchResult{ID: id, Score: 1, Metadata: graphJoinProjectionMetadata(row, target, id, join, r.plan)})
}

// A vertex may be reached in several bands. Only final-band matches need
// the terminal label, but intermediate matches still produce rows.
func (r *graphJoinRun) reachable(ctx context.Context, node uint64, edges []EdgePlan, hops int, packed *packedGraph, masks []uint64, pos int) (map[uint64]bool, error) {
	seen := make(map[uint64]bool)
	if packed != nil {
		for j, m := range masks {
			if m&(uint64(1)<<uint(pos%64)) != 0 {
				seen[packed.ids[j]] = true
			}
		}
		return seen, nil
	}
	if len(edges) == 0 {
		seen[node] = true
		return seen, nil
	}
	err := r.g.BFSPattern(node, edges, hops, func(vid uint64, band, step int) bool {
		trackSQLGraphExpansion(ctx, 1)
		// Skip initialization visits unless the band permits zero hops.
		if step >= edges[band].Min {
			seen[vid] = seen[vid] || band == len(edges)-1
		}
		return !r.full()
	}, r.bitset, r.frontier)
	r.bitset.Clear()
	r.frontier.Clear()
	return seen, err
}

func (r *graphJoinRun) emit(ctx context.Context, join optimizer.GraphJoinPlan, row Record, vid uint64, final bool) error {
	_, id, err := r.executor.db.ResolveNodeID(ctx, vid)
	if errors.Is(err, singlefile.ErrPageCorrupt) {
		return err
	}
	if err != nil {
		return nil
	}
	terminal, ok, err := r.inputs.destination(ctx, id)
	if err != nil || !ok {
		return err
	}
	if !recordMatchesPredicatesTracked(ctx, terminal, join.TerminalPredicates) {
		return nil
	}
	if final && len(join.TerminalLabels) > 0 && !graphLabelsMatch(r.g, vid, join.TerminalLabels) {
		return nil
	}
	if !r.matchesAlternatives(ctx, join, row, terminal) {
		return nil
	}
	r.appendResult(join, row, &terminal, row.ID+"|"+id)
	return nil
}

func (r *graphJoinRun) matchesAlternatives(ctx context.Context, join optimizer.GraphJoinPlan, row, target Record) bool {
	return len(r.plan.PredicateAlternatives) == 0 || graphJoinMatchesAlternativesTracked(ctx, r.plan, map[string]Record{join.LeftAlias: row, join.TerminalAlias: target}, join.LeftAlias)
}

func (r *graphJoinRun) pack(ctx context.Context, join optimizer.GraphJoinPlan, edges []EdgePlan, predicates []optimizer.RelationalPredicate) *packedGraph {
	rows := r.inputs.seeds
	if !canPackJoin(edges, len(rows), join, predicates, r.plan.Limit) {
		return nil
	}
	return r.executor.packGraph(ctx, r.g, r.plan.CollectionName, rows, edges[0])
}
