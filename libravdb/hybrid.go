package libravdb

import (
	"cmp"
	"context"
	"iter"
	"maps"
	"slices"
	"strings"
	"unsafe"

	"github.com/xDarkicex/libravdb/internal/bm25"
	"github.com/xDarkicex/libravdb/internal/index"
	"github.com/xDarkicex/libravdb/internal/optimizer"
	"github.com/xDarkicex/libravdb/internal/storage/singlefile"
)

// ahead is a count of vector-only rows in the gap before this lexical
// hit, or the number of lexical hits preceding a vector-only row.
type hybridHit struct {
	rankedHit
	vector float32
	valid  bool
	ahead  int
}

func byRelevance(a, b rankedHit) int {
	if c := cmp.Compare(b.score, a.score); c != 0 {
		return c
	}
	return strings.Compare(a.id, b.id)
}

func byVector(a, b hybridHit) int {
	if a.valid != b.valid {
		if a.valid {
			return -1
		}
		return 1
	}
	if c := cmp.Compare(a.vector, b.vector); c != 0 {
		return c
	}
	return strings.Compare(a.id, b.id)
}

// Live, single-table queries can borrow both signals from one storage view.
// Joins, snapshots and overlays retain the general candidate-set evaluator.
func executeHybridRRF(ctx context.Context, col *Collection, plan *optimizer.PhysicalPlan) (*SearchResults, bool, error) {
	vector, text := plan.RRFComponents[0], plan.RRFComponents[1]
	if vector.Kind == optimizer.RRFComponentBM25 {
		vector, text = text, vector
	}
	if vector.Kind != optimizer.RRFComponentVectorDistance || text.Kind != optimizer.RRFComponentBM25 ||
		len(plan.Joins)+len(plan.GraphJoins) != 0 || plan.SnapshotLSN != 0 || epochFromContext(ctx) != nil || transactionFromContext(ctx) != nil {
		return nil, false, nil
	}
	native, ok := col.storage.(*singlefile.Collection)
	if !ok {
		return nil, false, nil
	}
	var hits []*index.SearchResult
	indexed := false
	if plan.HybridCandidates > 0 {
		var err error
		hits, indexed, err = col.hybridNeighbors(ctx, vector.Vector, plan.HybridCandidates)
		if err != nil {
			return nil, true, err
		}
	}
	out := &SearchResults{Columns: plan.Projections}
	err := native.WithBM25(ctx, text.TextColumn, func(x *bm25.Index, view singlefile.BM25View) error {
		stats := explainRanking(ctx)
		scores, err := scoreBM25(ctx, x, text.TextQuery, stats)
		if err != nil {
			return err
		}
		trackSQLIndexHit(ctx, 1)
		offset := max(plan.Offset, 0)
		if !indexed && offset >= view.Len() {
			return nil
		}
		window := view.Len()
		if plan.Limit >= 0 && plan.Limit < window-offset {
			window = offset + plan.Limit
		}
		count, ordinals := view.Len(), iter.Seq[uint32](view.Ordinals)
		if indexed {
			union, selected, err := hybridUnion(ctx, view, hits, scores, plan.HybridCandidates)
			if err != nil {
				return err
			}
			count, ordinals, scores = len(union), maps.Keys(union), selected
			trackSQLIndexHit(ctx, 1)
			if stats != nil {
				stats.Mode = "indexed"
				stats.IndexHits = len(hits)
				stats.UnionSize = count
			}
		}
		trackSQLRowsExamined(ctx, count)
		fields := singlefile.BM25Vector
		if planHasPredicates(plan) || len(plan.FTSPredicates) > 0 {
			fields = singlefile.BM25Full
		}
		projection := optimizer.VectorFuncProjection{IsDistance: vector.Ascending, QueryVector: vector.Vector}
		candidate := func(ord uint32) (hybridHit, bool) {
			row := view.Read(ord, fields)
			if fields == singlefile.BM25Full {
				r := Record{ID: row.ID, Ordinal: ord, Metadata: row.Metadata, Vector: row.Vector, Version: row.Version}
				if !planMatchesRecord(plan, r) || !recordMatchesFTSPredicates(r, plan.FTSPredicates) {
					return hybridHit{}, false
				}
			}
			hit := hybridHit{rankedHit: rankedHit{id: row.ID, ord: ord}}
			if len(row.Vector) > 0 && len(row.Vector) == len(vector.Vector) {
				if stats != nil {
					stats.VectorDistances++
					stats.VectorCandidates++
				}
				hit.valid = true
				hit.vector = computeVectorScore(col, projection, row.Vector)
				if !vector.Ascending {
					hit.vector = -hit.vector
				}
			}
			return hit, true
		}
		page, err := hybridWindow(ctx, count, ordinals, scores, candidate, rrfConstant(plan.RRFK), vector.Weight, text.Weight, offset, window, stats)
		if err != nil {
			return err
		}
		out.Results = make([]*SearchResult, 0, len(page))
		for _, h := range page {
			if err := ctx.Err(); err != nil {
				return err
			}
			row := view.Read(h.ord, singlefile.BM25Metadata)
			out.Results = append(out.Results, projectRRF(plan, h.id, h.score, cloneMetadata(row.Metadata)))
		}
		out.Total = len(page)
		return nil
	})
	return out, true, err
}

// hybridWindow ranks every lexical match and retains the best window
// non-matches. The live view caps window before any allocations.
func hybridWindow(ctx context.Context, count int, ordinals iter.Seq[uint32], scores map[uint32]float64, candidate func(uint32) (hybridHit, bool), k, vectorWeight, textWeight float64, offset, window int, stats *SQLExplainRanking) ([]rankedHit, error) {
	lexical := make([]hybridHit, 0, len(scores))
	for ord, score := range scores {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if h, ok := candidate(ord); ok {
			h.score = score
			lexical = append(lexical, h)
		}
	}

	if stats != nil {
		stats.BM25Candidates = uint64(len(lexical))
	}
	slices.SortFunc(lexical, func(a, b hybridHit) int { return byRelevance(a.rankedHit, b.rankedHit) })
	for i := range lexical {
		lexical[i].score = textWeight / (k + float64(i+1))
	}
	slices.SortFunc(lexical, byVector)

	// A vector-only row below the page window has at least window
	// better vector-only rows. It cannot win, but still affects the
	// exact vector rank of every lexical hit below its insertion point.
	others := bestK[hybridHit]{k: window, items: make([]hybridHit, 0, min(window, count-len(scores), 1024)), compare: byVector}
	if len(scores) < count {
		for ord := range ordinals {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			if _, exists := scores[ord]; exists {
				continue
			}
			h, ok := candidate(ord)
			if !ok {
				continue
			}
			if h.valid {
				pos, _ := slices.BinarySearchFunc(lexical, h, byVector)
				h.ahead = pos
				if pos < len(lexical) {
					lexical[pos].ahead++
				}
			}
			others.offer(h)
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if stats != nil {
		stats.BufferBytes = uint64(cap(lexical)+cap(others.items)) * uint64(unsafe.Sizeof(hybridHit{}))
	}
	if offset >= len(others.items)+len(lexical) {
		return nil, nil
	}
	winners := bestK[rankedHit]{k: window, items: make([]rankedHit, 0, min(window, len(others.items)+len(lexical))), compare: byRelevance}
	for i, h := range others.sorted() {
		if h.valid {
			h.score = vectorWeight / (k + float64(i+1+h.ahead))
		}
		winners.offer(h.rankedHit)
	}
	// The prefix sum reconstructs ranks in the full merged vector list,
	// including rows discarded by the bounded heap.
	ahead := 0
	for i, h := range lexical {
		ahead += h.ahead
		if h.valid {
			h.score += vectorWeight / (k + float64(i+1+ahead))
		}
		winners.offer(h.rankedHit)
	}
	if stats != nil {
		stats.BufferBytes += uint64(cap(winners.items)) * uint64(unsafe.Sizeof(rankedHit{}))
	}
	return winners.sorted()[offset:], nil
}

// Search before pinning storage to preserve the collection/index lock order.
// Only identities cross the boundary. All values come from the pinned view.
func (c *Collection) hybridNeighbors(ctx context.Context, vector []float32, n int) ([]*index.SearchResult, bool, error) {
	c.mu.RLock()
	defer c.mu.RUnlock()
	if c.closed || c.shards != nil || c.index == nil || len(vector) != c.config.Dimension ||
		(c.config.IndexType != HNSW && c.config.IndexType != IVFPQ) {
		return nil, false, nil
	}
	n = min(n, c.index.Size())
	if n == 0 {
		return nil, false, nil
	}
	hits, err := searchIndexWithEf(c.index, ctx, vectorForIndex(c.config.Metric, vector), n, 0, nil)
	return hits, true, err
}

// Shortlist independently, then retain both signals for every selected row.
func hybridUnion(ctx context.Context, view singlefile.BM25View, hits []*index.SearchResult, scores map[uint32]float64, n int) (map[uint32]struct{}, map[uint32]float64, error) {
	top := bestK[rankedHit]{k: n, compare: byRelevance}
	for ord, score := range scores {
		if err := ctx.Err(); err != nil {
			return nil, nil, err
		}
		top.offer(rankedHit{id: view.Read(ord, singlefile.BM25ID).ID, ord: ord, score: score})
	}
	union := make(map[uint32]struct{}, len(hits)+len(top.items))
	for _, h := range hits {
		if ord, ok := view.LiveOrdinal(h.ID, h.Ordinal); ok {
			union[ord] = struct{}{}
		}
	}
	for _, h := range top.items {
		union[h.ord] = struct{}{}
	}
	selected := make(map[uint32]float64, len(top.items))
	for ord := range union {
		if score, ok := scores[ord]; ok {
			selected[ord] = score
		}
	}
	return union, selected, nil
}
