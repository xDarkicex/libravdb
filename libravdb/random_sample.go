package libravdb

import (
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"math"
	"math/rand/v2"
	"slices"
	"strings"

	"github.com/xDarkicex/lexer/parser"
	"github.com/xDarkicex/libravdb/internal/optimizer"
)

// Route plain table samples to the streaming scan. Expressions such as
// LOWER(name) and RANDOM() projections still need the scalar evaluator.
func physicalRandomOrder(src []byte, doc *parser.QueryDoc, stmt *parser.SelectStmt) bool {
	if stmt.OrderBy.Kind != parser.NodeKindFunctionExpr || len(stmt.OrderTerms) != 1 || len(doc.FunctionExprs) != 1 ||
		len(doc.SelectStmts) != 1 || len(stmt.Joins) != 0 || stmt.FromTable.Kind != parser.NodeKindTableExpr || len(stmt.GroupBy) > 0 || virtualSelectHasAggregate(doc, stmt) {
		return false
	}
	f := doc.FunctionExprs[stmt.OrderBy.ID]
	return strings.EqualFold(sourceSpan(src, f.NameStart, f.NameEnd), "random") && !usesScalarArithmetic(doc)
}

// Algorithm R. After n qualifying rows each row has probability k/n of
// retention. The final shuffle makes the order uniform even when n <= k.
func reservoirSlot(seen, limit int, draw func(int) int) int {
	if limit < 0 || seen <= limit {
		return seen - 1
	}
	return draw(seen)
}

func (e *Executor) executeRandomSample(ctx context.Context, col *Collection, plan *optimizer.PhysicalPlan) (*SearchResults, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	k := plan.Limit
	// DISTINCT must deduplicate the projected population before shuffling.
	if plan.Distinct {
		k = -1
	}
	// Reuse the ordered scanner's owned slots, without its ranking heap.
	slots := scanTopK{
		columns:    scanProjectionColumns(plan),
		allColumns: len(plan.Projections) == 0,
		needVector: e.scanNeedsVector(plan),
	}
	var ranked bestK[sampleKey]
	if plan.SeededSample && !plan.Distinct {
		// A seeded OFFSET skips a stable prefix. Saturate before addition
		// and grow the heap only as qualifying records arrive.
		window := math.MaxInt
		if k >= 0 && plan.Offset < math.MaxInt-k {
			window = k + max(0, plan.Offset)
		}
		ranked = bestK[sampleKey]{k: window, compare: sampleCompare(plan.IsDesc)}
	}
	predicates := prepareFTSPredicates(plan.FTSPredicates)
	examined, seen := 0, 0
	visit := func(rec Record) {
		examined++
		if plan.SnapshotLSN != 0 {
			if !planMatchesSnapshotRecord(plan, &rec) {
				return
			}
		} else if !planMatchesRecord(plan, rec) {
			return
		}
		if !matchesPreparedFTS(rec, predicates) {
			return
		}
		if ranked.k > 0 {
			key := makeSampleKey(plan.SampleSeed, rec.ID, len(slots.ids))
			if len(ranked.items) == ranked.k {
				if ranked.compare(key, ranked.items[0]) >= 0 {
					return
				}
				key.slot = ranked.items[0].slot
			} else {
				slots.newSlot()
			}
			ranked.offer(key)
			slots.replace(key.slot, rec, 1)
			return
		}
		seen++
		i := reservoirSlot(seen, k, rand.IntN)
		if k >= 0 && i >= k {
			return
		}
		if i == len(slots.ids) {
			slots.newSlot()
		}
		slots.replace(i, rec, 1)
	}
	var err error
	switch {
	case plan.Limit == 0:
	// Keep the result schema without visiting any rows.
	case plan.SnapshotLSN != 0:
		err = col.ListVisibleAtLSN(ctx, plan.SnapshotLSN, func(r *Record) bool {
			visit(*r)
			return ctx.Err() == nil
		})
	case liveRelationalScan(ctx, plan):
		err = col.scanReadOnly(ctx, func(rec Record) error { visit(rec); return ctx.Err() })
	default:
		var rows []Record
		rows, err = recordsVisibleInContext(ctx, col)
		if err == nil {
			for _, r := range rows {
				if ctx.Err() != nil {
					break
				}
				visit(r)
			}
		}
	}
	trackSQLRowsExamined(ctx, examined)
	if err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	projection := *plan
	projection.Offset, projection.Limit = 0, -1
	rows := slots.records()
	if plan.SeededSample {
		if plan.Distinct {
			// Deduplication retains the first projected row. Pick the same
			// representative ID regardless of scan or insertion order.
			slices.SortFunc(rows, func(a, b *SearchResult) int { return strings.Compare(a.ID, b.ID) })
		} else {
			ordered := make([]*SearchResult, len(rows))
			for i, key := range ranked.sorted() {
				ordered[i] = rows[key.slot]
			}
			rows = ordered
		}
	}
	out := e.projectLiveScan(col, rows, &projection)
	if plan.SeededSample {
		if plan.Distinct {
			out.Results = sampleOrder(out.Results, plan.SampleSeed, plan.IsDesc, func(row *SearchResult) string { return row.ID })
		}
		out.Results = out.Results[min(len(out.Results), max(0, plan.Offset)):]
		if plan.Limit >= 0 && len(out.Results) > plan.Limit {
			out.Results = out.Results[:plan.Limit]
		}
		out.Total = len(out.Results)
		return out, ctx.Err()
	}
	if plan.Distinct {
		seen = out.Total
	}
	// For unseeded draws any contiguous window is a uniform sample.
	// OFFSET only reduces the available count.
	rand.Shuffle(len(out.Results), func(i, j int) { out.Results[i], out.Results[j] = out.Results[j], out.Results[i] })
	n := min(len(out.Results), max(0, seen-plan.Offset))
	if plan.Limit >= 0 {
		n = min(n, plan.Limit)
	}
	out.Results = out.Results[:n]
	out.Total = n
	return out, nil
}

// The fixed-width seed and exact ID bytes make priorities portable across
// platforms, restarts, compactions and scan orders. IDs break priority ties.
type sampleKey struct {
	priority uint64
	id       string
	slot     int
}

func makeSampleKey(seed uint64, id string, slot int) sampleKey {
	var prefix [8]byte
	binary.BigEndian.PutUint64(prefix[:], seed)
	h := sha256.New()
	h.Write(prefix[:])
	h.Write([]byte(id))
	var sum [sha256.Size]byte
	digest := h.Sum(sum[:0])
	return sampleKey{binary.BigEndian.Uint64(digest[:8]), id, slot}
}

func sampleCompare(desc bool) func(sampleKey, sampleKey) int {
	return func(a, b sampleKey) int {
		if desc {
			a, b = b, a
		}
		if c := cmp.Compare(a.priority, b.priority); c != 0 {
			return c
		}
		return strings.Compare(a.id, b.id)
	}
}

// Materialized scalar and DISTINCT queries share the streaming priority order.
func sampleOrder[T any](rows []T, seed uint64, desc bool, id func(T) string) []T {
	keys := make([]sampleKey, len(rows))
	for i, row := range rows {
		keys[i] = makeSampleKey(seed, id(row), i)
	}
	slices.SortFunc(keys, sampleCompare(desc))
	out := make([]T, len(rows))
	for i, key := range keys {
		out[i] = rows[key.slot]
	}
	return out
}
