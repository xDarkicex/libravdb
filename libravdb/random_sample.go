package libravdb

import (
	"context"
	"math/rand/v2"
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

	// Any contiguous window of a uniform permutation is a uniform sample.
	// OFFSET only reduces the available count. Never allocate LIMIT+OFFSET.
	projection := *plan
	projection.Offset, projection.Limit = 0, -1
	out := e.projectLiveScan(col, slots.records(), &projection)
	if plan.Distinct {
		seen = out.Total
	}
	rand.Shuffle(len(out.Results), func(i, j int) { out.Results[i], out.Results[j] = out.Results[j], out.Results[i] })
	n := min(len(out.Results), max(0, seen-plan.Offset))
	if plan.Limit >= 0 {
		n = min(n, plan.Limit)
	}
	out.Results = out.Results[:n]
	out.Total = n
	return out, nil
}
