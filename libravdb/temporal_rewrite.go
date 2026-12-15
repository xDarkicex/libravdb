package libravdb

import (
	"context"
	"sort"

	"github.com/xDarkicex/lexer/parser"
)

// Only direct projections whose values depend on endpoint and depth can
// consume compressed walks. Other SELECTs retain full path evaluation.
type walkReduction uint8

const (
	enumerateWalks walkReduction = iota
	countWalks
	distinctTargets
	distinctDepths
	groupedTargets
	groupedDepths
)

func planWalkReduction(src []byte, doc *parser.QueryDoc, stmt *parser.SelectStmt, table *parser.TableExpr) walkReduction {
	if stmt == nil || stmt.ProjectionsCount == 0 || len(stmt.Joins) != 0 || stmt.WhereExpr.Kind != parser.NodeKindUnknown ||
		stmt.HavingExpr.Kind != parser.NodeKindUnknown || stmt.SetOp != parser.SetOpNone || orderByBoundScore(doc, stmt) {
		return enumerateWalks
	}
	alias := sourceSpan(src, table.Alias, table.AliasEnd)
	column := func(ref parser.NodeRef) string {
		if ref.Kind != parser.NodeKindIdentifier || ref.ID < 0 || int(ref.ID) >= len(doc.Identifiers) {
			return ""
		}
		id := doc.Identifiers[ref.ID]
		if id.QualEnd > id.QualStart && sourceSpan(src, id.QualStart, id.QualEnd) != alias {
			return ""
		}
		name := sourceSpan(src, id.Start, id.End)
		if name == "target" || name == "hops" {
			return name
		}
		return ""
	}
	projections := doc.Projections[stmt.ProjectionsStart : stmt.ProjectionsStart+stmt.ProjectionsCount]
	if stmt.Distinct {
		if len(stmt.GroupBy) > 0 {
			return enumerateWalks
		}
		// Nested consumers may inspect rows before applying SELECT clauses.
		if i := rootSelectIndex(doc); i < 0 || i >= len(doc.SelectStmts) || stmt != &doc.SelectStmts[i] {
			return enumerateWalks
		}
		mode := distinctTargets
		for _, p := range projections {
			if p.Star || column(p.Expr) == "" {
				return enumerateWalks
			}
			if column(p.Expr) == "hops" {
				mode = distinctDepths
			}
		}
		return mode
	}
	mode := countWalks
	var target, hops bool
	for _, ref := range stmt.GroupBy {
		switch column(ref) {
		case "target":
			target = true
		case "hops":
			hops = true
		default:
			return enumerateWalks
		}
	}
	if hops {
		mode = groupedDepths
	} else if target {
		mode = groupedTargets
	}
	for _, p := range projections {
		if !p.Star && p.Expr.Kind == parser.NodeKindIdentifier {
			name := column(p.Expr)
			if name == "target" && target || name == "hops" && hops {
				continue
			}
			return enumerateWalks
		}
		if p.Star || p.Expr.Kind != parser.NodeKindAggregateExpr || p.Expr.ID < 0 || int(p.Expr.ID) >= len(doc.AggregateExprs) {
			return enumerateWalks
		}
		a := doc.AggregateExprs[p.Expr.ID]
		if a.Func != parser.AggCount || a.HasWindow || a.OrderedSet {
			return enumerateWalks
		}
		if a.Expr.Kind == parser.NodeKindUnknown && !a.Distinct {
			continue
		}
		name := column(a.Expr)
		if name == "" {
			return enumerateWalks
		}
		// DISTINCT must retain the argument as well as every grouping key.
		// Ordinary counts in the same SELECT sum the retained multiplicities.
		if a.Distinct {
			if name == "hops" {
				mode = groupedDepths
			} else if mode == countWalks {
				mode = groupedTargets
			}
		}
	}
	return mode
}

// The private weight only exists on internal aggregate input rows. SQL
// projections cannot see it or construct it from a metadata field.
type walkWeight int

const walkWeightKey = "\x00temporal-walk-weight"

type walkArrival struct {
	target string
	tick   int64
}
type walkFrontier struct {
	walkArrival
	ways int
}

// At a fixed depth two walks with the same endpoint and last tick have
// identical suffixes. Keep their first BFS position and add multiplicities.
// This retains encounter order, including within equal-time batches.
func reduceWalks(ctx context.Context, adj map[string][]temporalEvent, unordered map[string]bool, origin string, depth int64, b *mixedGraphRead, mode walkReduction, lineage bool) ([]virtualSQLRow, error) {
	current := []walkFrontier{{walkArrival{target: origin}, 1}}
	var next []walkFrontier
	positions := make(map[walkArrival]int)
	var out []virtualSQLRow
	var seen map[string]int
	if mode != countWalks {
		seen = make(map[string]int)
	}
	total := 0
	for h := 1; len(current) > 0 && int64(h) <= depth; h++ {
		if mode == distinctDepths || mode == groupedDepths {
			clear(seen)
		}
		clear(positions)
		next = next[:0]
		for _, p := range current {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			edges := adj[p.target]
			if unordered[p.target] {
				sort.SliceStable(edges, func(i, j int) bool { return edges[i].tick < edges[j].tick })
				delete(unordered, p.target)
			}
			if !lineage && h > 1 {
				edges = edges[sort.Search(len(edges), func(i int) bool { return edges[i].tick > p.tick }):]
			}
			for _, e := range edges {
				// Every represented prefix would have charged h+1 units. Check
				// before multiplying, so neither the cost nor the counts can wrap.
				if p.ways > b.work/(h+1) {
					return nil, ErrCypherMultiPathWorkBudget
				}
				if err := b.charge(ctx, p.ways*(h+1)); err != nil {
					return nil, err
				}
				total += p.ways
				if mode != countWalks {
					pos, exists := seen[e.dst]
					if !exists {
						pos = len(out)
						seen[e.dst] = pos
						out = append(out, virtualSQLRow{ID: e.dst, Values: map[string]any{"target": e.dst, "hops": int64(h)}})
					}
					if mode == groupedTargets || mode == groupedDepths {
						values := out[pos].Values
						weight, _ := values[walkWeightKey].(walkWeight)
						values[walkWeightKey] = weight + walkWeight(p.ways)
					}
				}
				if int64(h) == depth {
					continue
				}
				key := walkArrival{e.dst, e.tick}
				if pos, ok := positions[key]; ok {
					next[pos].ways += p.ways
				} else {
					positions[key] = len(next)
					next = append(next, walkFrontier{key, p.ways})
				}
			}
		}
		current, next = next, current
	}
	if mode != countWalks {
		return out, nil
	}
	if total == 0 {
		return nil, nil
	}
	// All eligible COUNT arguments are non-null. One representative row
	// suffices for both COUNT(*) and COUNT(column).
	return []virtualSQLRow{{ID: origin, Values: map[string]any{"target": origin, "hops": int64(1), walkWeightKey: walkWeight(total)}}}, nil
}
