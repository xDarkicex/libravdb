package libravdb

import (
	"context"

	"github.com/xDarkicex/lexer/parser"
	"github.com/xDarkicex/libravdb/internal/sqlparse"
)

type graphHistoryPlan struct {
	index graphCommitIndex
	kind  uint8
}

// The feed is the fallback for storage without a commit index. A single
// typed pattern can prune unrelated edge-only commits, except when the
// caller requested every version or a filter may depend on other state.
func planGraphHistory(ctx context.Context, doc *parser.QueryDoc, h sqlparse.GraphHistory, reader changeReader) graphHistoryPlan {
	index, _ := reader.(graphCommitIndex)
	plan := graphHistoryPlan{index: index}
	if index == nil || (!h.Changes && !h.Intervals) || graphTraversalFilter(ctx) != nil || len(doc.Edges) != 1 || len(doc.MatchPaths) != 1 || len(doc.FunctionExprs) != 0 {
		return plan
	}
	for _, stmt := range doc.SelectStmts {
		if stmt.Limit >= 0 || stmt.Offset >= 0 || stmt.LimitExpr.Kind != parser.NodeKindUnknown || stmt.OffsetExpr.Kind != parser.NodeKindUnknown {
			return plan
		}
	}
	edge := doc.Edges[0]
	if edge.TypeEnd > edge.TypeStart && len(edge.ExtraTypes) == 0 {
		plan.kind = ResolveEdgeKind(sourceSpan(h.Select, edge.TypeStart, edge.TypeEnd))
	}
	return plan
}

const flatPartition = -2
const timePartition = -1

// Favor temporal partitions when version intervals do not overlap.
// For low dimensions alternate two spatial levels with one time level.
func planVectorPartition(points []versionPoint, depth int) int {
	if len(points) <= 24 {
		return flatPartition
	}
	dim := len(points[0].vector)
	if dim > 32 || depth%3 == 2 {
		return timePartition
	}
	var latest, earliestEnd uint64
	for _, p := range points {
		latest = max(latest, p.from)
		if p.until != 0 && (earliestEnd == 0 || p.until < earliestEnd) {
			earliestEnd = p.until
		}
	}
	if earliestEnd != 0 && earliestEnd <= latest && depth%2 == 0 {
		return timePartition
	}
	return (depth - depth/3) % dim
}

// Discard impossible event streams before expanding bindings. A zero
// window cannot contain two strictly ordered hops.
func planEventPattern(links []timedLink, steps [][]string, window int64) bool {
	if len(links) < len(steps) || window == 0 && len(steps) > 1 {
		return false
	}
	needed := make(map[string]int)
	for _, s := range steps {
		needed[s[1]]++
	}
	for _, e := range links {
		if needed[e.kind] > 0 {
			needed[e.kind]--
		}
	}
	for _, n := range needed {
		if n > 0 {
			return false
		}
	}
	return true
}
