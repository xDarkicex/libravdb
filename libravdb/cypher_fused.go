package libravdb

import (
	"slices"

	"github.com/xDarkicex/lexer"
	"github.com/xDarkicex/lexer/parser"
	"github.com/xDarkicex/libravdb/internal/graph"
	"github.com/xDarkicex/libravdb/internal/storage"
)

// Keep the exact DFS visitation order, including work charges. A short
// per-path trail avoids hashing and binding anonymous intermediate vertices.
const maxFusedHops = 8

func (q *cypherMultiPathQuery) canFuse(p *cypherMultiPathPlan) bool {
	if len(q.stages) != 1 || len(q.stages[0].paths) != 1 || q.stages[0].match != nil || q.write != nil || q.onBinding != nil || q.mixedRead != nil || p.named != nil || len(p.edges) < 2 || len(p.edges) > maxFusedHops {
		return false
	}
	for i, e := range p.edges {
		if e.alias != "" || e.quantified || e.traversal.Dir != 1 {
			return false
		}
		v := p.vertices[i]
		if i > 0 && (v.alias != "" || len(v.labels)+len(v.properties)+len(v.dynamic) != 0) {
			return false
		}
	}
	return true
}

func (q *cypherMultiPathQuery) fusedHops(p *cypherMultiPathPlan, node uint64, trail *[maxFusedHops]cypherRelationshipID, depth int) error {
	views, err := q.fusedNeighbors(node)
	if err != nil {
		return err
	}
	return q.expandFused(p, node, trail, depth, views)
}

func (q *cypherMultiPathQuery) expandFused(p *cypherMultiPathPlan, node uint64, trail *[maxFusedHops]cypherRelationshipID, depth int, views []graph.EdgeView) error {
	var batch graph.InlineBatch
	batched := false
	// Prefer cached sparse expansion for small, convergent graphs. On large
	// frontiers batch the preceding level too, without reordering siblings.
	lastPair := depth+2 == len(p.edges)
	if q.lookup != nil && len(q.endpoints) != 0 && len(views) > 1 &&
		(lastPair || (depth+3 == len(p.edges) && len(views) >= 4 && q.graphReadSize() > len(q.adjacency))) {
		var err error
		batched, err = q.txn.TryInlineBatch(views, &batch)
		if err != nil {
			return err
		}
		// A completed unordered DISTINCT stream cannot produce another row.
		// Bound the remaining two hops by counting even invalid trails. Each
		// edge and vertex costs one unit, plus at most two for a terminal
		// binding (64 bytes and at most two 128-byte vertices). If this
		// overestimate ever matters, replay exactly at the pinned snapshot.
		if lastPair && batched && q.lookup.narrow && q.idStream.remaining == 0 {
			units := 2 * len(views)
			for _, n := range batch.Counts[:len(views)] {
				units += 4 * int(n)
			}
			q.lookup.estimated = true
			return q.chargeWork(units)
		}
	}
	band := p.edges[depth].traversal
	var valid, pass uint8
	gather := depth+1 == len(p.edges) && q.lookup != nil && q.lookup.numbers != nil && len(q.endpoints) > 0
	for i, v := range views {
		if gather && i&7 == 0 {
			valid, pass = q.numericMask(views[i:min(i+8, len(views))])
		}
		if err := q.charge(); err != nil {
			return err
		}
		q.recordCypherExpansion(0, 0)
		if !band.MatchesWithProperties(v.Edge, v.Properties) {
			continue
		}
		target := v.Edge.Target
		id := cypherRelationshipID{from: node, to: target, kind: v.Edge.GetKind()}
		if id.from > id.to && q.graph.IsEdgeKindUndirected(id.kind) {
			id.from, id.to = id.to, id.from
		}
		if slices.Contains(trail[:depth], id) {
			continue
		}
		if depth+1 == len(p.edges) {
			// No later path in this clause can observe the used relationships.
			bit := uint8(1) << (i & 7)
			var id string
			if gather && q.lookup.narrow {
				id = q.lookup.lanes.IDs[i&7]
			}
			if err := q.fusedEndpoint(p, target, valid&bit != 0, pass&bit != 0, id); err != nil {
				return err
			}
			continue
		}
		if err := q.charge(); err != nil {
			return err
		}
		if q.lookup != nil && len(q.endpoints) > 0 {
			// Anonymous vertices require membership only. A tagged hit cannot
			// merge trails or change their multiplicity.
			if target == 0 {
				continue
			}
			a := q.lookup
			slot := &q.endpoints[target%uint64(len(q.endpoints))]
			if slot.Member != target {
				if _, _, _, ok := a.reader.CurrentGraphRecord(q.collectionName, "", target, a.snapshot); !ok {
					return errRetryGraphScan
				}
				slot.Member = target
			}
		} else if _, ok, err := q.graphRecord(target); err != nil {
			return err
		} else if !ok {
			continue
		}
		trail[depth] = id
		if batched {
			var next [graph.EdgePageInlineCapacity]graph.EdgeView
			for j := range batch.Counts[i] {
				next[j].Edge = batch.Rows[i][j]
			}
			if err := q.expandFused(p, target, trail, depth+1, next[:batch.Counts[i]]); err != nil {
				return err
			}
			continue
		}
		if err := q.fusedHops(p, target, trail, depth+1); err != nil {
			return err
		}
	}
	return nil
}

// Cache only the contribution of a complete legal trail. A prefix can
// never be merged by vertex: its used relationships constrain future hops.
// Compact IDs use direct addressing; sparse IDs use bounded tagged slots.
// Replaying a hit preserves both work limits and COUNT multiplicity.
func (q *cypherMultiPathQuery) fusedEndpoint(p *cypherMultiPathPlan, node uint64, known, pass bool, id string) error {
	if len(q.endpoints) == 0 {
		return q.visitVertex(0, 0, len(p.edges), node, nil, nil)
	}
	slot := &q.endpoints[node%uint64(len(q.endpoints))]
	if slot.Node == node && slot.Work > 0 && slot.Work <= q.work {
		if err := q.chargeWork(slot.Work); err != nil {
			return err
		}
		if slot.Counted {
			q.matchCount++
		}
		if slot.Rejected {
			q.rejected++
		}
		return nil
	}
	before, count, rejected := q.work, q.matchCount, q.rejected
	if q.lookup != nil {
		if err := q.consumeAnchorEndpoint(p.vertices[len(p.edges)].alias, node, known, pass, id); err != nil {
			return err
		}
	} else if err := q.visitVertex(0, 0, len(p.edges), node, nil, nil); err != nil {
		return err
	}
	*slot = graph.EndpointDecision{Member: slot.Member, Node: node, Work: before - q.work, Counted: count != q.matchCount, Rejected: rejected != q.rejected}
	return nil
}

func (q *cypherMultiPathQuery) prepareEndpointMask() {
	if (!q.countStar && (q.idStream == nil || q.idStream.distinctIDs == nil)) || q.explain != nil {
		return
	}
	s := &q.stages[0]
	p := &s.paths[0]
	if len(p.edges) < 3 || len(q.wideVertices) > 0 {
		return
	}
	v := p.vertices[len(p.edges)]
	// A repeated alias depends on the start. Property expressions may
	// reference other bindings, and ordinary graph labels may change.
	if v.alias == "" || v.alias == p.vertices[0].alias || len(v.dynamic)+len(v.properties) > 0 {
		return
	}
	for _, label := range v.labels {
		if !q.tableLabels[label] {
			return
		}
	}
	numeric := true
	if s.where.Kind != parser.NodeKindUnknown {
		if s.where.Kind != parser.NodeKindBinaryExpr {
			return
		}
		expr := q.doc.BinaryExprs[s.where.ID]
		if expr.Left.Kind != parser.NodeKindIdentifier || expr.Right.Kind != parser.NodeKindNumber {
			return
		}
		switch lexer.Kind(expr.Operator) {
		case lexer.KindGreaterEqual, lexer.KindGreaterThan, lexer.KindLessEqual, lexer.KindLessThan, lexer.KindEquals, lexer.KindNotEqual:
		default:
			return
		}
		id := q.doc.Identifiers[expr.Left.ID]
		if sourceSpan(q.src, id.QualStart, id.QualEnd) != v.alias {
			return
		}
		key := sourceSpan(q.src, id.Start, id.End)
		numeric = key != "id" && key != q.vectorName
		if numeric && q.lookup != nil {
			q.prepareAnchorFilter(key, expr)
		}
	}
	if a := q.lookup; numeric && a != nil && q.idStream != nil && q.idStream.distinctIDs != nil && q.idStream.top == nil && q.idStream.remaining > 0 {
		if r, ok := a.reader.(interface{ NarrowNumericGraphRows(string, uint64) bool }); ok {
			a.narrow = r.NarrowNumericGraphRows(q.collectionName, a.snapshot)
			if a.narrow && s.where.Kind == parser.NodeKindUnknown {
				a.numbers, _ = a.reader.(storage.GraphNumberReader)
			}
		}
	}
	q.endpoints, q.decisionLease = q.txn.LeaseDecisions(min(q.graphReadSize(), 512))
}

// A bounded, query-local cache shares adjacency reads across starts and
// converging prefixes. Direct mapping handles sparse 64-bit identities too:
// a collision only evicts an entry. Never cache a trail or filtered result.
type fusedAdjacency struct {
	node  uint64
	views []graph.EdgeView
}

func (q *cypherMultiPathQuery) fusedNeighbors(node uint64) ([]graph.EdgeView, error) {
	if len(q.adjacency) == 0 {
		return q.txn.NeighborsOverlayWithProperties(node)
	}
	entry := &q.adjacency[node%uint64(len(q.adjacency))]
	if entry.node == node && entry.views != nil {
		return entry.views, nil
	}
	views, err := q.txn.NeighborsOverlayWithProperties(node)
	if err == nil && cap(views) <= 64 {
		*entry = fusedAdjacency{node, views}
	}
	return views, err
}
