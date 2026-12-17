package libravdb

import (
	"slices"

	"github.com/xDarkicex/lexer"
	"github.com/xDarkicex/lexer/parser"
	"github.com/xDarkicex/libravdb/internal/graph"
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
	band := p.edges[depth].traversal
	for _, v := range views {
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
			if err := q.visitVertex(0, 0, depth+1, target, nil, nil); err != nil {
				return err
			}
			continue
		}
		if err := q.charge(); err != nil {
			return err
		}
		if _, ok := q.records[target]; !ok {
			continue
		}
		trail[depth] = id
		if err := q.fusedHops(p, target, trail, depth+1); err != nil {
			return err
		}
	}
	return nil
}

// Evaluate a deterministic terminal comparison once per endpoint in this
// read epoch. Never apply it to intermediate vertices or another snapshot.
type endpointDecision struct {
	pass bool
	work int
}
type cypherEndpointMask struct {
	alias   string
	entries map[uint64]endpointDecision
}

func (q *cypherMultiPathQuery) prepareEndpointMask() {
	if (!q.countStar && q.idStream == nil) || len(q.stages) != 1 {
		return
	}
	s := &q.stages[0]
	if len(s.paths) != 1 || s.where.Kind != parser.NodeKindBinaryExpr {
		return
	}
	p := &s.paths[0]
	if !q.canFuse(p) || len(p.edges) < 3 {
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
	alias := p.vertices[len(p.edges)].alias
	if alias == "" || sourceSpan(q.src, id.QualStart, id.QualEnd) != alias {
		return
	}
	q.endpointMask = &cypherEndpointMask{alias: alias, entries: make(map[uint64]endpointDecision)}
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
