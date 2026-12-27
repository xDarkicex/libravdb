package libravdb

import (
	"context"
	"errors"
	"strings"

	"github.com/xDarkicex/lexer"
	"github.com/xDarkicex/lexer/parser"
	"github.com/xDarkicex/libravdb/internal/graph"
	"github.com/xDarkicex/libravdb/internal/storage/singlefile"
)

var errChainLimit = errors.New("completed bounded MATCH")

func (q *cypherMultiPathQuery) chainComplete() bool {
	if q.lookup == nil || q.lookup.table == nil || q.lookup.table.limit <= 0 {
		return false
	}
	if q.idStream != nil {
		return q.idStream.remaining == 0
	}
	return len(q.rows) >= q.lookup.table.limit
}

func (q *cypherMultiPathQuery) chainAnchor(engine *singlefile.Engine, c *Collection, epoch *EpochTx, s cypherMultiPathStage) (*anchoredGraphRead, error) {
	snapshot := epoch.SnapshotLSN()
	p := s.paths[0]
	if p.named != nil {
		return nil, nil
	}
	owner, ok := c.GetGraph().(*collectionGraph)
	if !ok {
		return nil, nil
	}
	for _, v := range p.vertices {
		if len(v.labels) != 1 || v.labels[0] != c.name || len(v.properties)+len(v.dynamic) != 0 {
			return nil, nil
		}
	}
	for _, e := range p.edges {
		if e.alias != "" || e.quantified {
			return nil, nil
		}
	}
	t := &tableAnchor{engine: engine, target: c.name}
	if s.where.Kind == parser.NodeKindUnknown {
		if len(p.edges) == 1 {
			return nil, nil
		}
		first := p.edges[0].traversal
		reader, ok := owner.Graph.(interface {
			KindStarts(context.Context, EdgePlan) ([]uint64, error)
		})
		if !ok || first.KindSet == (graph.KindSet{}) {
			return nil, nil
		}
		starts, err := reader.KindStarts(q.ctx, first)
		if err != nil {
			return nil, err
		}
		t.starts = starts
	} else {
		position, ids, used, err := q.indexedChainIDs(c, s)
		if err != nil || !used {
			return nil, err
		}
		for _, id := range ids {
			if err := q.ctx.Err(); err != nil {
				return nil, err
			}
			node, err := engine.GetNodeID(q.ctx, c.name, id)
			if err != nil {
				return nil, nil
			}
			t.starts = append(t.starts, node)
		}
		if position > 0 {
			txn, err := epoch.GraphTxn(c.name)
			if err != nil {
				return nil, err
			}
			t.starts, err = chainPrefix(q.ctx, txn, p.edges[:position], t.starts)
			if err != nil {
				return nil, err
			}
		}
		c.metadataLookupCandidates.Add(uint64(len(ids)))
		trackSQLIndexHit(q.ctx, 1)
	}
	if !engine.GraphSnapshotCurrent(snapshot) {
		return nil, nil
	}
	trackSQLRowsExamined(q.ctx, len(t.starts))
	// Only stop at an accepted binding when no later operator can
	// reorder, combine or discard the projected rows.
	if !q.stmt.Distinct && len(q.stmt.OrderTerms) == 0 && q.stmt.Offset < 0 && q.stmt.OffsetExpr.Kind == parser.NodeKindUnknown {
		t.limit = virtualClauseInt(q.doc, q.src, q.stmt.Limit, q.stmt.LimitExpr, q.params)
		for _, proj := range q.doc.Projections[q.stmt.ProjectionsStart : q.stmt.ProjectionsStart+q.stmt.ProjectionsCount] {
			if proj.Expr.Kind != parser.NodeKindIdentifier {
				t.limit = 0
			}
		}
	}
	return &anchoredGraphRead{table: t, reader: engine, snapshot: snapshot}, nil
}

// Only mandatory conjuncts can restrict the start set. Resolve parameters
// per execution and keep the complete predicate on the original binding.
func (q *cypherMultiPathQuery) indexedChainIDs(c *Collection, s cypherMultiPathStage) (int, []string, bool, error) {
	b := q.planBuilder()
	refs := b.matchConjuncts(s.where, nil)
	for i, v := range s.paths[0].vertices {
		if v.alias == "" {
			continue
		}
		for _, ref := range refs {
			if ref.Kind != parser.NodeKindBinaryExpr {
				continue
			}
			e := q.doc.BinaryExprs[ref.ID]
			if lexer.Kind(e.Operator) != lexer.KindEquals || e.NullTest != parser.NullTestNone {
				continue
			}
			for _, pair := range [][2]parser.NodeRef{{e.Left, e.Right}, {e.Right, e.Left}} {
				if pair[0].Kind != parser.NodeKindIdentifier {
					continue
				}
				k := q.doc.Identifiers[pair[0].ID]
				if k.QualEnd <= k.QualStart || sourceSpan(q.src, k.QualStart, k.QualEnd) != v.alias {
					continue
				}
				field := sourceSpan(q.src, k.Start, k.End)
				if strings.EqualFold(field, "uuid") || strings.EqualFold(field, "id") || strings.EqualFold(field, q.db.vectorColumnName(c.name)) {
					continue
				}
				value, ok := b.cypherStringValue(pair[1])
				if !ok {
					continue
				}
				c.mu.RLock()
				text := c.config.MetadataSchema[field] == StringField
				c.mu.RUnlock()
				if !text {
					continue
				}
				ids, used, err := c.metadataPostingIDs(q.ctx, field, value)
				if used || err != nil {
					return i, ids, used, err
				}
			}
		}
	}
	return 0, nil, false, nil
}

// Walk back from a selective interior vertex. Deduplicate starts only.
// Forward DFS still enforces trail uniqueness and preserves every binding.
func chainPrefix(ctx context.Context, txn *graph.Txn, edges []cypherMultiPathEdge, nodes []uint64) ([]uint64, error) {
	for i := len(edges) - 1; i >= 0; i-- {
		seen := make(map[uint64]bool)
		var next []uint64
		band := edges[i].traversal
		for _, node := range nodes {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			for _, dir := range []int8{1, -1} {
				if band.Dir != 0 && dir != band.Dir {
					continue
				}
				read := txn.InboundNeighborsOverlayWithProperties
				if dir < 0 {
					read = txn.NeighborsOverlayWithProperties
				}
				views, err := read(node)
				if err != nil {
					return nil, err
				}
				for _, view := range views {
					target := view.Edge.Target
					if !seen[target] && (band.KindSet == (graph.KindSet{}) || band.KindSet.Has(view.Edge.GetKind())) {
						seen[target] = true
						next = append(next, target)
					}
				}
			}
		}
		nodes = next
	}
	return nodes, nil
}
