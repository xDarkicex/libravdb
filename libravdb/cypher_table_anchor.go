package libravdb

import (
	"math"
	"strings"

	"github.com/xDarkicex/lexer"
	"github.com/xDarkicex/lexer/parser"
	"github.com/xDarkicex/libravdb/internal/storage/singlefile"
)

type tableAnchor struct {
	engine                   *singlefile.Engine
	target, field, want      string
	sourceField, sourceValue string
	seeds                    []singlefile.GraphSeed
	starts                   []uint64
	limit                    int
	orderedWindow            int
}

// Only a fresh, unfiltered epoch may use the current table directories.
// Restrict both owners explicitly, since different tables can share an ID.
// Keep the regular scan for bounded work, overlays and arbitrary expressions.
func (q *cypherMultiPathQuery) tableAnchorLookup(c *Collection, epoch *EpochTx) (*anchoredGraphRead, error) {
	engine, ok := q.db.storage.(*singlefile.Engine)
	if !ok || q.work != math.MaxInt || q.write != nil || q.mixedRead != nil || c.shards != nil || epoch.SnapshotLSN() == 0 || graphTraversalFilter(q.ctx) != nil || len(q.stages) != 1 || len(q.doc.VectorFuncs) != 0 || len(q.doc.FunctionExprs) != 0 {
		return nil, nil
	}
	s := q.stages[0]
	if s.match != nil || len(s.paths) != 1 {
		return nil, nil
	}
	p := s.paths[0]
	if p.named != nil && p.named.shortest {
		return q.shortestAnchor(engine, c, epoch, p)
	}
	if len(p.edges) > 0 {
		lookup, err := q.chainAnchor(engine, c, epoch, s)
		if lookup != nil || err != nil || len(p.edges) > 1 {
			return lookup, err
		}
	}
	if s.where.Kind != parser.NodeKindBinaryExpr {
		return nil, nil
	}
	if p.named != nil || len(p.vertices) != 2 || len(p.edges) != 1 || p.edges[0].quantified || p.edges[0].alias != "" {
		return nil, nil
	}
	a, b := p.vertices[0], p.vertices[1]
	// A directed, unnamed hop in one table can start at either keyed end.
	// Swap only private plan slices, leaving the cached plan untouched.
	_, endKeyed := b.properties["id"].(string)
	reverse := endKeyed && len(a.properties) == 0 && p.edges[0].traversal.Dir != 0 && len(b.labels) == 1 && b.labels[0] == c.name
	if reverse {
		a, b = b, a
	}
	id, keyed := a.properties["id"].(string)
	if len(a.labels) != 1 || a.labels[0] != c.name || len(b.labels) != 1 || a.alias == "" || b.alias == "" || a.alias == b.alias || len(a.dynamic)+len(b.dynamic)+len(b.properties) != 0 || len(a.properties) > 0 && !keyed {
		return nil, nil
	}
	owner, ok := c.GetGraph().(*collectionGraph)
	if !ok {
		return nil, nil
	}
	target, err := q.db.GetCollection(b.labels[0])
	if err != nil || target.shards != nil {
		return nil, nil
	}
	peer, ok := target.GetGraph().(*collectionGraph)
	if !ok || owner.Graph != peer.Graph {
		return nil, nil
	}
	filter := &tableAnchor{engine: engine, target: target.name}
	if !q.tableAnchorPredicates(s.where, a.alias, b.alias, q.db.vectorColumnName(c.name), filter) {
		return nil, nil
	}
	snapshot := epoch.SnapshotLSN()
	if !keyed {
		if filter.sourceField == "" {
			return nil, nil
		}
		seeds, current, err := engine.CurrentGraphSeeds(q.ctx, c.name, snapshot, filter.sourceField, filter.sourceValue)
		if err != nil || !current {
			return nil, err
		}
		filter.seeds = seeds
		return &anchoredGraphRead{table: filter, reader: engine, snapshot: snapshot}, nil
	}
	rec, node, count, current, err := engine.CurrentGraphPoint(c.name, id, 0, snapshot, "", "")
	if err != nil || !current {
		return nil, err
	}
	if reverse {
		edge := p.edges[0]
		edge.traversal.Dir = -edge.traversal.Dir
		p.edges = []cypherMultiPathEdge{edge}
		p.vertices = []cypherMultiPathVertex{a, b}
		q.stages[0].paths = []cypherMultiPathPlan{p}
	}
	return &anchoredGraphRead{table: filter, reader: engine, snapshot: snapshot, count: count, node: node, anchor: rec}, nil
}

// Use at most one string equality per endpoint to reject candidates early.
// The original WHERE is evaluated on all remaining bindings.
func (q *cypherMultiPathQuery) tableAnchorPredicates(where parser.NodeRef, source, target, vector string, t *tableAnchor) bool {
	builder := q.planBuilder()
	for _, ref := range builder.matchConjuncts(where, nil) {
		if ref.Kind != parser.NodeKindBinaryExpr {
			return false
		}
		e := q.doc.BinaryExprs[ref.ID]
		if lexer.Kind(e.Operator) != lexer.KindEquals || e.Left.Kind != parser.NodeKindIdentifier || e.NullTest != parser.NullTestNone {
			return false
		}
		value, ok := builder.cypherStringValue(e.Right)
		if !ok {
			return false
		}
		left := q.doc.Identifiers[e.Left.ID]
		alias, key := sourceSpan(q.src, left.QualStart, left.QualEnd), sourceSpan(q.src, left.Start, left.End)
		if alias == source && key == "id" {
			continue
		}
		if key == "" || strings.EqualFold(key, "id") || strings.EqualFold(key, vector) || strings.ContainsAny(key, "$@[") {
			return false
		}
		switch alias {
		case target:
			t.field, t.want = key, value
		case source:
			t.sourceField, t.sourceValue = key, value
		default:
			return false
		}
	}
	return true
}

func (q *cypherMultiPathQuery) tableEndpoint(node uint64, t *tableAnchor) (Record, bool, error) {
	tr, found, _, current, err := t.engine.CurrentGraphPoint(t.target, "", node, q.lookup.snapshot, t.field, t.want)
	if err != nil {
		return Record{}, false, err
	}
	if !current {
		return Record{}, false, errRetryGraphScan
	}
	if found == 0 {
		return Record{}, false, nil
	}
	r := q.rememberGraphRecord(node, tr)
	q.nodeOwners[node] = t.target
	return r, true, nil
}

// Intermediate vertices can cross table boundaries even when both labels
// agree. Only a single graph owner makes every hop and destination ID local.
func (q *cypherMultiPathQuery) shortestAnchor(engine *singlefile.Engine, c *Collection, epoch *EpochTx, p cypherMultiPathPlan) (*anchoredGraphRead, error) {
	if len(p.vertices) != 2 || q.stages[0].where.Kind != parser.NodeKindUnknown {
		return nil, nil
	}
	_, shared := c.GetGraph().(*collectionGraph)
	if !shared || len(q.db.graphCollectionNames(c.name)) != 1 {
		return nil, nil
	}
	id, source := shortestKey(p.vertices[0], c.name)
	_, target := shortestKey(p.vertices[1], c.name)
	if !source || !target {
		return nil, nil
	}
	snapshot := epoch.SnapshotLSN()
	rec, node, count, current, err := engine.CurrentGraphPoint(c.name, id, 0, snapshot, "", "")
	if err != nil || !current {
		return nil, err
	}
	return &anchoredGraphRead{table: &tableAnchor{engine: engine, target: c.name}, reader: engine, snapshot: snapshot, count: count, node: node, anchor: rec}, nil
}

func shortestKey(v cypherMultiPathVertex, table string) (string, bool) {
	id, ok := v.properties["id"].(string)
	return id, ok && len(v.labels) == 1 && v.labels[0] == table && len(v.dynamic) == 0
}
