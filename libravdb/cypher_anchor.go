package libravdb

import (
	"errors"
	"math"
	"strings"

	"github.com/xDarkicex/lexer"
	"github.com/xDarkicex/lexer/parser"
	"github.com/xDarkicex/libravdb/internal/graph"
	"github.com/xDarkicex/libravdb/internal/storage"
	"github.com/xDarkicex/libravdb/internal/util"
	"github.com/xDarkicex/libravdb/internal/util/simd"
)

type graphPointReader interface {
	CurrentGraphRecord(collection, id string, node, snapshot uint64) (storage.TemporalRecord, uint64, uint64, bool)
}

type anchoredGraphRead struct {
	table             *tableAnchor
	numbers           storage.GraphNumberReader
	lanes             storage.GraphNumbers
	filterKey         string
	filterLiteral     any
	filterOp          lexer.Kind
	narrow, estimated bool
	reader            graphPointReader
	snapshot          uint64
	count             uint64
	node              uint64
	anchor            storage.TemporalRecord
}

// Only prepare ordinary qualified metadata comparisons. A failed literal
// parse must still be reported lazily, only when the endpoint is visited.
func (q *cypherMultiPathQuery) prepareAnchorFilter(key string, expr parser.BinaryExpr) {
	if groupedCypherQuery(q.ctx) == nil || key == "" || strings.ContainsAny(key, "$@[") ||
		strings.EqualFold(key, "null") || strings.EqualFold(key, "true") || strings.EqualFold(key, "false") {
		return
	}
	value, ok, err := q.db.virtualExprValue(q.ctx, q.src, q.doc, expr.Right, virtualSQLRow{}, q.params, q.legacy)
	if err != nil || !ok || value == nil {
		return
	}
	a := q.lookup
	a.filterKey, a.filterOp, a.filterLiteral = key, lexer.Kind(expr.Operator), value
	a.numbers, _ = a.reader.(storage.GraphNumberReader)
}

var errRetryGraphScan = errors.New("graph point read no longer current")

// Only a fresh read epoch can bypass overlay materialization. Require one
// owner so an ID lookup cannot hide another collection's matching anchor.
func (q *cypherMultiPathQuery) anchorLookup(c *Collection, epoch *EpochTx) *anchoredGraphRead {
	if q.write != nil || q.mixedRead != nil || c.shards != nil || graphTraversalFilter(q.ctx) != nil || epoch.SnapshotLSN() == 0 || len(q.stages) != 1 || len(q.doc.VectorFuncs) != 0 {
		return nil
	}
	s := &q.stages[0]
	if len(s.paths) != 1 || s.match != nil {
		return nil
	}
	p := &s.paths[0]
	if p.named != nil || len(p.vertices) == 0 || len(p.edges) > maxFusedHops {
		return nil
	}
	v := p.vertices[0]
	id, keyed := v.properties["id"].(string)
	if !keyed || len(v.labels) != 1 || v.labels[0] != c.name {
		return nil
	}
	if _, ok := c.GetGraph().(*collectionGraph); !ok {
		return nil
	}
	if len(q.db.graphCollectionNames(c.name)) != 1 {
		return nil
	}
	for _, edge := range p.edges {
		if edge.quantified {
			return nil
		}
	}
	// Avoid replaying arbitrary expressions on a concurrent commit.
	if s.where.Kind != parser.NodeKindUnknown {
		if s.where.Kind != parser.NodeKindBinaryExpr {
			return nil
		}
		e := q.doc.BinaryExprs[s.where.ID]
		if e.Left.Kind != parser.NodeKindIdentifier || e.Right.Kind != parser.NodeKindNumber {
			return nil
		}
	}
	reader, ok := q.db.storage.(graphPointReader)
	if !ok {
		return nil
	}
	snapshot := epoch.SnapshotLSN()
	rec, node, count, ok := reader.CurrentGraphRecord(c.name, id, 0, snapshot)
	if !ok {
		return nil
	}
	return &anchoredGraphRead{reader: reader, snapshot: snapshot, count: count, node: node, anchor: rec}
}

func (q *cypherMultiPathQuery) graphReadSize() int {
	if q.lookup != nil {
		return int(q.lookup.count)
	}
	return len(q.records)
}

func (q *cypherMultiPathQuery) loadAnchor() error {
	a := q.lookup
	// Preserve the existing work limit even though no scan is materialized.
	if a.count > uint64(q.work) {
		if err := q.ctx.Err(); err != nil {
			return err
		}
		return ErrCypherMultiPathWorkBudget
	}
	if err := q.chargeWork(int(a.count)); err != nil {
		return err
	}
	if t := a.table; t != nil {
		q.tableLabels[t.target] = true
		q.nodes = t.starts
		q.orderedWindow = t.orderedWindow
		if t.target != q.collectionName {
			q.graphOwners = []string{t.target}
		}
		for _, seed := range t.seeds {
			q.nodes = append(q.nodes, seed.Node)
			q.rememberGraphRecord(seed.Node, seed.Record)
		}
		t.seeds = nil
	}
	if a.node != 0 {
		q.byRecordID[a.anchor.ID] = a.node
		q.rememberGraphRecord(a.node, a.anchor)
	}
	return nil
}

func (q *cypherMultiPathQuery) graphRecord(node uint64) (Record, bool, error) {
	if r, ok := q.records[node]; ok || q.lookup == nil {
		return r, ok, nil
	}
	if node == 0 {
		return Record{}, false, nil
	}
	a := q.lookup
	if a.table != nil {
		return q.tableEndpoint(node, a.table)
	}
	rec, _, _, ok := a.reader.CurrentGraphRecord(q.collectionName, "", node, a.snapshot)
	if !ok {
		return Record{}, false, errRetryGraphScan
	}
	return q.rememberGraphRecord(node, rec), true, nil
}

func (q *cypherMultiPathQuery) rememberGraphRecord(node uint64, tr storage.TemporalRecord) Record {
	r := Record{ID: tr.ID, Metadata: tr.Metadata, Vector: tr.Vector, Ordinal: tr.Ordinal, Version: tr.Version}
	q.records[node] = r
	q.nodeOwners[node] = q.collectionName
	q.noteRecordWidth(node, r)
	return r
}
func (q *cypherMultiPathQuery) noteRecordWidth(node uint64, r Record) {
	width := 80 + len(r.Vector)*4 + util.EstimateMetadataSize(r.Metadata)
	if width > cypherNarrowVertexBytes {
		if q.wideVertices == nil {
			q.wideVertices = make(map[uint64]int)
		}
		q.wideVertices[node] = width - cypherNarrowVertexBytes
	}
}

// Read ahead without committing any traversal decisions. Unknown lanes
// (including invalidated snapshots) use the ordinary point reader.
func (q *cypherMultiPathQuery) numericMask(views []graph.EdgeView) (valid, pass uint8) {
	a := q.lookup
	for i, v := range views {
		a.lanes.Nodes[i] = v.Edge.Target
	}
	a.numbers.ReadGraphNumbers(q.collectionName, a.filterKey, a.snapshot, &a.lanes, len(views))
	b := &a.lanes
	valid = b.Valid
	if valid == 0 {
		return
	}
	if limit, ok := cypherInteger(a.filterLiteral); ok && b.Floats == 0 {
		gt, eq := simd.CompareInt64(&b.Values, limit)
		switch a.filterOp {
		case lexer.KindGreaterThan:
			pass = gt
		case lexer.KindGreaterEqual:
			pass = gt | eq
		case lexer.KindLessThan:
			pass = ^(gt | eq)
		case lexer.KindLessEqual:
			pass = ^gt
		case lexer.KindEquals:
			pass = eq
		case lexer.KindNotEqual:
			pass = ^eq
		default:
			return 0, 0
		}
		return valid, pass & valid
	}
	for i, x := range b.Values[:len(views)] {
		bit := uint8(1) << i
		if valid&bit == 0 {
			continue
		}
		var value any = x
		if b.Floats&bit != 0 {
			value = math.Float64frombits(uint64(x))
		}
		match, err := (cypherValueEvaluator{}).compareOrAddValues(a.filterOp, value, a.filterLiteral)
		if err != nil {
			valid &^= bit
		} else if match == true {
			pass |= bit
		}
	}
	return
}

// prepareEndpointMask has ruled out correlated endpoints, non-table labels,
// aliases shared with the start, and predicates other than a single terminal
// comparison. The point reader validates table membership under its lock.
// Keep a terminal binding only for the duration of the projection.
func (q *cypherMultiPathQuery) consumeAnchorEndpoint(alias string, node uint64, known, pass bool, id string) error {
	if err := q.charge(); err != nil {
		return err
	}
	if node == 0 {
		return nil
	}
	where := q.stages[0].where
	if known && !pass {
		q.rejected++
		return nil
	}
	if known {
		where = parser.NodeRef{}
	}
	r, err := q.endpointRecord(node, id, where)
	if err != nil {
		return err
	}
	return q.filterEndpoint(alias, node, r, where)
}

func (q *cypherMultiPathQuery) endpointRecord(node uint64, id string, where parser.NodeRef) (Record, error) {
	if id != "" && where.Kind == parser.NodeKindUnknown {
		return Record{ID: id}, nil
	}
	a := q.lookup
	tr, _, _, ok := a.reader.CurrentGraphRecord(q.collectionName, "", node, a.snapshot)
	if !ok {
		return Record{}, errRetryGraphScan
	}
	return Record{ID: tr.ID, Metadata: tr.Metadata, Vector: tr.Vector, Ordinal: tr.Ordinal, Version: tr.Version}, nil
}

func (q *cypherMultiPathQuery) filterEndpoint(alias string, node uint64, r Record, where parser.NodeRef) error {
	a := q.lookup
	if where.Kind != parser.NodeKindUnknown && a.filterLiteral != nil {
		if value := r.Metadata[a.filterKey]; value != nil {
			if _, numeric := cypherNumber(value); numeric {
				pass, err := (cypherValueEvaluator{}).compareOrAddValues(a.filterOp, value, a.filterLiteral)
				if err != nil || pass != true {
					q.rejected++
					return err
				}
				where = parser.NodeRef{}
			}
		}
	}
	return q.advanceEndpoint(alias, node, r, where)
}

func (q *cypherMultiPathQuery) advanceEndpoint(alias string, node uint64, r Record, where parser.NodeRef) error {
	q.binding.nodes[alias] = node
	q.binding.vertices[alias] = r
	defer delete(q.binding.nodes, alias)
	defer delete(q.binding.vertices, alias)
	if where.Kind != parser.NodeKindUnknown {
		expr := q.doc.BinaryExprs[where.ID]
		id := q.doc.Identifiers[expr.Left.ID]
		key := sourceSpan(q.src, id.Start, id.End)
		// Use the existing expression evaluator, preserving null and numeric types.
		// Special fields and missing properties require normal scope resolution.
		var row virtualSQLRow
		if _, present := r.Metadata[key]; present && key != "id" && key != q.vectorName && !q.integerKey(key) {
			row.Scopes = []virtualSQLScope{{Alias: alias, Values: r.Metadata, Vector: r.Vector, CypherNode: node}}
		} else {
			row = q.bindingRow(q.binding)
		}
		pass, err := q.testPredicate(where, row)
		if err != nil || !pass {
			q.rejected++
			return err
		}
	}
	q.noteRecordWidth(node, r)
	return q.advanceStage(0)
}
