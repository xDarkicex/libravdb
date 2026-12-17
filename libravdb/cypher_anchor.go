package libravdb

import (
	"errors"

	"github.com/xDarkicex/lexer/parser"
	"github.com/xDarkicex/libravdb/internal/storage"
	"github.com/xDarkicex/libravdb/internal/util"
)

type graphPointReader interface {
	CurrentGraphRecord(collection, id string, node, snapshot uint64) (storage.TemporalRecord, uint64, uint64, bool)
}

type anchoredGraphRead struct {
	reader   graphPointReader
	snapshot uint64
	count    uint64
	node     uint64
	anchor   storage.TemporalRecord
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
	return &anchoredGraphRead{reader, snapshot, count, node, rec}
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

// prepareEndpointMask has ruled out correlated endpoints, non-table labels,
// aliases shared with the start, and predicates other than a single terminal
// comparison. The point reader validates table membership under its lock.
// Keep a terminal binding only for the duration of the projection.
func (q *cypherMultiPathQuery) consumeAnchorEndpoint(alias string, node uint64) error {
	if err := q.charge(); err != nil {
		return err
	}
	if node == 0 {
		return nil
	}
	a := q.lookup
	tr, _, _, ok := a.reader.CurrentGraphRecord(q.collectionName, "", node, a.snapshot)
	if !ok {
		return errRetryGraphScan
	}
	r := Record{ID: tr.ID, Metadata: tr.Metadata, Vector: tr.Vector, Ordinal: tr.Ordinal, Version: tr.Version}
	q.binding.nodes[alias] = node
	q.binding.vertices[alias] = r
	defer delete(q.binding.nodes, alias)
	defer delete(q.binding.vertices, alias)
	where := q.stages[0].where
	if where.Kind != parser.NodeKindUnknown {
		expr := q.doc.BinaryExprs[where.ID]
		id := q.doc.Identifiers[expr.Left.ID]
		key := sourceSpan(q.src, id.Start, id.End)
		// Use the existing expression evaluator, preserving null and numeric types.
		// Special fields and missing properties require normal scope resolution.
		var row virtualSQLRow
		if _, present := r.Metadata[key]; present && key != "id" && key != q.vectorName {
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
