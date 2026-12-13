package libravdb

import (
	"context"
	"errors"
	"fmt"
	"strings"

	apexjson "github.com/xDarkicex/apexJSON/v2"
	"github.com/xDarkicex/lexer"
	"github.com/xDarkicex/lexer/parser"
	"github.com/xDarkicex/libravdb/internal/catalog"
	"github.com/xDarkicex/libravdb/internal/graph"
	"github.com/xDarkicex/libravdb/internal/optimizer"
)

type cypherMultiPathPlan struct {
	vertices []cypherMultiPathVertex
	edges    []EdgePlan
	aliases  []string
}

type cypherMultiPathVertex struct {
	alias      string
	labels     []string
	properties map[string]interface{}
}

// Graph storage identifies a relationship by its endpoints and kind.
type cypherRelationshipID struct {
	from, to uint64
	kind     uint8
}

type cypherMultiPathQuery struct {
	db         *Database
	ctx        context.Context
	src        []byte
	doc        *parser.QueryDoc
	stmt       *parser.SelectStmt
	params     *optimizer.ParameterSet
	legacy     QueryParams
	graph      Graph
	txn        *graph.Txn
	paths      []cypherMultiPathPlan
	nodes      []uint64
	records    map[uint64]Record
	binding    cypherMatchBinding
	used       map[cypherRelationshipID]struct{}
	rows       []virtualSQLRow
	vectorName string
	work       int
}

type cypherMultiPathSource interface {
	MultiPathMatchSource(parser.NodeRef) ([]parser.NodeRef, []int)
}

func lexerSupportsCypherMultiPath() bool {
	_, ok := any(&parser.QueryDoc{}).(cypherMultiPathSource)
	return ok
}

func (db *Database) executeCypherMultiPath(ctx context.Context, src []byte, doc *parser.QueryDoc, params *optimizer.ParameterSet, legacy QueryParams) (*SearchResults, error) {
	source, ok := any(doc).(cypherMultiPathSource)
	_, pinnedSnapshot := querySnapshotLSN(ctx)
	if !ok || doc.Explain || pinnedSnapshot || len(doc.SelectStmts) != 1 {
		return nil, catalog.ErrMultiPathSourceUnsupported
	}
	stmt := &doc.SelectStmts[0]
	refs, ends := source.MultiPathMatchSource(stmt.FromTable)
	if len(refs) < 2 || len(ends) != 1 || ends[0] != len(refs) || stmt.PipeWithCount != 0 {
		return nil, catalog.ErrMultiPathSourceUnsupported
	}
	q := cypherMultiPathQuery{
		db: db, ctx: ctx, src: src, doc: doc, stmt: stmt, params: params, legacy: legacy,
		work:    db.config.cypherMultiPathWork,
		binding: cypherMatchBinding{nodes: make(map[string]uint64), vertices: make(map[string]Record), edges: make(map[string]cypherEdgeBinding)},
		used:    make(map[cypherRelationshipID]struct{}),
	}
	collection, err := q.plan(refs)
	if err != nil {
		return nil, err
	}
	epoch := epochFromContext(ctx)
	if epoch == nil {
		epoch, err = db.BeginEpochTx(ctx)
		if err != nil {
			return nil, err
		}
		q.ctx = epoch.Context(ctx)
		defer func() { _ = epoch.Rollback(q.ctx) }()
	} else {
		epoch.mu.Lock()
		pendingLabels := len(epoch.graphLabels) != 0
		epoch.mu.Unlock()
		if pendingLabels {
			return nil, catalog.ErrMultiPathSourceUnsupported
		}
	}
	if collection == nil || collection.GetGraph() == nil {
		return nil, catalog.ErrMultiPathSourceUnsupported
	}
	q.graph = collection.GetGraph()
	q.vectorName = db.vectorColumnName(collection.name)
	q.txn, err = epoch.GraphTxn(collection.name)
	if err != nil {
		return nil, err
	}
	if err := q.loadVertices(epoch, collection.name); err != nil {
		return nil, err
	}
	if err := q.matchPath(0); err != nil {
		return nil, err
	}
	rows, columns, err := db.projectCypherReturn(q.ctx, src, doc, stmt, q.rows, params, legacy)
	if err != nil {
		return nil, err
	}
	// projectCypherReturn already applies ordering and pagination.
	resultStmt := *stmt
	resultStmt.OrderBy = parser.NodeRef{}
	resultStmt.Limit, resultStmt.Offset = -1, -1
	resultStmt.LimitExpr, resultStmt.OffsetExpr = parser.NodeRef{}, parser.NodeRef{}
	return finishVirtualRows(db, doc, src, &resultStmt, rows, columns, params), nil
}

func (q *cypherMultiPathQuery) plan(refs []parser.NodeRef) (*Collection, error) {
	q.db.mu.RLock()
	cat := q.db.catalog
	q.db.mu.RUnlock()
	opt := optimizer.NewOptimizer(cat)
	var vertices, edges []parser.NodeRef
	keys := make(map[string]struct{})
	vertexAliases := make(map[string]bool)
	edgeAliases := make(map[string]bool)
	// Bound the stack used by fixed-length expansion independently of the
	// candidate budget, which can be configured for large graphs.
	const maxPatternVertices = 256
	for _, ref := range refs {
		if ref.Kind != parser.NodeKindMatchPath || ref.ID < 0 || int(ref.ID) >= len(q.doc.MatchPaths) {
			return nil, catalog.ErrMultiPathSourceUnsupported
		}
		path := &q.doc.MatchPaths[ref.ID]
		if path.Shortest || path.PathAliasEnd > path.PathAlias {
			return nil, catalog.ErrMultiPathSourceUnsupported
		}
		vs, es := mergePathElements(q.doc, path)
		if len(vs) != len(es)+1 || len(vertices)+len(vs) > maxPatternVertices {
			return nil, catalog.ErrMultiPathSourceUnsupported
		}
		plan := cypherMultiPathPlan{vertices: make([]cypherMultiPathVertex, 0, len(vs))}
		for _, ref := range vs {
			v := q.doc.Vertexes[ref.ID]
			vertex := cypherMultiPathVertex{alias: strings.ToLower(sourceSpan(q.src, v.Alias, v.AliasEnd))}
			if vertex.alias != "" {
				if edgeAliases[vertex.alias] {
					return nil, catalog.ErrMultiPathSourceUnsupported
				}
				vertexAliases[vertex.alias] = true
			}
			if v.LabelsCount > 0 {
				for _, label := range q.doc.VertexLabels[v.LabelsStart : v.LabelsStart+v.LabelsCount] {
					vertex.labels = append(vertex.labels, sourceSpan(q.src, label.Start, label.End))
				}
			} else if v.LabelEnd > v.LabelStart {
				vertex.labels = []string{sourceSpan(q.src, v.LabelStart, v.LabelEnd)}
			}
			if v.Predicate.Kind != parser.NodeKindUnknown {
				if !isMultiPathFilter(q.src, q.doc, v.Predicate, nil, 0) {
					return nil, catalog.ErrMultiPathSourceUnsupported
				}
				properties, err := q.db.mergePropertyMap(q.ctx, q.src, q.doc, v.Predicate, q.params, q.legacy)
				if err != nil {
					return nil, fmt.Errorf("%w: %v", catalog.ErrMultiPathSourceUnsupported, err)
				}
				vertex.properties = properties
				for key := range properties {
					keys[key] = struct{}{}
				}
			}
			plan.vertices = append(plan.vertices, vertex)
		}
		for _, ref := range es {
			edge := q.doc.Edges[ref.ID]
			quantifier, ok := any(edge).(interface{ HasQuantifier() bool })
			if !ok || quantifier.HasQuantifier() {
				return nil, catalog.ErrMultiPathSourceUnsupported
			}
			alias := strings.ToLower(sourceSpan(q.src, edge.Alias, edge.AliasEnd))
			if alias != "" {
				if vertexAliases[alias] {
					return nil, catalog.ErrMultiPathSourceUnsupported
				}
				edgeAliases[alias] = true
			}
			plan.aliases = append(plan.aliases, alias)
		}
		edgePlans, _, err := opt.ExtractMatchPath(q.doc, q.src, path, q.params)
		if err != nil {
			return nil, err
		}
		for _, edge := range edgePlans {
			plan.edges = append(plan.edges, graphEdgePlanForTraversal(edge))
		}
		q.paths = append(q.paths, plan)
		vertices, edges = append(vertices, vs...), append(edges, es...)
	}
	hasAlias := func(alias string) bool {
		alias = strings.ToLower(alias)
		return vertexAliases[alias] || edgeAliases[alias]
	}
	if !q.supportsExpressions(hasAlias) {
		return nil, catalog.ErrMultiPathSourceUnsupported
	}
	return q.db.cypherMatchCollectionForElements(q.doc, q.src, vertices, edges, keys)
}

func (q *cypherMultiPathQuery) supportsExpressions(hasAlias func(string) bool) bool {
	names := make(map[string]struct{}, q.stmt.ProjectionsCount)
	for i := int32(0); i < q.stmt.ProjectionsCount; i++ {
		projection := q.doc.Projections[q.stmt.ProjectionsStart+i]
		if !isMultiPathScalar(q.src, q.doc, projection.Expr, hasAlias) {
			return false
		}
		names[strings.ToLower(cypherProjectionName(q.src, q.doc, projection))] = struct{}{}
	}
	for _, term := range q.stmt.OrderTerms {
		if term.Expr.Kind != parser.NodeKindIdentifier {
			return false
		}
		id := q.doc.Identifiers[term.Expr.ID]
		if _, projected := names[strings.ToLower(sourceSpan(q.src, id.Start, id.End))]; !projected || id.QualEnd > id.QualStart {
			return false
		}
	}
	return q.stmt.WhereExpr.Kind == parser.NodeKindUnknown || isMultiPathFilter(q.src, q.doc, q.stmt.WhereExpr, hasAlias, 0)
}

func (q *cypherMultiPathQuery) loadVertices(epoch *EpochTx, collection string) error {
	records, err := epoch.ListRecords(q.ctx, collection)
	if err != nil {
		return err
	}
	q.records = make(map[uint64]Record, min(len(records), q.work))
	filter := graphTraversalFilter(q.ctx)
	for _, record := range records {
		if err := q.charge(); err != nil {
			return err
		}
		if filter != nil && !filter(collection, &record) {
			continue
		}
		node, err := epoch.LookupNodeID(q.ctx, collection, record.ID)
		if errors.Is(err, ErrRecordNotFound) {
			continue
		}
		if err != nil {
			return err
		}
		q.nodes = append(q.nodes, node)
		q.records[node] = record
	}
	return nil
}

func (q *cypherMultiPathQuery) charge() error {
	if err := q.ctx.Err(); err != nil {
		return err
	}
	if q.work <= 0 {
		return fmt.Errorf("Cypher multi-path MATCH work budget exceeded")
	}
	q.work--
	return nil
}

func (q *cypherMultiPathQuery) matchPath(i int) error {
	if i == len(q.paths) {
		row := q.db.cypherBindingRow(q.binding, q.vectorName)
		if q.stmt.WhereExpr.Kind != parser.NodeKindUnknown {
			matches, err := q.db.evalVirtualExpr(q.ctx, q.src, q.doc, q.stmt.WhereExpr, row, q.params, q.legacy)
			if err != nil || !matches {
				return err
			}
		}
		q.rows = append(q.rows, row)
		return nil
	}
	if node, ok := q.binding.nodes[q.paths[i].vertices[0].alias]; ok {
		return q.visitVertex(i, 0, node)
	}
	for _, node := range q.nodes {
		if err := q.visitVertex(i, 0, node); err != nil {
			return err
		}
	}
	return nil
}

func (q *cypherMultiPathQuery) visitVertex(pathIndex, position int, node uint64) error {
	if err := q.charge(); err != nil {
		return err
	}
	path := &q.paths[pathIndex]
	vertex := path.vertices[position]
	record, exists := q.records[node]
	if !exists || !graphLabelsMatch(q.graph, node, vertex.labels) || !mergeRecordMatches(&record, vertex.properties) {
		return nil
	}
	if vertex.alias != "" {
		if previous, bound := q.binding.nodes[vertex.alias]; bound {
			if previous != node {
				return nil
			}
		} else {
			q.binding.nodes[vertex.alias] = node
			q.binding.vertices[vertex.alias] = record
			defer delete(q.binding.nodes, vertex.alias)
			defer delete(q.binding.vertices, vertex.alias)
		}
	}
	if position == len(path.edges) {
		return q.matchPath(pathIndex + 1)
	}
	band := path.edges[position]
	if band.Dir >= 0 {
		views, err := q.txn.NeighborsOverlayWithProperties(node)
		if err != nil {
			return err
		}
		if err := q.visitRelationships(pathIndex, position, node, views, false); err != nil {
			return err
		}
	}
	if band.Dir <= 0 {
		views, err := q.txn.InboundNeighborsOverlayWithProperties(node)
		if err != nil {
			return err
		}
		return q.visitRelationships(pathIndex, position, node, views, true)
	}
	return nil
}

func (q *cypherMultiPathQuery) visitRelationships(pathIndex, position int, node uint64, views []graph.EdgeView, inbound bool) error {
	path := &q.paths[pathIndex]
	band, alias := path.edges[position], path.aliases[position]
	// A relationship variable repeated within this clause would require the
	// same relationship twice, which the default Cypher match mode forbids.
	if _, bound := q.binding.edges[alias]; bound {
		return nil
	}
	for _, view := range views {
		if err := q.charge(); err != nil {
			return err
		}
		target, kind := view.Edge.Target, view.Edge.GetKind()
		if !band.MatchesWithProperties(view.Edge, view.Properties) {
			continue
		}
		undirected := q.graph.IsEdgeKindUndirected(kind)
		if inbound && band.Dir == 0 && (undirected || target == node) {
			continue // The outgoing enumeration already visited this edge.
		}
		from, to := node, target
		if inbound {
			from, to = target, node
		}
		if undirected && from > to {
			from, to = to, from
		}
		id := cypherRelationshipID{from: from, to: to, kind: kind}
		if _, used := q.used[id]; used {
			continue
		}
		if alias != "" {
			var properties map[string]interface{}
			raw, err := graph.EdgePropertyJSON(view.Properties)
			if err != nil {
				return err
			}
			if len(raw) > 0 {
				if err := apexjson.Unmarshal(raw, &properties); err != nil {
					return err
				}
			}
			q.binding.edges[alias] = cypherEdgeBinding{from: from, target: to, kind: kind, weight: view.Edge.Weight, properties: properties}
		}
		q.used[id] = struct{}{}
		err := q.visitVertex(pathIndex, position+1, target)
		delete(q.used, id)
		if alias != "" {
			delete(q.binding.edges, alias)
		}
		if err != nil {
			return err
		}
	}
	return nil
}

func isMultiPathScalar(src []byte, doc *parser.QueryDoc, ref parser.NodeRef, hasAlias func(string) bool) bool {
	switch ref.Kind {
	case parser.NodeKindIdentifier:
		if hasAlias == nil {
			return true
		}
		id := doc.Identifiers[ref.ID]
		if id.QualEnd > id.QualStart {
			return hasAlias(sourceSpan(src, id.QualStart, id.QualEnd))
		}
		name := sourceSpan(src, id.Start, id.End)
		switch strings.ToLower(name) {
		case "null", "true", "false":
			return true
		}
		return (len(name) > 0 && (name[0] == '$' || name[0] == '@')) || hasAlias(name)
	case parser.NodeKindNumber:
		return true
	case parser.NodeKindString:
		literal := doc.Strings[ref.ID]
		value := sourceSpan(src, literal.Start+1, literal.End-1)
		return !literal.Escape && !strings.Contains(value, `\`) && !strings.Contains(value, "''")
	default:
		return false
	}
}

func isMultiPathFilter(src []byte, doc *parser.QueryDoc, ref parser.NodeRef, hasAlias func(string) bool, depth int) bool {
	if ref.Kind != parser.NodeKindBinaryExpr || depth >= 256 {
		return false
	}
	expr := doc.BinaryExprs[ref.ID]
	if expr.NullTest != parser.NullTestNone {
		return isMultiPathScalar(src, doc, expr.Left, hasAlias)
	}
	switch lexer.Kind(expr.Operator) {
	case lexer.KindAnd, lexer.KindOr:
		return isMultiPathFilter(src, doc, expr.Left, hasAlias, depth+1) && isMultiPathFilter(src, doc, expr.Right, hasAlias, depth+1)
	case lexer.KindEquals, lexer.KindNotEqual, lexer.KindLessThan, lexer.KindLessEqual, lexer.KindGreaterThan, lexer.KindGreaterEqual:
		return isMultiPathScalar(src, doc, expr.Left, hasAlias) && isMultiPathScalar(src, doc, expr.Right, hasAlias)
	default:
		return false
	}
}
