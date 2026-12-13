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

// ErrCypherMultiPathWorkBudget marks an exhausted candidate budget.
var ErrCypherMultiPathWorkBudget = errors.New("Cypher multi-path MATCH work budget exceeded")

type cypherMatchPropertyScopeKey struct{}

type cypherMultiPathStage struct {
	paths []cypherMultiPathPlan
	where parser.NodeRef
	with  []cypherWithProjection
}

type cypherMatchAlias uint8

const (
	cypherVertexAlias cypherMatchAlias = iota + 1
	cypherEdgeAlias
	cypherScalarAlias
)

type cypherWithProjection struct {
	name, source string
	expr         parser.NodeRef
	kind         cypherMatchAlias
}

type cypherMultiPathPlan struct {
	vertices []cypherMultiPathVertex
	edges    []cypherMultiPathEdge
}

type cypherMultiPathEdge struct {
	traversal EdgePlan
	alias     string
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
	stages     []cypherMultiPathStage
	nodes      []uint64
	records    map[uint64]Record
	binding    cypherMatchBinding
	rows       []virtualSQLRow
	vectorName string
	work       int
}

type cypherMultiPathSource interface {
	MultiPathMatchSource(parser.NodeRef) ([]parser.NodeRef, []int)
}

type cypherMatchClauseSource interface {
	MultiPathMatchClauses(parser.NodeRef) ([]parser.NodeRef, []int, []parser.NodeRef)
	MultiPathMatchAfterWith(int32) parser.NodeRef
}

func lexerSupportsCypherMultiPath() bool {
	_, ok := any(&parser.QueryDoc{}).(cypherMultiPathSource)
	return ok
}

func (db *Database) executeCypherMultiPath(ctx context.Context, src []byte, doc *parser.QueryDoc, params *optimizer.ParameterSet, legacy QueryParams) (*SearchResults, error) {
	_, pinnedSnapshot := querySnapshotLSN(ctx)
	if doc.Explain || pinnedSnapshot || len(doc.SelectStmts) != 1 {
		return nil, catalog.ErrMultiPathSourceUnsupported
	}
	stmt := &doc.SelectStmts[0]
	q := cypherMultiPathQuery{
		db: db, ctx: ctx, src: src, doc: doc, stmt: stmt, params: params, legacy: legacy,
		work:    db.config.cypherMultiPathWork,
		binding: cypherMatchBinding{nodes: make(map[string]uint64), vertices: make(map[string]Record), edges: make(map[string]cypherEdgeBinding)},
	}
	collection, err := q.plan()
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
	if len(q.stages) > 1 {
		q.ctx = context.WithValue(q.ctx, cypherMatchPropertyScopeKey{}, true)
	}
	if err := q.runStage(0); err != nil {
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

type cypherMatchPlanBuilder struct {
	db       *Database
	ctx      context.Context
	src      []byte
	doc      *parser.QueryDoc
	stmt     *parser.SelectStmt
	params   *optimizer.ParameterSet
	legacy   QueryParams
	opt      optimizer.Optimizer
	stages   []cypherMultiPathStage
	scope    map[string]cypherMatchAlias
	vertices []parser.NodeRef
	edges    []parser.NodeRef
	keys     map[string]struct{}
}

func (q *cypherMultiPathQuery) plan() (*Collection, error) {
	q.db.mu.RLock()
	cat := q.db.catalog
	q.db.mu.RUnlock()
	b := cypherMatchPlanBuilder{
		db: q.db, ctx: q.ctx, src: q.src, doc: q.doc, stmt: q.stmt, params: q.params, legacy: q.legacy,
		opt: *optimizer.NewOptimizer(cat), scope: make(map[string]cypherMatchAlias), keys: make(map[string]struct{}),
	}
	if q.stmt.FromTable.Kind == parser.NodeKindGraphTable {
		table := q.doc.GraphTables[q.stmt.FromTable.ID]
		if err := b.addClause([]parser.NodeRef{table.MatchPath}, q.stmt.WhereExpr); err != nil {
			return nil, err
		}
	} else if err := b.addGroup(q.stmt.FromTable, q.stmt.WhereExpr); err != nil {
		return nil, err
	}

	source, _ := any(q.doc).(cypherMatchClauseSource)
	for i := int32(0); i < q.stmt.PipeWithCount; i++ {
		// Bound the pipeline stack even when several WITH clauses have no MATCH.
		if len(b.stages) >= 256 || source == nil {
			return nil, catalog.ErrMultiPathSourceUnsupported
		}
		clauseID := q.stmt.PipeWithStart + i
		clause := &q.doc.WithClauses[clauseID]
		if err := b.addWith(clause); err != nil {
			return nil, err
		}
		if ref := source.MultiPathMatchAfterWith(clauseID); ref.Kind != parser.NodeKindUnknown {
			if err := b.addGroup(ref, parser.NodeRef{}); err != nil {
				return nil, err
			}
		} else if clause.MatchPath.Kind == parser.NodeKindMatchPath {
			if err := b.addClause([]parser.NodeRef{clause.MatchPath}, clause.MatchWhere); err != nil {
				return nil, err
			}
		}
	}
	if err := b.validateReturn(); err != nil {
		return nil, err
	}
	q.stages = b.stages
	return q.db.cypherMatchCollectionForElements(q.doc, q.src, b.vertices, b.edges, b.keys)
}

func (b *cypherMatchPlanBuilder) addGroup(ref parser.NodeRef, finalWhere parser.NodeRef) error {
	doc := b.doc
	var paths, wheres []parser.NodeRef
	var ends []int
	if source, ok := any(doc).(cypherMatchClauseSource); ok {
		paths, ends, wheres = source.MultiPathMatchClauses(ref)
	} else if source, ok := any(doc).(cypherMultiPathSource); ok {
		paths, ends = source.MultiPathMatchSource(ref)
		if len(ends) != 1 {
			return catalog.ErrMultiPathSourceUnsupported
		}
		wheres = []parser.NodeRef{finalWhere}
	}
	if len(paths) < 2 || len(ends) == 0 || len(ends) != len(wheres) || ends[len(ends)-1] != len(paths) {
		return catalog.ErrMultiPathSourceUnsupported
	}
	start := 0
	for i, end := range ends {
		if end <= start || end > len(paths) {
			return catalog.ErrMultiPathSourceUnsupported
		}
		if err := b.addClause(paths[start:end], wheres[i]); err != nil {
			return err
		}
		start = end
	}
	return nil
}

func (b *cypherMatchPlanBuilder) addClause(refs []parser.NodeRef, where parser.NodeRef) error {
	stage := cypherMultiPathStage{where: where, paths: make([]cypherMultiPathPlan, 0, len(refs))}
	// Bound the fixed-length traversal stack independently of the work budget.
	const maxPatternVertices = 256
	for _, ref := range refs {
		if ref.Kind != parser.NodeKindMatchPath || ref.ID < 0 || int(ref.ID) >= len(b.doc.MatchPaths) {
			return catalog.ErrMultiPathSourceUnsupported
		}
		path := &b.doc.MatchPaths[ref.ID]
		if path.Shortest || path.PathAliasEnd > path.PathAlias {
			return catalog.ErrMultiPathSourceUnsupported
		}
		vs, es := mergePathElements(b.doc, path)
		if len(vs) != len(es)+1 || len(b.vertices)+len(vs) > maxPatternVertices {
			return catalog.ErrMultiPathSourceUnsupported
		}
		plan := cypherMultiPathPlan{
			vertices: make([]cypherMultiPathVertex, 0, len(vs)),
			edges:    make([]cypherMultiPathEdge, len(es)),
		}
		for _, ref := range vs {
			v := b.doc.Vertexes[ref.ID]
			vertex := cypherMultiPathVertex{alias: strings.ToLower(sourceSpan(b.src, v.Alias, v.AliasEnd))}
			if vertex.alias != "" {
				if kind := b.scope[vertex.alias]; kind != 0 && kind != cypherVertexAlias {
					return catalog.ErrMultiPathSourceUnsupported
				}
				b.scope[vertex.alias] = cypherVertexAlias
			}
			if v.LabelsCount > 0 {
				for _, label := range b.doc.VertexLabels[v.LabelsStart : v.LabelsStart+v.LabelsCount] {
					vertex.labels = append(vertex.labels, sourceSpan(b.src, label.Start, label.End))
				}
			} else if v.LabelEnd > v.LabelStart {
				vertex.labels = []string{sourceSpan(b.src, v.LabelStart, v.LabelEnd)}
			}
			if v.Predicate.Kind != parser.NodeKindUnknown {
				if !isMultiPathFilter(b.src, b.doc, v.Predicate, nil, 0) {
					return catalog.ErrMultiPathSourceUnsupported
				}
				properties, err := b.db.mergePropertyMap(b.ctx, b.src, b.doc, v.Predicate, b.params, b.legacy)
				if err != nil {
					return fmt.Errorf("%w: %v", catalog.ErrMultiPathSourceUnsupported, err)
				}
				vertex.properties = properties
				for key := range properties {
					b.keys[key] = struct{}{}
				}
			}
			plan.vertices = append(plan.vertices, vertex)
		}
		for i, ref := range es {
			edge := &b.doc.Edges[ref.ID]
			quantifier, ok := any(edge).(interface{ HasQuantifier() bool })
			if !ok || quantifier.HasQuantifier() {
				return catalog.ErrMultiPathSourceUnsupported
			}
			alias := strings.ToLower(sourceSpan(b.src, edge.Alias, edge.AliasEnd))
			if alias != "" {
				if kind := b.scope[alias]; kind != 0 && kind != cypherEdgeAlias {
					return catalog.ErrMultiPathSourceUnsupported
				}
				b.scope[alias] = cypherEdgeAlias
			}
			plan.edges[i].alias = alias
		}
		edgePlans, _, err := b.opt.ExtractMatchPath(b.doc, b.src, path, b.params)
		if err != nil {
			return err
		}
		for i, edge := range edgePlans {
			plan.edges[i].traversal = graphEdgePlanForTraversal(edge)
		}
		stage.paths = append(stage.paths, plan)
		b.vertices, b.edges = append(b.vertices, vs...), append(b.edges, es...)
	}
	if err := b.validateFilter(where, b.scope, "MATCH WHERE"); err != nil {
		return err
	}
	b.stages = append(b.stages, stage)
	return nil
}

func (b *cypherMatchPlanBuilder) addWith(clause *parser.WithClause) error {
	if clause.Distinct || len(clause.OrderTerms) > 0 || clause.Skip.Kind != parser.NodeKindUnknown || clause.Limit.Kind != parser.NodeKindUnknown {
		return catalog.ErrMultiPathSourceUnsupported
	}
	stage := cypherMultiPathStage{where: clause.Where, with: make([]cypherWithProjection, 0, len(clause.Projections))}
	scope := make(map[string]cypherMatchAlias, len(clause.Projections))
	for _, projection := range clause.Projections {
		if err := b.validateScalar(projection.Expr, "WITH"); err != nil {
			return err
		}
		name := strings.ToLower(cypherProjectionName(b.src, b.doc, projection))
		if _, duplicate := scope[name]; duplicate {
			return catalog.ErrMultiPathSourceUnsupported
		}
		projected := cypherWithProjection{name: name, expr: projection.Expr, kind: cypherScalarAlias}
		if projection.Expr.Kind == parser.NodeKindIdentifier {
			id := b.doc.Identifiers[projection.Expr.ID]
			if id.QualEnd == id.QualStart {
				projected.source = strings.ToLower(sourceSpan(b.src, id.Start, id.End))
				if kind := b.scope[projected.source]; kind != 0 {
					projected.kind = kind
				}
			}
		}
		scope[name] = projected.kind
		stage.with = append(stage.with, projected)
	}
	if err := b.validateFilter(stage.where, scope, "WITH WHERE"); err != nil {
		return err
	}
	b.scope = scope
	b.stages = append(b.stages, stage)
	return nil
}

func (b *cypherMatchPlanBuilder) validateScalar(ref parser.NodeRef, clause string) error {
	if !isMultiPathScalar(b.src, b.doc, ref, nil) {
		return catalog.ErrMultiPathSourceUnsupported
	}
	var missing string
	if !isMultiPathScalar(b.src, b.doc, ref, matchAliasLookup(b.scope, &missing)) {
		return newSQLError(SQLErrorUndefinedColumn, "42703", fmt.Errorf("bind error: %s alias %q is not in scope", clause, missing))
	}
	return nil
}

func (b *cypherMatchPlanBuilder) validateFilter(ref parser.NodeRef, scope map[string]cypherMatchAlias, clause string) error {
	if ref.Kind == parser.NodeKindUnknown {
		return nil
	}
	if !isMultiPathFilter(b.src, b.doc, ref, nil, 0) {
		return catalog.ErrMultiPathSourceUnsupported
	}
	var missing string
	if !isMultiPathFilter(b.src, b.doc, ref, matchAliasLookup(scope, &missing), 0) {
		return newSQLError(SQLErrorUndefinedColumn, "42703", fmt.Errorf("bind error: %s alias %q is not in scope", clause, missing))
	}
	return nil
}

func matchAliasLookup(scope map[string]cypherMatchAlias, missing *string) func(string) bool {
	return func(alias string) bool {
		if scope[strings.ToLower(alias)] != 0 {
			return true
		}
		*missing = alias
		return false
	}
}

func (b *cypherMatchPlanBuilder) validateReturn() error {
	names := make(map[string]struct{}, b.stmt.ProjectionsCount)
	for i := int32(0); i < b.stmt.ProjectionsCount; i++ {
		projection := b.doc.Projections[b.stmt.ProjectionsStart+i]
		if err := b.validateScalar(projection.Expr, "RETURN"); err != nil {
			return err
		}
		names[strings.ToLower(cypherProjectionName(b.src, b.doc, projection))] = struct{}{}
	}
	for _, term := range b.stmt.OrderTerms {
		if term.Expr.Kind != parser.NodeKindIdentifier {
			return catalog.ErrMultiPathSourceUnsupported
		}
		id := b.doc.Identifiers[term.Expr.ID]
		if _, projected := names[strings.ToLower(sourceSpan(b.src, id.Start, id.End))]; !projected || id.QualEnd > id.QualStart {
			return catalog.ErrMultiPathSourceUnsupported
		}
	}
	return nil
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
		return ErrCypherMultiPathWorkBudget
	}
	q.work--
	return nil
}

func (q *cypherMultiPathQuery) runStage(i int) error {
	stage := &q.stages[i]
	if stage.with == nil {
		// Each input binding starts a new clause with fresh relationship uniqueness.
		used := make(map[cypherRelationshipID]struct{})
		return q.matchPath(i, 0, used)
	}
	next := cypherMatchBinding{
		nodes: make(map[string]uint64), vertices: make(map[string]Record), edges: make(map[string]cypherEdgeBinding),
	}
	var row virtualSQLRow
	for _, projection := range stage.with {
		switch projection.kind {
		case cypherVertexAlias:
			next.nodes[projection.name] = q.binding.nodes[projection.source]
			next.vertices[projection.name] = q.binding.vertices[projection.source]
		case cypherEdgeAlias:
			next.edges[projection.name] = q.binding.edges[projection.source]
		case cypherScalarAlias:
			if next.base.Values == nil {
				row = q.db.cypherBindingRow(q.binding, q.vectorName)
				next.base.Values = make(map[string]interface{})
			}
			value, _, err := q.db.virtualExprValue(q.ctx, q.src, q.doc, projection.expr, row, q.params, q.legacy)
			if err != nil {
				return err
			}
			next.base.Values[projection.name] = value
		}
	}
	previous := q.binding
	q.binding = next
	defer func() { q.binding = previous }()
	return q.finishStage(i)
}

func (q *cypherMultiPathQuery) finishStage(i int) error {
	where := q.stages[i].where
	last := i+1 == len(q.stages)
	if last || where.Kind != parser.NodeKindUnknown {
		row := q.db.cypherBindingRow(q.binding, q.vectorName)
		if where.Kind != parser.NodeKindUnknown {
			matches, err := q.db.evalVirtualExpr(q.ctx, q.src, q.doc, where, row, q.params, q.legacy)
			if err != nil || !matches {
				return err
			}
		}
		if last {
			q.rows = append(q.rows, row)
			return nil
		}
	}
	if err := q.charge(); err != nil {
		return err
	}
	return q.runStage(i + 1)
}

func (q *cypherMultiPathQuery) matchPath(stageIndex, pathIndex int, used map[cypherRelationshipID]struct{}) error {
	stage := &q.stages[stageIndex]
	if pathIndex == len(stage.paths) {
		return q.finishStage(stageIndex)
	}
	if node, ok := q.binding.nodes[stage.paths[pathIndex].vertices[0].alias]; ok {
		return q.visitVertex(stageIndex, pathIndex, 0, node, used)
	}
	for _, node := range q.nodes {
		if err := q.visitVertex(stageIndex, pathIndex, 0, node, used); err != nil {
			return err
		}
	}
	return nil
}

func (q *cypherMultiPathQuery) visitVertex(stageIndex, pathIndex, position int, node uint64, used map[cypherRelationshipID]struct{}) error {
	if err := q.charge(); err != nil {
		return err
	}
	path := &q.stages[stageIndex].paths[pathIndex]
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
		return q.matchPath(stageIndex, pathIndex+1, used)
	}
	band := path.edges[position].traversal
	if band.Dir >= 0 {
		views, err := q.txn.NeighborsOverlayWithProperties(node)
		if err != nil {
			return err
		}
		if err := q.visitRelationships(stageIndex, pathIndex, position, node, views, false, used); err != nil {
			return err
		}
	}
	if band.Dir <= 0 {
		views, err := q.txn.InboundNeighborsOverlayWithProperties(node)
		if err != nil {
			return err
		}
		return q.visitRelationships(stageIndex, pathIndex, position, node, views, true, used)
	}
	return nil
}

func (q *cypherMultiPathQuery) visitRelationships(stageIndex, pathIndex, position int, node uint64, views []graph.EdgeView, inbound bool, used map[cypherRelationshipID]struct{}) error {
	edge := &q.stages[stageIndex].paths[pathIndex].edges[position]
	band, alias := edge.traversal, edge.alias
	binding, bound := q.binding.edges[alias]
	if bound {
		if _, exists := used[cypherRelationshipID{from: binding.from, to: binding.target, kind: binding.kind}]; exists {
			return nil
		}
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
		if _, exists := used[id]; exists {
			continue
		}
		if bound && (binding.from != from || binding.target != to || binding.kind != kind) {
			continue
		}
		bind := alias != "" && !bound
		if bind {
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
		used[id] = struct{}{}
		err := q.visitVertex(stageIndex, pathIndex, position+1, target, used)
		delete(used, id)
		if bind {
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
