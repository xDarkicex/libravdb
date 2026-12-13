package libravdb

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"math"
	"strings"

	apexjson "github.com/xDarkicex/apexJSON/v2"
	"github.com/xDarkicex/lexer"
	"github.com/xDarkicex/lexer/parser"
	"github.com/xDarkicex/libravdb/internal/catalog"
	"github.com/xDarkicex/libravdb/internal/graph"
	"github.com/xDarkicex/libravdb/internal/optimizer"
	"github.com/xDarkicex/libravdb/internal/util"
)

// ErrCypherMultiPathWorkBudget marks an exhausted candidate budget.
var ErrCypherMultiPathWorkBudget = errors.New("Cypher multi-path MATCH work budget exceeded")

type cypherMatchPropertyScopeKey struct{}

type cypherMultiPathStage struct {
	paths   []cypherMultiPathPlan
	where   parser.NodeRef
	with    []cypherWithProjection
	barrier *parser.WithClause
	match   *cypherMatchOptions
}

type cypherMatchOptions struct {
	optional    bool
	matched     bool
	nullAliases []string
	filters     [][]parser.NodeRef
}

type cypherMatchAlias uint8

const (
	cypherVertexAlias cypherMatchAlias = iota + 1
	cypherEdgeAlias
	cypherScalarAlias
	cypherPathAlias
	cypherEdgeListAlias
)

type cypherWithProjection struct {
	name, source string
	expr         parser.NodeRef
	kind         cypherMatchAlias
}

type cypherMultiPathPlan struct {
	vertices []cypherMultiPathVertex
	edges    []cypherMultiPathEdge
	named    *cypherPathOptions
}

type cypherPathOptions struct {
	alias    string
	shortest bool
}

type cypherMultiPathEdge struct {
	traversal  EdgePlan
	alias      string
	quantified bool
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
	db           *Database
	ctx          context.Context
	src          []byte
	doc          *parser.QueryDoc
	stmt         *parser.SelectStmt
	params       *optimizer.ParameterSet
	legacy       QueryParams
	graph        Graph
	txn          *graph.Txn
	stages       []cypherMultiPathStage
	nodes        []uint64
	records      map[uint64]Record
	wideVertices map[uint64]int
	binding      cypherMatchBinding
	rows         []virtualSQLRow
	vectorName   string
	work         int
	pathColumns  []int
	boundaryRows []virtualSQLRow
	onBinding    func(cypherMatchBinding) error
	edgeVisits   uint64
	rejected     uint64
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
	if tracker := sqlTrackerFromContext(ctx); tracker != nil {
		defer func() {
			tracker.graphExpansions += q.edgeVisits
			tracker.predicateRejections += q.rejected
		}()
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
	if err := q.prepareGraph(collection, epoch); err != nil {
		return nil, err
	}
	if err := q.runPipeline(); err != nil {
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
	result := finishVirtualRows(db, doc, src, &resultStmt, rows, columns, params)
	for _, column := range q.pathColumns {
		result.ColumnTypes[column] = catalog.TypeJSONB
	}
	return result, nil
}

func (q *cypherMultiPathQuery) prepareGraph(collection *Collection, epoch *EpochTx) error {
	if collection == nil || collection.GetGraph() == nil {
		return catalog.ErrMultiPathSourceUnsupported
	}
	q.graph = collection.GetGraph()
	q.vectorName = q.db.vectorColumnName(collection.name)
	txn, err := epoch.GraphTxn(collection.name)
	if err != nil {
		return err
	}
	q.txn = txn
	if len(q.stages) > 1 || q.stages[0].match != nil || q.onBinding != nil ||
		(q.stmt != nil && len(q.stmt.OrderTerms) > 1) {
		q.ctx = context.WithValue(q.ctx, cypherMatchPropertyScopeKey{}, true)
	}
	return q.loadVertices(epoch, collection.name)
}

type cypherMatchPlanBuilder struct {
	db          *Database
	ctx         context.Context
	src         []byte
	doc         *parser.QueryDoc
	stmt        *parser.SelectStmt
	params      *optimizer.ParameterSet
	legacy      QueryParams
	opt         optimizer.Optimizer
	stages      []cypherMultiPathStage
	scope       map[string]cypherMatchAlias
	vertices    []parser.NodeRef
	edges       []parser.NodeRef
	keys        map[string]struct{}
	pathColumns []int
}

func (q *cypherMultiPathQuery) planBuilder() cypherMatchPlanBuilder {
	q.db.mu.RLock()
	cat := q.db.catalog
	q.db.mu.RUnlock()
	return cypherMatchPlanBuilder{
		db: q.db, ctx: q.ctx, src: q.src, doc: q.doc, stmt: q.stmt, params: q.params, legacy: q.legacy,
		opt: *optimizer.NewOptimizer(cat), scope: make(map[string]cypherMatchAlias), keys: make(map[string]struct{}),
	}
}

func (q *cypherMultiPathQuery) plan() (*Collection, error) {
	b := q.planBuilder()
	if n := int(q.stmt.PipeWithCount); n > 0 {
		b.stages = make([]cypherMultiPathStage, 0, 1+2*min(n, 256))
	}
	if q.stmt.FromTable.Kind == parser.NodeKindGraphTable {
		table := q.doc.GraphTables[q.stmt.FromTable.ID]
		if err := b.addClause([]parser.NodeRef{table.MatchPath}, q.stmt.WhereExpr, false); err != nil {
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
			if err := b.addClause([]parser.NodeRef{clause.MatchPath}, clause.MatchWhere, false); err != nil {
				return nil, err
			}
		}
	}
	if err := b.validateReturn(); err != nil {
		return nil, err
	}
	q.stages = b.stages
	q.pathColumns = b.pathColumns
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
	var optional []bool
	if source, ok := any(doc).(interface{ MultiPathMatchOptional(parser.NodeRef) []bool }); ok {
		optional = source.MultiPathMatchOptional(ref)
		if len(optional) != 0 && len(optional) != len(ends) {
			return catalog.ErrMultiPathSourceUnsupported
		}
	}
	return b.addClauses(paths, ends, wheres, optional)
}

func (b *cypherMatchPlanBuilder) addClauses(paths []parser.NodeRef, ends []int, wheres []parser.NodeRef, optional []bool) error {
	if len(paths) == 0 || len(ends) == 0 || len(ends) != len(wheres) || ends[len(ends)-1] != len(paths) {
		return catalog.ErrMultiPathSourceUnsupported
	}
	if len(ends) > 1 && len(b.stages) == 0 {
		if cap(b.stages) < len(ends) {
			b.stages = make([]cypherMultiPathStage, 0, len(ends))
		}
	}
	start := 0
	for i, end := range ends {
		if end <= start || end > len(paths) {
			return catalog.ErrMultiPathSourceUnsupported
		}
		if err := b.addClause(paths[start:end], wheres[i], len(optional) > 0 && optional[i]); err != nil {
			return err
		}
		start = end
	}
	return nil
}

func (b *cypherMatchPlanBuilder) addClause(refs []parser.NodeRef, where parser.NodeRef, optional bool) error {
	stage := cypherMultiPathStage{where: where, paths: make([]cypherMultiPathPlan, 0, len(refs))}
	if optional {
		stage.match = &cypherMatchOptions{optional: true}
	}
	incoming := make(map[string]cypherMatchAlias)
	if len(refs) > 1 {
		for alias, kind := range b.scope {
			incoming[alias] = kind
		}
	}
	// Bound the fixed-length traversal stack independently of the work budget.
	const maxPatternVertices = 256
	for _, ref := range refs {
		if ref.Kind != parser.NodeKindMatchPath || ref.ID < 0 || int(ref.ID) >= len(b.doc.MatchPaths) {
			return catalog.ErrMultiPathSourceUnsupported
		}
		path := &b.doc.MatchPaths[ref.ID]
		vs, es := mergePathElements(b.doc, path)
		if len(vs) != len(es)+1 || len(b.vertices)+len(vs) > maxPatternVertices {
			return catalog.ErrMultiPathSourceUnsupported
		}
		if path.Shortest && len(es) != 1 {
			return fmt.Errorf("%w: shortestPath requires one relationship pattern", catalog.ErrMultiPathSourceUnsupported)
		}
		plan := cypherMultiPathPlan{
			vertices: make([]cypherMultiPathVertex, 0, len(vs)),
			edges:    make([]cypherMultiPathEdge, len(es)),
		}
		pathAlias := strings.ToLower(sourceSpan(b.src, path.PathAlias, path.PathAliasEnd))
		if pathAlias != "" || path.Shortest {
			plan.named = &cypherPathOptions{alias: pathAlias, shortest: path.Shortest}
		}
		for _, ref := range vs {
			v := b.doc.Vertexes[ref.ID]
			vertex := cypherMultiPathVertex{alias: strings.ToLower(sourceSpan(b.src, v.Alias, v.AliasEnd))}
			if vertex.alias != "" {
				if kind := b.scope[vertex.alias]; kind != 0 && kind != cypherVertexAlias {
					return catalog.ErrMultiPathSourceUnsupported
				}
				if optional && b.scope[vertex.alias] == 0 {
					stage.match.nullAliases = append(stage.match.nullAliases, vertex.alias)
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
			if !ok {
				return catalog.ErrMultiPathSourceUnsupported
			}
			quantified := quantifier.HasQuantifier()
			alias := strings.ToLower(sourceSpan(b.src, edge.Alias, edge.AliasEnd))
			minHops := edge.QuantMin
			if cypher, ok := any(edge).(interface{ CypherMinHops() uint16 }); ok {
				minHops = cypher.CypherMinHops()
			} else if quantified && minHops == 0 && edge.QuantMax == parser.QuantUnbounded {
				return fmt.Errorf("%w: unbounded star requires lexer support for Cypher hop bounds", catalog.ErrMultiPathSourceUnsupported)
			}
			if path.Shortest && minHops > 1 {
				return fmt.Errorf("%w: shortestPath requires a lower bound of zero or one", catalog.ErrMultiPathSourceUnsupported)
			}
			if quantified && edge.QuantMax < minHops {
				return fmt.Errorf("%w: invalid hop range", catalog.ErrMultiPathSourceUnsupported)
			}
			if alias != "" {
				kind := cypherEdgeAlias
				if quantified {
					kind = cypherEdgeListAlias
				}
				if previous := b.scope[alias]; previous != 0 && (previous != kind || quantified) {
					return catalog.ErrMultiPathSourceUnsupported
				}
				if optional && b.scope[alias] == 0 {
					stage.match.nullAliases = append(stage.match.nullAliases, alias)
				}
				b.scope[alias] = kind
			}
			plan.edges[i].alias = alias
			plan.edges[i].quantified = quantified
			plan.edges[i].traversal.Min = int(minHops)
		}
		edgePlans, _, err := b.opt.ExtractMatchPath(b.doc, b.src, path, b.params)
		if err != nil {
			return err
		}
		for i, edge := range edgePlans {
			minHops := plan.edges[i].traversal.Min
			plan.edges[i].traversal = graphEdgePlanForTraversal(edge)
			if plan.edges[i].quantified {
				plan.edges[i].traversal.Min, plan.edges[i].traversal.Max = minHops, int(edge.QuantMax)
				if edge.QuantMax == parser.QuantUnbounded {
					plan.edges[i].traversal.Max = math.MaxInt
				}
			}
		}
		if pathAlias != "" {
			if b.scope[pathAlias] != 0 {
				return newSQLError(SQLErrorUndefinedColumn, "42703", fmt.Errorf("path alias %q is already bound", pathAlias))
			}
			b.scope[pathAlias] = cypherPathAlias
			if optional {
				stage.match.nullAliases = append(stage.match.nullAliases, pathAlias)
			}
		}
		stage.paths = append(stage.paths, plan)
		b.vertices, b.edges = append(b.vertices, vs...), append(b.edges, es...)
	}
	if err := b.validateFilter(where, b.scope, "MATCH WHERE"); err != nil {
		return err
	}
	if len(stage.paths) > 1 {
		b.orderClausePaths(&stage, incoming)
	}
	b.stages = append(b.stages, stage)
	return nil
}

func (b *cypherMatchPlanBuilder) addWith(clause *parser.WithClause) error {
	stage := cypherMultiPathStage{where: clause.Where, with: make([]cypherWithProjection, 0, len(clause.Projections))}
	if clause.Distinct || len(clause.OrderTerms) > 0 || clause.Skip.Kind != parser.NodeKindUnknown || clause.Limit.Kind != parser.NodeKindUnknown {
		stage.barrier = clause
	}
	scope := make(map[string]cypherMatchAlias, len(clause.Projections))
	for _, projection := range clause.Projections {
		if projection.Expr.Kind == parser.NodeKindAggregateExpr {
			aggregate := b.doc.AggregateExprs[projection.Expr.ID]
			if aggregate.Distinct || aggregate.HasWindow || aggregate.OrderedSet {
				return catalog.ErrMultiPathSourceUnsupported
			}
			switch aggregate.Func {
			case parser.AggCount, parser.AggSum, parser.AggAvg, parser.AggMin, parser.AggMax:
			default:
				return catalog.ErrMultiPathSourceUnsupported
			}
			if aggregate.Expr.Kind != parser.NodeKindUnknown {
				if err := b.validateScalar(aggregate.Expr, "WITH aggregate"); err != nil {
					return err
				}
			}
			stage.barrier = clause
		} else if err := b.validateScalar(projection.Expr, "WITH"); err != nil {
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
	for _, term := range clause.OrderTerms {
		if err := b.validateScalar(term.Expr, "WITH ORDER BY"); err != nil {
			return err
		}
	}
	for _, ref := range []parser.NodeRef{clause.Skip, clause.Limit} {
		if ref.Kind != parser.NodeKindUnknown {
			if err := b.validateScalar(ref, "WITH pagination"); err != nil {
				return err
			}
		}
	}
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
		if projection.Expr.Kind == parser.NodeKindIdentifier {
			id := b.doc.Identifiers[projection.Expr.ID]
			if id.QualStart == id.QualEnd {
				kind := b.scope[strings.ToLower(sourceSpan(b.src, id.Start, id.End))]
				if kind == cypherPathAlias || kind == cypherEdgeListAlias {
					b.pathColumns = append(b.pathColumns, int(i))
				}
			}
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
		width := 80 + len(record.Vector)*4 + util.EstimateMetadataSize(record.Metadata)
		if width > cypherNarrowVertexBytes {
			if q.wideVertices == nil {
				q.wideVertices = make(map[uint64]int)
			}
			q.wideVertices[node] = width - cypherNarrowVertexBytes
		}
	}
	return nil
}

func (q *cypherMultiPathQuery) charge() error {
	return q.chargeWork(1)
}

func (q *cypherMultiPathQuery) chargeWork(units int) error {
	if err := q.ctx.Err(); err != nil {
		return err
	}
	if units > q.work {
		return ErrCypherMultiPathWorkBudget
	}
	q.work -= units
	return nil
}

const cypherNarrowVertexBytes = 128

func (q *cypherMultiPathQuery) reserveBinding() error {
	// Charge buffered row width in addition to traversal work. Estimate the
	// owned maps and path slices before making a row snapshot.
	bytes := 64 + len(q.binding.vertices)*cypherNarrowVertexBytes
	if len(q.wideVertices) != 0 {
		for _, node := range q.binding.nodes {
			bytes += q.wideVertices[node]
		}
	}
	for alias, edge := range q.binding.edges {
		bytes += 96 + len(alias) + util.EstimateMetadataSize(edge.properties)
	}
	for alias, value := range q.binding.base.Values {
		bytes += 40 + len(alias)
		switch v := value.(type) {
		case GraphPath:
			bytes += len(v.Nodes)*20 + len(v.EdgeTypes)*16
		case []map[string]interface{}:
			for _, fields := range v {
				bytes += 48 + util.EstimateMetadataSize(fields)
			}
		default:
			bytes += int(util.EstimateMetadataValueSize(value))
		}
	}
	return q.chargeWork((bytes + 255) / 256)
}

func (q *cypherMultiPathQuery) runStage(i int) error {
	stage := &q.stages[i]
	if stage.barrier != nil {
		if err := q.reserveBinding(); err != nil {
			return err
		}
		q.boundaryRows = append(q.boundaryRows, q.db.cypherBindingRow(q.binding, q.vectorName))
		return nil
	}
	if stage.with == nil {
		// Each input binding starts a new clause with fresh relationship uniqueness.
		used := make(map[cypherRelationshipID]struct{})
		match := stage.match
		if match == nil || !match.optional {
			return q.matchPath(i, 0, used)
		}
		match.matched = false
		if err := q.matchPath(i, 0, used); err != nil || match.matched {
			return err
		}
		previous := q.binding.base.Values
		q.binding.base.Values = maps.Clone(previous)
		if q.binding.base.Values == nil {
			q.binding.base.Values = make(map[string]interface{}, len(match.nullAliases))
		}
		for _, alias := range match.nullAliases {
			q.binding.base.Values[alias] = nil
		}
		defer func() { q.binding.base.Values = previous }()
		return q.advanceStage(i)
	}
	next := cypherMatchBinding{
		nodes: make(map[string]uint64), vertices: make(map[string]Record), edges: make(map[string]cypherEdgeBinding),
	}
	var row virtualSQLRow
	var rowBuilt bool
	for _, projection := range stage.with {
		switch projection.kind {
		case cypherVertexAlias:
			if q.nullAlias(projection.source) {
				next.setCypherValue(projection.name, nil)
				continue
			}
			next.nodes[projection.name] = q.binding.nodes[projection.source]
			next.vertices[projection.name] = q.binding.vertices[projection.source]
		case cypherEdgeAlias:
			if q.nullAlias(projection.source) {
				next.setCypherValue(projection.name, nil)
				continue
			}
			next.edges[projection.name] = q.binding.edges[projection.source]
		case cypherPathAlias, cypherEdgeListAlias:
			next.setCypherValue(projection.name, q.binding.base.Values[projection.source])
		case cypherScalarAlias:
			if !rowBuilt {
				row = q.db.cypherBindingRow(q.binding, q.vectorName)
				rowBuilt = true
			}
			if next.base.Values == nil {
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
	if where.Kind != parser.NodeKindUnknown {
		row := q.db.cypherBindingRow(q.binding, q.vectorName)
		matches, err := q.db.evalVirtualExpr(q.ctx, q.src, q.doc, where, row, q.params, q.legacy)
		if err != nil || !matches {
			q.rejected++
			return err
		}
		if last && q.onBinding == nil {
			if err := q.reserveBinding(); err != nil {
				return err
			}
			if match := q.stages[i].match; match != nil {
				match.matched = true
			}
			q.rows = append(q.rows, row)
			return nil
		}
	}
	if match := q.stages[i].match; match != nil {
		match.matched = true
	}
	return q.advanceStage(i)
}

func (q *cypherMultiPathQuery) advanceStage(i int) error {
	if i+1 == len(q.stages) {
		if err := q.reserveBinding(); err != nil {
			return err
		}
		if q.onBinding != nil {
			return q.onBinding(q.binding)
		}
		q.rows = append(q.rows, q.db.cypherBindingRow(q.binding, q.vectorName))
		return nil
	}
	if err := q.charge(); err != nil {
		return err
	}
	return q.runStage(i + 1)
}

func (q *cypherMultiPathQuery) nullAlias(alias string) bool {
	if q.binding.base.Values == nil {
		return false
	}
	value, found := q.binding.base.Values[alias]
	return found && value == nil
}

func (q *cypherMultiPathQuery) matchPath(stageIndex, pathIndex int, used map[cypherRelationshipID]struct{}) error {
	stage := &q.stages[stageIndex]
	if pathIndex > 0 && stage.match != nil && len(stage.match.filters) != 0 && len(stage.match.filters[pathIndex-1]) != 0 {
		row := q.db.cypherBindingRow(q.binding, q.vectorName)
		for _, filter := range stage.match.filters[pathIndex-1] {
			matches, err := q.db.evalVirtualExpr(q.ctx, q.src, q.doc, filter, row, q.params, q.legacy)
			if err != nil || !matches {
				q.rejected++
				return err
			}
		}
	}
	if pathIndex == len(stage.paths) {
		return q.finishStage(stageIndex)
	}
	path := &stage.paths[pathIndex]
	if path.named != nil && path.named.shortest {
		return q.matchShortestPath(stageIndex, pathIndex, used)
	}
	var trail *cypherPathTrace
	if path.named != nil && path.named.alias != "" {
		trail = &cypherPathTrace{}
	}
	if node, ok := q.binding.nodes[path.vertices[0].alias]; ok {
		return q.visitVertex(stageIndex, pathIndex, 0, node, used, trail)
	}
	for _, node := range q.nodes {
		if err := q.visitVertex(stageIndex, pathIndex, 0, node, used, trail); err != nil {
			return err
		}
	}
	return nil
}

func (q *cypherMultiPathQuery) visitVertex(stageIndex, pathIndex, position int, node uint64, used map[cypherRelationshipID]struct{}, trail *cypherPathTrace) error {
	if err := q.charge(); err != nil {
		return err
	}
	path := &q.stages[stageIndex].paths[pathIndex]
	vertex := path.vertices[position]
	record, exists := q.records[node]
	if !exists || q.nullAlias(vertex.alias) || !graphLabelsMatch(q.graph, node, vertex.labels) || !mergeRecordMatches(&record, vertex.properties) {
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
		if trail == nil {
			return q.matchPath(stageIndex, pathIndex+1, used)
		}
		if position == 0 {
			trail.start = node
		}
		return q.emitNamedPath(stageIndex, pathIndex, used, trail)
	}
	if position == 0 && trail != nil {
		trail.start = node
	}
	if path.edges[position].quantified {
		return q.visitQuantifiedEdge(stageIndex, pathIndex, position, node, used, trail)
	}
	band := path.edges[position].traversal
	if band.Dir >= 0 {
		views, err := q.txn.NeighborsOverlayWithProperties(node)
		if err != nil {
			return err
		}
		if err := q.visitRelationships(stageIndex, pathIndex, position, node, views, false, used, trail); err != nil {
			return err
		}
	}
	if band.Dir <= 0 {
		views, err := q.txn.InboundNeighborsOverlayWithProperties(node)
		if err != nil {
			return err
		}
		return q.visitRelationships(stageIndex, pathIndex, position, node, views, true, used, trail)
	}
	return nil
}

func (q *cypherMultiPathQuery) visitRelationships(stageIndex, pathIndex, position int, node uint64, views []graph.EdgeView, inbound bool, used map[cypherRelationshipID]struct{}, trail *cypherPathTrace) error {
	edge := &q.stages[stageIndex].paths[pathIndex].edges[position]
	band, alias := edge.traversal, edge.alias
	if q.nullAlias(alias) {
		return nil
	}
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
		q.edgeVisits++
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
		if trail != nil {
			trail.hops = append(trail.hops, cypherPathHop{target: target, kind: kind, weight: view.Edge.Weight})
		}
		err := q.visitVertex(stageIndex, pathIndex, position+1, target, used, trail)
		if trail != nil {
			trail.hops = trail.hops[:len(trail.hops)-1]
		}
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
