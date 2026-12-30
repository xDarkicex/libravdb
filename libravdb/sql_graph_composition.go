package libravdb

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"math"
	"slices"
	"strings"
	"time"

	"github.com/xDarkicex/lexer"
	"github.com/xDarkicex/lexer/parser"
	"github.com/xDarkicex/libravdb/internal/catalog"
	"github.com/xDarkicex/libravdb/internal/optimizer"
)

type graphSubquerySource interface {
	GraphSubquery(parser.NodeRef) (string, parser.NodeRef)
}

func graphSubquery(doc *parser.QueryDoc, ref parser.NodeRef) (string, parser.NodeRef) {
	if source, ok := any(doc).(graphSubquerySource); ok {
		return source.GraphSubquery(ref)
	}
	return "", parser.NodeRef{}
}

// The physical graph aggregate pushes source predicates down before the
// destination is bound. A qualified equality across bindings must instead
// run on the expanded rows, before GROUP BY counts their multiplicities.
func groupedGraphEquality(src []byte, doc *parser.QueryDoc, stmt *parser.SelectStmt) bool {
	if len(stmt.GroupBy) == 0 || stmt.FromTable.Kind != parser.NodeKindTableExpr ||
		len(stmt.Joins) != 1 || stmt.Joins[0].MatchPath.Kind != parser.NodeKindMatchPath ||
		stmt.WhereExpr.Kind != parser.NodeKindBinaryExpr {
		return false
	}
	expr := doc.BinaryExprs[stmt.WhereExpr.ID]
	if lexer.Kind(expr.Operator) != lexer.KindEquals || expr.Left.Kind != parser.NodeKindIdentifier || expr.Right.Kind != parser.NodeKindIdentifier {
		return false
	}
	left, right := doc.Identifiers[expr.Left.ID], doc.Identifiers[expr.Right.ID]
	return left.QualEnd > left.QualStart && right.QualEnd > right.QualStart &&
		!strings.EqualFold(sourceSpan(src, left.QualStart, left.QualEnd), sourceSpan(src, right.QualStart, right.QualEnd))
}

// Single-path joins can use the binding evaluator without enabling grouped Cypher.
func bindingJoin(src []byte, doc *parser.QueryDoc, stmt *parser.SelectStmt) bool {
	if groupedGraphEquality(src, doc, stmt) {
		return true
	}
	if stmt.FromTable.Kind != parser.NodeKindTableExpr || len(stmt.Joins) == 0 {
		return false
	}
	// Pure SQL CTEs can compare independently pinned snapshots. Graph
	// expansions always share the mixed reader's single epoch.
	if stmt.CTEsCount > 0 {
		for _, join := range stmt.Joins {
			if join.MatchPath.Kind == parser.NodeKindMatchPath {
				return hasBoundScore(doc, stmt)
			}
		}
		return false
	}
	return hasBoundScore(doc, stmt)
}

func hasBoundScore(doc *parser.QueryDoc, stmt *parser.SelectStmt) bool {
	for _, p := range doc.Projections[stmt.ProjectionsStart : stmt.ProjectionsStart+stmt.ProjectionsCount] {
		if containsVectorScore(doc, p.Expr, true) {
			return true
		}
	}
	return orderByBoundScore(doc, stmt) || containsVectorScore(doc, stmt.OrderBy, true) || containsVectorScore(doc, stmt.WhereExpr, true)
}

func isMixedGraphRead(doc *parser.QueryDoc, stmt *parser.SelectStmt) bool {
	if stmt.FromTable.Kind == parser.NodeKindMatchPattern && stmt.CTEsCount > 0 {
		return true
	}
	if source, ok := any(doc).(interface{ NativeMatchSnapshot(int32) parser.NodeRef }); ok {
		if source.NativeMatchSnapshot(stmt.ID).Kind != parser.NodeKindUnknown {
			return true
		}
	}
	for _, selectStmt := range doc.SelectStmts {
		if selectStmt.FromTable.Kind == parser.NodeKindGraphTable {
			table := doc.GraphTables[selectStmt.FromTable.ID]
			if sqlGraphMatchGroup(table).Kind != parser.NodeKindUnknown {
				return true
			}
		}
		for _, join := range selectStmt.Joins {
			if sqlGraphMatchGroup(join).Kind != parser.NodeKindUnknown {
				return true
			}
		}
	}
	for i := range doc.SubqueryExprs {
		if mode, _ := graphSubquery(doc, parser.NodeRef{Kind: parser.NodeKindSubqueryExpr, ID: int32(i)}); mode != "" {
			return true
		}
	}
	return false
}

type mixedGraphContextKey struct{}
type mixedExplainSnapshotKey struct{}

// A mixed read has one epoch and one work counter. Graph blocks borrow that
// epoch's graph view and can reuse their lowered traversal for every input row.
type mixedGraphRead struct {
	historyPlans graphHistoryPlans
	epoch        *EpochTx
	work         int
	plans        map[int32]*cypherMultiPathQuery
	explain      *[]SQLExplainStage
	stageTotals  map[int32][]SQLExplainStage
	stageOrder   []int32
	sourceRows   uint64
	blockDepth   int
}

func mixedGraphReadFrom(ctx context.Context) *mixedGraphRead {
	if ctx == nil {
		return nil
	}
	session, _ := ctx.Value(mixedGraphContextKey{}).(*mixedGraphRead)
	return session
}

func (r *mixedGraphRead) charge(ctx context.Context, work int) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if work > r.work {
		return ErrCypherMultiPathWorkBudget
	}
	r.work -= work
	return nil
}

func (db *Database) executeMixedGraphRead(ctx context.Context, src []byte, doc *parser.QueryDoc, stmt *parser.SelectStmt, params *optimizer.ParameterSet, legacy QueryParams, config *SessionConfig) (*SearchResults, error) {
	return db.executeMixedWithBudget(ctx, src, doc, stmt, params, legacy, config, nil, nil)
}

func (db *Database) executeMixedWithBudget(ctx context.Context, src []byte, doc *parser.QueryDoc, stmt *parser.SelectStmt, params *optimizer.ParameterSet, legacy QueryParams, config *SessionConfig, remaining *int, historyPlans graphHistoryPlans) (*SearchResults, error) {
	work := db.config.cypherMultiPathWork
	if work <= 0 {
		if isMixedGraphRead(doc, stmt) || !bindingJoin(src, doc, stmt) {
			return nil, catalog.ErrMultiPathSourceUnsupported
		}
		// As with single-path table MATCH, grouped syntax remains opt-in.
		work = math.MaxInt
	}
	if len(doc.Nodes) == 0 || doc.Nodes[len(doc.Nodes)-1] != (parser.NodeRef{Kind: parser.NodeKindSelectStmt, ID: stmt.ID}) ||
		len(doc.MergeStmts) != 0 || len(doc.DeleteStmts) != 0 || len(doc.UpdateStmts) != 0 || len(doc.InsertStmts) != 0 {
		return nil, fmt.Errorf("unsupported mixed graph statement")
	}
	epoch, closeRead, err := db.mixedReadEpoch(ctx, src, doc, params)
	if err != nil {
		return nil, err
	}
	defer closeRead()
	if lsn := epoch.SnapshotLSN(); lsn != 0 {
		ctx = context.WithValue(ctx, querySnapshotLSNKey{}, lsn)
	}
	ctx, jsonRuntime := withSQLJSONRuntime(epoch.Context(ctx))
	defer jsonRuntime.Free()
	runtime := &mixedGraphRead{historyPlans: historyPlans, epoch: epoch, work: work, plans: make(map[int32]*cypherMultiPathQuery)}
	if remaining != nil {
		runtime.work = *remaining
		defer func() { *remaining = runtime.work }()
	}
	if explain, ok := ctx.Value(cypherExplainStagesKey{}).(*[]SQLExplainStage); ok {
		runtime.explain = explain
		runtime.stageTotals = make(map[int32][]SQLExplainStage)
		defer func() {
			stages := []SQLExplainStage{{Strategy: "relational_scan", OutputRows: runtime.sourceRows}}
			for _, id := range runtime.stageOrder {
				stages = append(stages, SQLExplainStage{Strategy: "graph_pipeline", Children: runtime.stageTotals[id]})
			}
			*explain = stages
		}()
	}
	if snapshot, ok := ctx.Value(mixedExplainSnapshotKey{}).(*uint64); ok {
		*snapshot = epoch.SnapshotLSN()
	}
	ctx = context.WithValue(ctx, mixedGraphContextKey{}, runtime)
	if stmt.CTEsCount > 0 {
		ctx, err = db.evaluateQueryCTEs(ctx, src, doc, stmt, params, legacy, config)
		if err != nil {
			return nil, err
		}
	}
	if stmt.SetOp != parser.SetOpNone {
		return db.mixedUnion(ctx, src, doc, stmt, params, legacy)
	}
	if stmt.FromTable.Kind == parser.NodeKindMatchPattern {
		var input []virtualSQLRow
		if stmt.CTEsCount > 0 {
			// Earlier CTEs are dependencies. Only the last relation seeds MATCH.
			cte := doc.CTEs[stmt.CTEsStart+stmt.CTEsCount-1]
			alias := sourceSpan(src, cte.NameStart, cte.NameEnd)
			rows := virtualCTEsFromContext(ctx)[virtualCTEName(alias)]
			input = make([]virtualSQLRow, 0, len(rows))
			for _, cteRow := range rows {
				row := virtualSQLRow{ID: cteRow.ID, Values: cloneVisibleVirtualValues(cteRow)}
				qualifyVirtualRow(&row, alias)
				input = append(input, row)
			}
		} else {
			input = []virtualSQLRow{{}}
		}
		return db.executeMixedGraphPipeline(ctx, src, doc, stmt, input, params, legacy)
	}
	rows, columns, err := db.evaluateVirtualSelectRows(ctx, src, doc, stmt, nil, params, legacy)
	if err != nil {
		return nil, err
	}
	if stmt.Distinct {
		// The result ID carries the left binding. An exported "id" can name
		// another vertex, so deduplicate the projected values themselves.
		rows, err = distinctGraphBlockRows(rows, columns)
		if err != nil {
			return nil, err
		}
		projected := *stmt
		projected.Distinct = false
		stmt = &projected
	}
	if orderByBoundScore(doc, stmt) {
		ordered := *stmt
		ordered.OrderBy = parser.NodeRef{}
		stmt = &ordered
	} else if len(stmt.OrderTerms) != 0 {
		names, err := cypherReturnOrderNames(src, doc, stmt)
		if err != nil {
			return nil, fmt.Errorf("mixed graph ORDER BY requires projected columns: %w", err)
		}
		rows, err = applyGroupedCypherOrderTerms(ctx, src, doc, stmt.OrderTerms, rows, params, legacy, db, names...)
		if err != nil {
			return nil, err
		}
		ordered := *stmt
		ordered.OrderBy = parser.NodeRef{}
		stmt = &ordered
	}

	return finishVirtualRows(db, doc, src, stmt, rows, columns, params), nil
}

func (db *Database) mixedUnion(ctx context.Context, src []byte, doc *parser.QueryDoc, root *parser.SelectStmt, params *optimizer.ParameterSet, legacy QueryParams) (*SearchResults, error) {
	rows, columns, err := db.virtualUnionRows(ctx, src, doc, root, nil, params, legacy)
	if err != nil {
		return nil, err
	}
	// Branch projection, ordering and paging have already run.
	result := *root
	result.Distinct = false
	result.OrderBy = parser.NodeRef{}
	result.Limit, result.Offset = -1, -1
	result.LimitExpr, result.OffsetExpr = parser.NodeRef{}, parser.NodeRef{}
	return finishVirtualRows(db, doc, src, &result, rows, columns, params), nil
}

// Keep UNION arms in the same scope and map columns by ordinal. Nested
// relations consume these rows directly without materializing public results.
func (db *Database) virtualUnionRows(ctx context.Context, src []byte, doc *parser.QueryDoc, root *parser.SelectStmt, outer *virtualSQLRow, params *optimizer.ParameterSet, legacy QueryParams) ([]virtualSQLRow, []string, error) {
	var rows []virtualSQLRow
	var columns []string
	stmt := root
	previous := root
	for {
		if stmt.FromTable.Kind == parser.NodeKindMatchPattern {
			return nil, nil, fmt.Errorf("mixed set operations require SQL SELECT branches connected by UNION or UNION ALL")
		}
		if stmt.SetOp != parser.SetOpNone && (len(stmt.OrderTerms) > 0 || stmt.Limit >= 0 || stmt.Offset >= 0 || stmt.LimitExpr.Kind != parser.NodeKindUnknown || stmt.OffsetExpr.Kind != parser.NodeKindUnknown) {
			return nil, nil, fmt.Errorf("mixed UNION requires ordering and pagination after the final branch")
		}
		// The final ordering references the combined output, not this arm.
		arm := *stmt
		arm.OrderTerms, arm.OrderBy = nil, parser.NodeRef{}
		part, names, err := db.evaluateVirtualSelectRows(ctx, src, doc, &arm, outer, params, legacy)
		if err != nil {
			return nil, nil, err
		}
		if stmt == root {
			columns = names
		}
		if len(columns) != len(names) {
			return nil, nil, fmt.Errorf("mixed UNION column count mismatch")
		}
		if stmt.Distinct {
			part, err = distinctGraphBlockRows(part, names)
			if err != nil {
				return nil, nil, err
			}
		}
		if !slices.Equal(columns, names) {
			for i := range part {
				values := make(map[string]any, len(columns))
				for j, name := range names {
					values[columns[j]] = part[i].Values[name]
				}
				part[i].Values = values
			}
		}
		switch {
		case stmt == root:
			rows = part
		case previous.SetOp == parser.SetOpUnion:
			rows = append(rows, part...)
			if !previous.SetOpAll {
				rows, err = distinctGraphBlockRows(rows, columns)
			}
		default:
			rows, err = filterSetRows(rows, part, columns, previous.SetOp == parser.SetOpIntersect, previous.SetOpAll)
		}
		if err != nil {
			return nil, nil, err
		}
		if stmt.SetOp == parser.SetOpNone {
			break
		}
		if stmt.UnionNext.Kind != parser.NodeKindSelectStmt {
			return nil, nil, fmt.Errorf("missing mixed UNION branch")
		}
		previous = stmt
		stmt = &doc.SelectStmts[stmt.UnionNext.ID]
	}
	out := *root
	out.Distinct = false
	out.OrderBy = parser.NodeRef{}
	out.Limit, out.Offset = stmt.Limit, stmt.Offset
	out.LimitExpr, out.OffsetExpr = stmt.LimitExpr, stmt.OffsetExpr
	if len(stmt.OrderTerms) > 0 {
		out.OrderTerms = stmt.OrderTerms
		names, err := cypherReturnOrderNames(src, doc, &out)
		if err != nil {
			return nil, nil, err
		}
		rows, err = applyGroupedCypherOrderTerms(ctx, src, doc, stmt.OrderTerms, rows, params, legacy, db, names...)
		if err != nil {
			return nil, nil, err
		}
	}
	return pageVirtualRows(doc, src, &out, rows, params), columns, nil
}

func (db *Database) mixedReadEpoch(ctx context.Context, src []byte, doc *parser.QueryDoc, params *optimizer.ParameterSet) (*EpochTx, func(), error) {
	outer := epochFromContext(ctx)
	lsn, pinned := querySnapshotLSN(ctx)
	if outer != nil {
		if lsn != 0 && lsn != outer.SnapshotLSN() {
			return nil, nil, ErrEpochSnapshotMismatch
		}
		lsn = outer.SnapshotLSN()
	}
	pins := make(map[uint64]*TemporalSnapshot)
	release := func() {
		for _, pin := range pins {
			pin.Close()
		}
	}
	complete := false
	defer func() {
		if !complete {
			release()
		}
	}()
	for _, table := range doc.TableExprs {
		if table.TemporalRange {
			return nil, nil, fmt.Errorf("unsupported temporal range inside a mixed graph read")
		}
		var snapshot *TemporalSnapshot
		var next uint64
		var err error
		switch {
		case table.TemporalLSN:
			next, err = parseTemporalLSN(src, table.LSNStart, table.LSNEnd, params)
		case table.Temporal:
			var stamp time.Time
			stamp, err = parseTemporalRangeTime(src, table.TimestampStart, table.TimestampEnd, params)
			if err == nil {
				snapshot, err = db.SnapshotAt(ctx, stamp)
				if err == nil {
					next = snapshot.LSN
				}
			}
		default:
			continue
		}
		if err != nil {
			return nil, nil, err
		}
		if outer != nil && next != outer.SnapshotLSN() || lsn != 0 && lsn != next {
			if snapshot != nil {
				snapshot.Close()
			}
			return nil, nil, fmt.Errorf("mixed graph sources require one AS OF snapshot: %w", ErrEpochSnapshotMismatch)
		}
		lsn = next
		if snapshot != nil {
			if pins[next] == nil {
				pins[next] = snapshot
			} else {
				snapshot.Close()
			}
		}
	}
	if outer != nil {
		complete = true
		return outer, release, nil
	}
	if transactionFromContext(ctx) != nil {
		return nil, nil, fmt.Errorf("unsupported mixed graph read in a record-only transaction")
	}
	var epoch *EpochTx
	var err error
	if lsn == 0 {
		epoch, err = db.BeginEpochTx(ctx)
	} else {
		if pins[lsn] == nil && !pinned {
			pin, pinErr := db.SnapshotAtLSN(ctx, lsn)
			if pinErr != nil {
				return nil, nil, pinErr
			}
			pins[lsn] = pin
		}
		epoch, err = db.beginPinnedReadEpoch(ctx, lsn)
	}
	if err != nil {
		return nil, nil, err
	}
	complete = true
	return epoch, func() { _ = epoch.Rollback(ctx); release() }, nil
}

func (r *mixedGraphRead) planGraph(ctx context.Context, db *Database, src []byte, doc *parser.QueryDoc, stmt *parser.SelectStmt, template virtualSQLRow, collectionName string, optional bool, params *optimizer.ParameterSet, legacy QueryParams) (*cypherMultiPathQuery, error) {
	if q := r.plans[stmt.ID]; q != nil {
		return q, nil
	}
	scope := make(map[string]cypherMatchAlias)
	for _, candidate := range template.Scopes {
		if candidate.Alias == "" {
			continue
		}
		kind := cypherScalarAlias
		if candidate.Collection != "" || candidate.CypherNode != 0 || candidate.NullGraphVertex {
			kind = cypherVertexAlias
		}
		scope[strings.ToLower(candidate.Alias)] = kind
	}
	for key := range template.Values {
		if _, exists := scope[strings.ToLower(key)]; !exists {
			scope[strings.ToLower(key)] = cypherScalarAlias
		}
	}
	q := &cypherMultiPathQuery{
		db: db, ctx: ctx, src: src, doc: doc, stmt: stmt, params: params, legacy: legacy,
		mixedRead: r, outerScope: scope, graphCollectionOverride: collectionName, optionalSQLMatch: optional,
	}
	collection, err := q.plan()
	if err != nil {
		return nil, err
	}
	if q.write != nil {
		return nil, fmt.Errorf("unsupported write in a mixed graph read")
	}
	if collection != nil {
		for _, candidate := range template.Scopes {
			if collectionName != "" || candidate.Collection == "" || !q.hasVertexAlias(candidate.Alias) {
				continue
			}
			owner, err := db.GetCollection(candidate.Collection)
			if err != nil {
				return nil, err
			}
			if owner.GetGraph() == nil {
				return nil, fmt.Errorf("unsupported graph binding for non-graph collection %q", candidate.Collection)
			}
			collection = owner
			break
		}
		if err := q.prepareGraph(collection, r.epoch); err != nil {
			return nil, err
		}
	}
	q.enableCypherValues()
	r.plans[stmt.ID] = q
	return q, nil
}

func (q *cypherMultiPathQuery) hasVertexAlias(alias string) bool {
	for _, stage := range q.stages {
		for _, path := range stage.paths {
			for _, vertex := range path.vertices {
				if strings.EqualFold(vertex.alias, alias) {
					return true
				}
			}
		}
	}
	return false
}

func (q *cypherMultiPathQuery) seedGraphRow(row virtualSQLRow) error {
	if err := q.charge(); err != nil {
		return err
	}
	q.binding = cypherMatchBinding{
		base: row, nodes: make(map[string]uint64), vertices: make(map[string]Record), edges: make(map[string]cypherEdgeBinding),
	}
	// Keep the SQL scope visible for properties and additionally bind the
	// exact owner/node identity when the pattern names that scope.
	for _, scope := range row.Scopes {
		if !q.hasVertexAlias(scope.Alias) || (scope.Collection == "" && scope.CypherNode == 0 && !scope.NullGraphVertex) {
			continue
		}
		alias := strings.ToLower(scope.Alias)
		node := scope.CypherNode
		if node == 0 {
			id, _ := scope.Values["id"].(string)
			node = q.nodesByOwner[graphRecordOwner{scope.Collection, id}]
		}
		if record, ok := q.records[node]; ok {
			q.binding.nodes[alias], q.binding.vertices[alias] = node, record
			continue
		}
		q.binding.base.Values = maps.Clone(q.binding.base.Values)
		q.binding.setCypherValue(alias, nil)
	}
	return q.runStage(0)
}

func (db *Database) executeMixedGraphPipeline(ctx context.Context, src []byte, doc *parser.QueryDoc, stmt *parser.SelectStmt, input []virtualSQLRow, params *optimizer.ParameterSet, legacy QueryParams) (*SearchResults, error) {
	var template virtualSQLRow
	if len(input) != 0 {
		template = input[0]
	} else if stmt.CTEsCount > 0 {
		cte := doc.CTEs[stmt.CTEsStart+stmt.CTEsCount-1]
		template.Scopes = []virtualSQLScope{{Alias: sourceSpan(src, cte.NameStart, cte.NameEnd)}}
	}
	runtime := mixedGraphReadFrom(ctx)
	q, err := runtime.planGraph(ctx, db, src, doc, stmt, template, "", false, params, legacy)
	if err != nil {
		return nil, err
	}
	err = q.runMixedGraph(input, nil)
	if err != nil {
		return nil, err
	}
	return q.finishReturn()
}

var errGraphExists = errors.New("graph subquery matched")

func (db *Database) evaluateGraphSubquery(ctx context.Context, src []byte, doc *parser.QueryDoc, mode string, ref parser.NodeRef, row virtualSQLRow, params *optimizer.ParameterSet, legacy QueryParams) (interface{}, bool, error) {
	runtime := mixedGraphReadFrom(ctx)
	if runtime == nil || ref.Kind != parser.NodeKindSelectStmt {
		return nil, false, fmt.Errorf("unsupported graph subquery outside a mixed read")
	}
	stmt := &doc.SelectStmts[ref.ID]
	if stmt.ProjectionsCount != 0 || stmt.UnionNext.Kind != parser.NodeKindUnknown {
		rows, _, err := db.graphBlockRows(ctx, src, doc, ref, row, params, legacy)
		if err != nil {
			return nil, false, err
		}
		if mode == "exists" {
			return len(rows) != 0, true, nil
		}
		return int64(len(rows)), true, nil
	}
	q, err := runtime.planGraph(ctx, db, src, doc, stmt, row, "", false, params, legacy)
	if err != nil {
		return nil, false, err
	}
	var count int64
	visit := func(cypherMatchBinding) error {
		count++
		if mode == "exists" {
			return errGraphExists
		}
		return nil
	}
	if err := q.runMixedGraph([]virtualSQLRow{row}, visit); err != nil && !errors.Is(err, errGraphExists) {
		return nil, false, err
	}
	if mode == "exists" {
		return count != 0, true, nil
	}
	return count, true, nil
}

func (q *cypherMultiPathQuery) runMixedGraph(input []virtualSQLRow, visit func(cypherMatchBinding) error) error {
	if q.mixedRead.blockDepth >= 64 {
		return ErrCypherMultiPathWorkBudget
	}
	q.mixedRead.blockDepth++
	defer func() { q.mixedRead.blockDepth-- }()
	q.rows = q.rows[:0]
	q.boundaryRows = nil
	q.onBinding = visit
	defer func() { q.onBinding = nil }()
	if q.mixedRead.explain != nil {
		q.explain = q.explainStages()
		defer func() { q.mixedRead.recordGraphStages(q.stmt.ID, q.explain) }()
	}
	if tracker := sqlTrackerFromContext(q.ctx); tracker != nil {
		before, rejected := q.edgeVisits, q.rejected
		defer func() {
			tracker.graphExpansions += q.edgeVisits - before
			tracker.predicateRejections += q.rejected - rejected
		}()
	}
	return q.runPipelineFrom(func() error {
		for _, row := range input {
			if err := q.seedGraphRow(row); err != nil {
				return err
			}
		}
		return nil
	})
}

func (q *cypherMultiPathQuery) annotateMixedGraphRow(row *virtualSQLRow) {
	if q.nodeOwners == nil {
		return
	}
	for i := range row.Scopes {
		scope := &row.Scopes[i]
		if scope.CypherNode == 0 {
			continue
		}
		owner := q.nodeOwners[scope.CypherNode]
		if owner == "" {
			continue
		}
		scope.Collection = owner
		if len(scope.Vector) == 0 {
			continue
		}
		vector := q.vectorName
		if owner != q.collectionName {
			vector = q.db.vectorColumnName(owner)
		}
		if vector != "" {
			scope.Values[vector] = scope.Vector
		}
	}
}

type graphPropertyValue struct {
	name string
	expr parser.NodeRef
}

func (b *cypherMatchPlanBuilder) planVertexProperties(ref parser.NodeRef, vertex *cypherMultiPathVertex, incoming map[string]cypherMatchAlias) error {
	if !b.mixed {
		props, err := b.db.mergePropertyMap(b.ctx, b.src, b.doc, ref, b.params, b.legacy)
		if err != nil {
			return fmt.Errorf("%w: %v", catalog.ErrMultiPathSourceUnsupported, err)
		}
		vertex.properties = props
		for key := range props {
			b.keys[key] = struct{}{}
		}
		return nil
	}
	for _, term := range b.matchConjuncts(ref, nil) {
		if term.Kind != parser.NodeKindBinaryExpr {
			return catalog.ErrMultiPathSourceUnsupported
		}
		comparison := b.doc.BinaryExprs[term.ID]
		if comparison.Left.Kind != parser.NodeKindIdentifier {
			return catalog.ErrMultiPathSourceUnsupported
		}
		field := cypherIdentifierName(b.src, b.doc, comparison.Left)
		var missing string
		dynamic := false
		lookup := matchAliasLookup(incoming, &missing)
		if !isMultiPathScalar(b.src, b.doc, comparison.Right, func(alias string) bool {
			dynamic = true
			return lookup(alias)
		}) {
			if missing != "" {
				return newSQLError(SQLErrorUndefinedColumn, "42703", fmt.Errorf("graph property alias %q is not in scope", missing))
			}
			return catalog.ErrMultiPathSourceUnsupported
		}
		if dynamic {
			vertex.dynamic = append(vertex.dynamic, graphPropertyValue{field, comparison.Right})
		} else {
			props, err := b.db.mergePropertyMap(b.ctx, b.src, b.doc, term, b.params, b.legacy)
			if err != nil {
				return err
			}
			if vertex.properties == nil {
				vertex.properties = make(map[string]interface{})
			}
			vertex.properties[field] = props[field]
		}
		b.keys[field] = struct{}{}
	}
	return nil
}

func (q *cypherMultiPathQuery) graphPropertyValue(property graphPropertyValue) (interface{}, error) {
	value, _, err := q.db.virtualExprValue(q.ctx, q.src, q.doc, property.expr, q.bindingRow(q.binding), q.params, q.legacy)
	return value, err
}

func (q *cypherMultiPathQuery) matchesVertex(node uint64, record Record, vertex cypherMultiPathVertex) (bool, error) {
	if !q.matchesLabels(node, vertex.labels) || !mergeRecordMatches(&record, vertex.properties) {
		return false, nil
	}
	for _, property := range vertex.dynamic {
		expected, err := q.graphPropertyValue(property)
		if err != nil {
			return false, err
		}
		actual, _ := logicalRecordColumnValue(&record, property.name)
		if !sqlValueEqual(actual, expected) {
			return false, nil
		}
	}
	return true, nil
}

func cypherReturnOrderNames(src []byte, doc *parser.QueryDoc, stmt *parser.SelectStmt) ([]string, error) {
	return cypherOrderNames(src, doc, stmt, false)
}

// An empty name denotes a qualified property evaluated against the
// original binding. DISTINCT and aggregates lose that one-to-one mapping.
func cypherOrderNames(src []byte, doc *parser.QueryDoc, stmt *parser.SelectStmt, allowHidden bool) ([]string, error) {
	names := make([]string, 0, len(stmt.OrderTerms))
	for _, term := range stmt.OrderTerms {
		if term.Expr.Kind != parser.NodeKindIdentifier {
			return nil, catalog.ErrMultiPathSourceUnsupported
		}
		id := doc.Identifiers[term.Expr.ID]
		key, qualifier := sourceSpan(src, id.Start, id.End), sourceSpan(src, id.QualStart, id.QualEnd)
		name := ""
		for _, p := range doc.Projections[stmt.ProjectionsStart : stmt.ProjectionsStart+stmt.ProjectionsCount] {
			projected := cypherProjectionName(src, doc, p)
			if qualifier == "" && strings.EqualFold(key, projected) {
				name = projected
				break
			}
			if qualifier != "" && p.Expr.Kind == parser.NodeKindIdentifier {
				projectedID := doc.Identifiers[p.Expr.ID]
				if strings.EqualFold(qualifier, sourceSpan(src, projectedID.QualStart, projectedID.QualEnd)) &&
					strings.EqualFold(key, sourceSpan(src, projectedID.Start, projectedID.End)) {
					name = projected
					break
				}
			}
		}
		if name == "" && (!allowHidden || qualifier == "" || stmt.Distinct) {
			return nil, catalog.ErrMultiPathSourceUnsupported
		}
		names = append(names, name)
	}
	return names, nil
}

func (r *mixedGraphRead) recordGraphStages(id int32, stages []SQLExplainStage) {
	if previous := r.stageTotals[id]; previous != nil {
		for i := range previous {
			previous[i].InputRows += stages[i].InputRows
			previous[i].OutputRows += stages[i].OutputRows
			previous[i].GraphExpansions += stages[i].GraphExpansions
			for j := range previous[i].Paths {
				previous[i].Paths[j].GraphExpansions += stages[i].Paths[j].GraphExpansions
			}
		}
		return
	}
	r.stageOrder = append(r.stageOrder, id)
	r.stageTotals[id] = slices.Clone(stages)
}

func sqlGraphMatchGroup(source interface{}) parser.NodeRef {
	if grouped, ok := source.(interface{ SQLMatchGroup() parser.NodeRef }); ok {
		return grouped.SQLMatchGroup()
	}
	return parser.NodeRef{}
}

func (db *Database) mixedGraphSourceRows(ctx context.Context, src []byte, doc *parser.QueryDoc, tableRef parser.NodeRef, outer *virtualSQLRow, params *optimizer.ParameterSet, legacy QueryParams) ([]virtualSQLRow, error) {
	table := doc.GraphTables[tableRef.ID]
	group := sqlGraphMatchGroup(table)
	if group.Kind == parser.NodeKindUnknown {
		group = tableRef
	}
	name := sourceSpan(src, table.TableStart, table.TableEnd)
	stmt := &parser.SelectStmt{ID: -1 - tableRef.ID, FromTable: group, Limit: -1, Offset: -1}
	var input virtualSQLRow
	if outer != nil {
		input = *outer
	}
	runtime := mixedGraphReadFrom(ctx)
	q, err := runtime.planGraph(ctx, db, src, doc, stmt, input, name, false, params, legacy)
	if err != nil {
		return nil, err
	}
	if err := q.runMixedGraph([]virtualSQLRow{input}, nil); err != nil {
		return nil, err
	}
	return slices.Clone(q.rows), nil
}

func (db *Database) mixedGraphJoinRows(ctx context.Context, src []byte, doc *parser.QueryDoc, join *parser.JoinClause, outer *virtualSQLRow, params *optimizer.ParameterSet, legacy QueryParams) ([]virtualSQLRow, error) {
	if outer == nil {
		return nil, fmt.Errorf("JOIN MATCH requires a left row")
	}
	path := join.MatchPath
	sourceID := path.ID
	if group := sqlGraphMatchGroup(*join); group.Kind != parser.NodeKindUnknown {
		path = group
		sourceID = int32(len(doc.MatchPaths)) + group.ID
	}
	stmt := &parser.SelectStmt{ID: -1 - int32(len(doc.GraphTables)) - sourceID, FromTable: path, Limit: -1, Offset: -1}
	runtime := mixedGraphReadFrom(ctx)
	q, err := runtime.planGraph(ctx, db, src, doc, stmt, *outer, "", join.Type == parser.JoinLeft, params, legacy)
	if err != nil {
		return nil, err
	}
	// Build only the right side as each binding arrives. The SQL caller
	// already owns the outer scopes. Never retain the traversal's mutable maps.
	var rows []virtualSQLRow
	err = q.runMixedGraph([]virtualSQLRow{*outer}, func(binding cypherMatchBinding) error {
		base := binding.base
		binding.base = virtualSQLRow{ID: base.ID}
		row := q.bindingRow(binding)
		var values map[string]any
		for name, value := range base.Values {
			if _, fromOuter := lookupVirtualMapValue(outer.Values, name); fromOuter {
				continue
			}
			if value == nil && q.hasVertexAlias(name) {
				row.Scopes = append(row.Scopes, virtualSQLScope{Alias: name, NullGraphVertex: true})
			}
			if values == nil {
				values = make(map[string]any)
			}
			values[name] = cloneMetadataValue(value)
		}
		if len(values) != 0 {
			row.Scopes = append(row.Scopes, virtualSQLScope{Values: values})
		}
		rows = append(rows, row)
		return nil
	})
	if err != nil {
		return nil, err
	}
	return rows, nil
}

func nullExtendMixedGraphJoin(left, right virtualSQLRow) virtualSQLRow {
	leftScopes := virtualRowScopes(left)
	var nulls []virtualSQLScope
	for _, scope := range right.Scopes {
		if scope.CypherNode == 0 && !scope.NullGraphVertex {
			continue
		}
		if slices.ContainsFunc(leftScopes, func(input virtualSQLScope) bool {
			return strings.EqualFold(input.Alias, scope.Alias)
		}) {
			continue
		}
		nulls = append(nulls, virtualSQLScope{Alias: scope.Alias, NullGraphVertex: true})
	}
	return mergeVirtualRows(left, virtualSQLRow{Scopes: nulls})
}

func (db *Database) graphBlockRows(ctx context.Context, src []byte, doc *parser.QueryDoc, ref parser.NodeRef, input virtualSQLRow, params *optimizer.ParameterSet, legacy QueryParams) ([]virtualSQLRow, []string, error) {
	runtime := mixedGraphReadFrom(ctx)
	if runtime == nil {
		return nil, nil, fmt.Errorf("unsupported graph block outside a mixed read")
	}
	var rows []virtualSQLRow
	var columns []string
	var union, all bool
	for ref.Kind == parser.NodeKindSelectStmt {
		stmt := &doc.SelectStmts[ref.ID]
		q, err := runtime.planGraph(ctx, db, src, doc, stmt, input, "", false, params, legacy)
		if err != nil {
			return nil, nil, err
		}
		if err := q.runMixedGraph([]virtualSQLRow{input}, nil); err != nil {
			return nil, nil, err
		}
		projected, names, err := db.projectCypherReturn(q.ctx, src, doc, stmt, q.rows, params, legacy)
		if err != nil {
			return nil, nil, err
		}
		if union && !slices.Equal(columns, names) {
			return nil, nil, fmt.Errorf("graph UNION branches require matching return column names")
		}
		rows = append(rows, projected...)
		if union && !all {
			rows, err = distinctGraphBlockRows(rows, columns)
			if err != nil {
				return nil, nil, err
			}
		}
		columns = names
		union, all = true, stmt.SetOpAll
		ref = stmt.UnionNext
	}
	return rows, columns, nil
}

func virtualSetKey(row virtualSQLRow, columns []string, values []any) (string, error) {
	for i, column := range columns {
		// Lazy JSON wrappers have no exported fields. Compare their SQL values.
		values[i], _ = publicCypherValue(materializeSQLJSONValue(row.Values[column]))
	}
	data, err := json.Marshal(values)
	return string(data), err
}

// INTERSECT and EXCEPT consume right-hand matches before global pagination.
func filterSetRows(left, right []virtualSQLRow, columns []string, intersect, all bool) ([]virtualSQLRow, error) {
	values := make([]any, len(columns))
	counts := make(map[string]int, len(right))
	for _, row := range right {
		key, err := virtualSetKey(row, columns, values)
		if err != nil {
			return nil, err
		}
		counts[key]++
	}
	out := left[:0]
	for _, row := range left {
		key, err := virtualSetKey(row, columns, values)
		if err != nil {
			return nil, err
		}
		n := counts[key]
		if n < 0 {
			continue
		}
		if (n > 0) == intersect {
			out = append(out, row)
		}
		if !all {
			counts[key] = -1 // already visited this distinct left value
		} else if n > 0 {
			counts[key]--
		}
	}
	return out, nil
}

func distinctGraphBlockRows(rows []virtualSQLRow, columns []string) ([]virtualSQLRow, error) {
	values := make([]any, len(columns))
	seen := make(map[string]struct{}, len(rows))
	out := rows[:0]
	for _, row := range rows {
		key, err := virtualSetKey(row, columns, values)
		if err != nil {
			return nil, err
		}
		if _, duplicate := seen[key]; !duplicate {
			seen[key] = struct{}{}
			out = append(out, row)
		}
	}
	return out, nil
}

type cypherCallStage struct {
	stmt    parser.NodeRef
	columns []string
}

func cypherCallRef(doc *parser.QueryDoc, id int32) parser.NodeRef {
	if source, ok := any(doc).(interface{ CypherCall(int32) parser.NodeRef }); ok {
		return source.CypherCall(id)
	}
	return parser.NodeRef{}
}

func (b *cypherMatchPlanBuilder) addCall(ref parser.NodeRef) error {
	mode, stmtRef := graphSubquery(b.doc, ref)
	if mode != "call" || stmtRef.Kind != parser.NodeKindSelectStmt {
		return catalog.ErrMultiPathSourceUnsupported
	}
	stmt := &b.doc.SelectStmts[stmtRef.ID]
	call := &cypherCallStage{stmt: stmtRef}
	for _, projection := range b.doc.Projections[stmt.ProjectionsStart : stmt.ProjectionsStart+stmt.ProjectionsCount] {
		name := strings.ToLower(cypherProjectionName(b.src, b.doc, projection))
		if b.scope[name] != 0 {
			return newSQLError(SQLErrorUndefinedColumn, "42703", fmt.Errorf("CALL returned alias %q which is already in scope", name))
		}
		b.scope[name] = cypherScalarAlias
		call.columns = append(call.columns, name)
	}
	b.stages = append(b.stages, cypherMultiPathStage{call: call})
	return nil
}

func (q *cypherMultiPathQuery) runCall(i int, call *cypherCallStage) error {
	rows, columns, err := q.db.graphBlockRows(q.ctx, q.src, q.doc, call.stmt, q.bindingRow(q.binding), q.params, q.legacy)
	if err != nil {
		return err
	}
	previous := q.binding.base.Values
	defer func() { q.binding.base.Values = previous }()
	for _, row := range rows {
		q.binding.base.Values = maps.Clone(previous)
		for i, column := range columns {
			q.binding.setCypherValue(call.columns[i], row.Values[column])
		}
		if err := q.advanceStage(i); err != nil {
			return err
		}
	}
	return nil
}

func sqlGraphCall(table parser.TableExpr) parser.NodeRef {
	if source, ok := any(table).(interface{ GraphTableCall() parser.NodeRef }); ok {
		return source.GraphTableCall()
	}
	return parser.NodeRef{}
}
