package libravdb

import (
	"context"
	"fmt"
	"strings"
	"time"

	"github.com/xDarkicex/lexer/parser"
	"github.com/xDarkicex/libravdb/internal/catalog"
	"github.com/xDarkicex/libravdb/internal/optimizer"
	"github.com/xDarkicex/libravdb/internal/sqlparse"
)

// QueryParams holds typed query parameter values.
type QueryParams map[string]interface{}

type querySnapshotLSNKey struct{}

func querySnapshotLSN(ctx context.Context) (uint64, bool) {
	if ctx == nil {
		return 0, false
	}
	lsn, ok := ctx.Value(querySnapshotLSNKey{}).(uint64)
	return lsn, ok && lsn > 0
}

// Query parses, binds, optimizes, and executes a SQL/PGQ query.
func (db *Database) Query(ctx context.Context, sql string) (*SearchResults, error) {
	return db.QueryWithParams(ctx, sql, nil)
}

// QueryWithParams executes SQL with named parameters ($param or @param).
func (db *Database) QueryWithParams(ctx context.Context, sql string, params QueryParams) (*SearchResults, error) {
	return db.queryWithContext(ctx, sql, params)
}

func (db *Database) queryWithContext(ctx context.Context, sql string, params QueryParams) (*SearchResults, error) {
	return db.queryWithBoundParams(ctx, sql, optimizer.NewParameterSet(params), params)
}

// QueryWithBoundParams is the native typed execution entry point used by
// protocol adapters. The SQL source remains unchanged; decoded values are
// resolved by AST parameter spans inside the optimizer.
func (db *Database) QueryWithBoundParams(ctx context.Context, sql string, params *optimizer.ParameterSet) (*SearchResults, error) {
	return db.queryWithBoundParams(ctx, sql, params, nil)
}

// QueryWithSessionConfig executes a query with connection-local settings.
// Settings affect execution only and are never persisted in catalog/WAL state.
func (db *Database) QueryWithSessionConfig(ctx context.Context, sql string, params QueryParams, config *SessionConfig) (*SearchResults, error) {
	return db.queryWithSessionConfig(ctx, sql, params, config)
}

// QueryAtLSN executes a read query against the exact retained database state at lsn.
// It pins the requested snapshot for the full query, including planning, and
// routes graph and relational plans through the temporal executor.
func (db *Database) QueryAtLSN(ctx context.Context, lsn uint64, sql string, params QueryParams, config *SessionConfig) (*SearchResults, error) {
	if ctx == nil {
		return nil, fmt.Errorf("query context is required")
	}
	if lsn == 0 {
		return nil, fmt.Errorf("snapshot LSN must be non-zero")
	}
	snapshot, err := db.SnapshotAtLSN(ctx, lsn)
	if err != nil {
		return nil, fmt.Errorf("pin query snapshot: %w", err)
	}
	defer snapshot.Close()
	ctx = context.WithValue(ctx, querySnapshotLSNKey{}, lsn)
	return db.queryWithSessionConfig(ctx, sql, params, config)
}

// QueryWithBoundParamsAndSessionConfig is the typed-parameter counterpart
// used by protocol adapters that also carry per-connection SQL settings.
func (db *Database) QueryWithBoundParamsAndSessionConfig(ctx context.Context, sql string, params *optimizer.ParameterSet, config *SessionConfig) (*SearchResults, error) {
	return db.queryWithBoundParamsAndConfig(ctx, sql, params, nil, config)
}

func (db *Database) queryWithSessionConfig(ctx context.Context, sql string, params QueryParams, config *SessionConfig) (*SearchResults, error) {
	return db.queryWithBoundParamsAndConfig(ctx, sql, optimizer.NewParameterSet(params), params, config)
}

func (db *Database) queryWithBoundParams(ctx context.Context, sql string, boundParams *optimizer.ParameterSet, legacyParams QueryParams) (*SearchResults, error) {
	return db.queryWithBoundParamsAndConfig(ctx, sql, boundParams, legacyParams, nil)
}

func (db *Database) queryWithBoundParamsAndConfig(ctx context.Context, sql string, boundParams *optimizer.ParameterSet, legacyParams QueryParams, sessionConfig *SessionConfig) (results *SearchResults, err error) {
	return db.runSQL(ctx, sql, boundParams, legacyParams, sessionConfig, nil)
}

func (db *Database) runSQL(ctx context.Context, sql string, boundParams *optimizer.ParameterSet, legacyParams QueryParams, sessionConfig *SessionConfig, prepared *PreparedStatement) (results *SearchResults, err error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if sessionConfig != nil && sessionConfig.GraphTraversalFilter != nil {
		ctx = context.WithValue(ctx, graphTraversalFilterKey{}, sessionConfig.GraphTraversalFilter)
	}
	tracker := sqlTrackerFromContext(ctx)
	root := tracker == nil || tracker.executor.db != db
	started := time.Now()
	defer func() {
		if err != nil {
			err = normalizeSQLError(err)
		}
	}()
	if root {
		// Catch up before even a cached plan can resolve rows for a read or write.
		if peer, ok := db.storage.(interface{ RefreshLocalCommits() error }); ok {
			if err := peer.RefreshLocalCommits(); err != nil {
				return nil, fmt.Errorf("refresh SQL reader: %w", err)
			}
		}
		request := &sqlQueryContext{Context: ctx}
		request.tracker.executor.db = db
		ctx, tracker = request, &request.tracker
		defer func() {
			db.recordSQLQuery(time.Since(started), results, err, tracker)
		}()
	}
	return db.queryWithBoundParamsAndConfigInternal(ctx, sql, boundParams, legacyParams, sessionConfig, tracker, prepared)
}

func (db *Database) queryWithBoundParamsAndConfigInternal(ctx context.Context, sql string, boundParams *optimizer.ParameterSet, legacyParams QueryParams, sessionConfig *SessionConfig, tracker *sqlQueryTracker, prepared *PreparedStatement) (*SearchResults, error) {
	// Keep native SQL consistent with pgwire for PostgreSQL catalog names.
	// The lexer accepts bare system relations (pg_indexes, pg_class, ...), but
	// does not represent schema-qualified table expressions. Strip only the
	// pg_catalog qualifier outside quoted SQL text before parsing.
	var src []byte
	if prepared != nil {
		src = prepared.src
	} else {
		sql = rewriteNativePgCatalogPrefix(sql)
		src = []byte(sql)
	}

	// Probe the plan cache before lexing and parsing. A cache hit used to pay a
	// full parse only to discard the AST and reuse the stored plan.
	if cached, ok := db.probeSQLPlanCache(prepared, sql, src, boundParams, tracker); ok {
		return tracker.executor.Execute(ctx, cached)
	}

	// A miss can enter rewrites and execution paths that own mutable bytes.
	if prepared != nil {
		src = []byte(sql)
	}

	// 1 & 2. Lex & Parse
	doc := &parser.QueryDoc{}
	options, parseErr := sqlparse.ParseExtended(src, doc)
	if parseErr != nil {
		lowered, histories := sqlparse.LowerGraphQuery(src)
		if len(histories) > 0 {
			return db.executeGraphHistory(ctx, lowered, histories, boundParams, legacyParams, sessionConfig)
		}
		if len(lowered) != len(src) {
			src, doc = lowered, new(parser.QueryDoc)
			options, parseErr = sqlparse.ParseExtended(src, doc)
		}
	}
	if parseErr != nil {
		return nil, fmt.Errorf("parse error: %w", parseErr)
	}
	if doc.Explain {
		return db.executeSQLExplain(ctx, src, doc, boundParams, legacyParams, sessionConfig, tracker)
	}
	if root := rootSelectIndex(doc); root >= 0 && root < len(doc.SelectStmts) {
		stmt := &doc.SelectStmts[root]
		if isMixedGraphRead(doc, stmt) || bindingJoin(src, doc, stmt) {
			return db.executeMixedGraphRead(ctx, src, doc, stmt, boundParams, legacyParams, sessionConfig)
		}
		// The physical join projects one collection. A table-labelled MATCH
		// needs the shared graph reader to project each vertex from its owner.
		if len(doc.SelectStmts) == 1 && stmt.FromTable.Kind == parser.NodeKindGraphTable && doc.GraphTables[stmt.FromTable.ID].TableEnd == 0 {
			// The physical graph join can stop at LIMIT before ordering vertex IDs.
			orderedIDs := len(stmt.OrderTerms) > 0 && qualifiedIDReturn(src, doc, stmt)
			if orderedIDs || db.matchGraphTable(src, doc) != nil || hasBoundScore(doc, stmt) {
				return db.executeCypherMultiPath(ctx, src, doc, boundParams, legacyParams)
			}
		}
	}
	if len(doc.MergeStmts) > 0 {
		return db.executeSQLMerge(ctx, src, doc, boundParams, legacyParams)
	}
	if db.config.cypherMultiPathWork > 0 {
		if source, ok := any(doc).(interface{ HasMultiPathMatchSource() bool }); ok && source.HasMultiPathMatchSource() {
			return db.executeCypherMultiPath(ctx, src, doc, boundParams, legacyParams)
		}
	}
	// Expose the existing durable commit LSN as a scalar SQL function. This
	// route is intentionally before catalog binding because the function has no
	// FROM relation and must work on an otherwise empty database.
	if results, handled, err := db.executeLatestCommitLSNQuery(ctx, src, doc); handled {
		return results, err
	}
	if results, handled, err := db.executeSQLStatsQuery(ctx, src, doc); handled {
		return results, err
	}

	for i := range doc.DeleteStmts {
		if doc.DeleteStmts[i].Cypher {
			if i != 0 || len(doc.DeleteStmts) != 1 {
				return nil, fmt.Errorf("cypher DELETE currently requires exactly one graph pattern")
			}
			return db.executeSQLCypherDelete(ctx, src, doc, boundParams, legacyParams)
		}
	}
	if root := rootSelectIndex(doc); root >= 0 && root < len(doc.SelectStmts) && doc.SelectStmts[root].PipeWithCount > 0 {
		if source, ok := any(doc).(interface{ HasMultiPathMatchSource() bool }); ok && source.HasMultiPathMatchSource() {
			return nil, catalog.ErrMultiPathSourceUnsupported
		}
		return db.executeCypherPipe(ctx, src, doc, &doc.SelectStmts[root], boundParams, legacyParams)
	}

	// 3. Bind OIDs (Modifies doc in place)
	db.mu.RLock()
	cat := db.catalog
	generation := db.catalogGeneration.Load()
	db.mu.RUnlock()

	if cat == nil {
		return nil, fmt.Errorf("catalog not initialized")
	}

	// COMPUTE LEIDEN is a standalone statement that bypasses the catalog/optimizer.
	// It requires an active epoch transaction. Skip if the COMPUTE LEIDEN is
	// contained within a CTE (WITH ... AS).
	standaloneLeiden := false
	for i := range doc.ComputeLeidenStmts {
		cteReferenced := false
		for _, cte := range doc.CTEs {
			if cte.Body.Kind == parser.NodeKindComputeLeidenStmt && cte.Body.ID == int32(i) {
				cteReferenced = true
				break
			}
		}
		if !cteReferenced {
			standaloneLeiden = true
			break
		}
	}
	if standaloneLeiden && len(doc.ComputeLeidenStmts) > 0 {
		return db.executeComputeLeiden(ctx, src, doc)
	}
	if len(doc.SessionSettingStmts) > 0 {
		return nil, fmt.Errorf("SET/RESET requires a session; use Database.NewSQLSession or pgwire")
	}

	// CTE SELECT: preserve the existing Leiden virtual relation path, while
	// ordinary SELECT CTEs execute through an in-memory virtual relation.  No
	// temporary collection or catalog/WAL mutation is involved.
	if root := rootSelectIndex(doc); root >= 0 && root < len(doc.SelectStmts) && doc.SelectStmts[root].CTEsCount > 0 {
		cte := doc.CTEs[doc.SelectStmts[root].CTEsStart]
		if cte.Body.Kind == parser.NodeKindComputeLeidenStmt {
			return db.executeLeidenCTE(ctx, src, doc, boundParams)
		}
		return db.executeGenericCTE(ctx, src, doc, boundParams, legacyParams, sessionConfig)
	}
	// A trailing page belongs to the whole set operation. Executing its two SQL
	// fragments separately would apply the page only to the right branch.
	if len(doc.SelectStmts) > 1 {
		if root := rootSelectIndex(doc); root >= 0 && root < len(doc.SelectStmts) {
			stmt := &doc.SelectStmts[root]
			if stmt.SetOp != parser.SetOpNone {
				last := stmt
				for last.UnionNext.Kind == parser.NodeKindSelectStmt {
					last = &doc.SelectStmts[last.UnionNext.ID]
				}
				if len(last.OrderTerms) > 0 || last.Limit >= 0 || last.Offset >= 0 || last.LimitExpr.Kind != parser.NodeKindUnknown || last.OffsetExpr.Kind != parser.NodeKindUnknown {
					return db.executeSubquerySelect(ctx, src, doc, boundParams, legacyParams)
				}
			}
		}
	}
	// VERSIONS OF ... BETWEEN TIMESTAMP ... is a virtual temporal relation;
	// evaluate it with the query-local row engine so its historical tuples can
	// participate in normal WHERE/ORDER/OFFSET/LIMIT projection semantics.
	if root := rootSelectIndex(doc); root >= 0 && root < len(doc.SelectStmts) && selectHasTemporalRange(doc, &doc.SelectStmts[root]) {
		return db.executeSubquerySelect(ctx, src, doc, boundParams, legacyParams)
	}
	// JSON extraction and containment are evaluated by the query-local row
	// engine so projected JSON values and nested predicates retain their
	// document shape instead of being flattened into scalar catalog bytes.
	if root := rootSelectIndex(doc); root >= 0 && root < len(doc.SelectStmts) && virtualSelectHasJSON(src, doc, &doc.SelectStmts[root]) {
		return db.executeSubquerySelect(ctx, src, doc, boundParams, legacyParams)
	}
	// The physical aggregate does not deduplicate scalar inputs. Use the
	// row evaluator for DISTINCT counts, including mixed aggregate lists.
	for _, a := range doc.AggregateExprs {
		if a.Func == parser.AggCount && a.Distinct {
			return db.executeSubquerySelect(ctx, src, doc, boundParams, legacyParams)
		}
	}
	// Window functions require a post-filter partition/order pass before the
	// outer ORDER BY/LIMIT. Keep them in the query-local virtual evaluator so
	// the physical relational plan cannot discard window scope.
	if root := rootSelectIndex(doc); root >= 0 && root < len(doc.SelectStmts) && virtualSelectHasWindow(doc, &doc.SelectStmts[root]) {
		return db.executeSubquerySelect(ctx, src, doc, boundParams, legacyParams)
	}
	// ARRAY_AGG and STRING_AGG are ordinary PostgreSQL aggregate names but are
	// intentionally parsed as FunctionExpr nodes (they are not lexer keywords).
	// Route them through the query-local relation evaluator so grouped and
	// nullable inputs retain their row values and the physical scalar planner
	// cannot flatten the resulting array/string.
	if root := rootSelectIndex(doc); root >= 0 && root < len(doc.SelectStmts) && virtualSelectHasCollectionAggregate(src, doc, &doc.SelectStmts[root]) {
		return db.executeSubquerySelect(ctx, src, doc, boundParams, legacyParams)
	}
	// Ordered-set aggregates (PERCENTILE_CONT, PERCENTILE_DISC, MODE) use
	// WITHIN GROUP ordering and are evaluated by the query-local relation path;
	// the physical aggregate planner only handles ordinary aggregates.
	if root := rootSelectIndex(doc); root >= 0 && root < len(doc.SelectStmts) && virtualSelectHasOrderedSetAggregate(doc, &doc.SelectStmts[root]) {
		return db.executeSubquerySelect(ctx, src, doc, boundParams, legacyParams)
	}
	// Direct aggregates over bound parameters, such as MIN($threshold), need
	// the row-aware virtual aggregate evaluator. The physical aggregate planner
	// only sees catalog columns and otherwise drops MIN/MAX or treats SUM's
	// parameter operand as a zero-valued scalar.
	if root := rootSelectIndex(doc); root >= 0 && root < len(doc.SelectStmts) && virtualSelectHasParameterizedAggregate(src, doc, &doc.SelectStmts[root]) {
		return db.executeSubquerySelect(ctx, src, doc, boundParams, legacyParams)
	}
	// Aggregate-derived scalar expressions such as SUM(alpha) / SUM(beta)
	// require the grouped virtual evaluator so each aggregate operand is
	// materialized before the enclosing arithmetic expression is evaluated.
	if root := rootSelectIndex(doc); root >= 0 && root < len(doc.SelectStmts) && virtualSelectHasNestedAggregateProjection(doc, &doc.SelectStmts[root]) {
		return db.executeSubquerySelect(ctx, src, doc, boundParams, legacyParams)
	}
	// CASE and general casts are scalar SQL expressions.  They must be
	// evaluated after the visible row has been materialized; the physical
	// relational planner deliberately only projects catalog columns and would
	// otherwise drop these expression nodes.  Keep this route query-local so
	// staged/temporal rows and typed parameters retain their normal semantics.
	if root := rootSelectIndex(doc); root >= 0 && root < len(doc.SelectStmts) && virtualSelectHasScalarExpressions(src, doc, &doc.SelectStmts[root]) {
		return db.executeSubquerySelect(ctx, src, doc, boundParams, legacyParams)
	}
	// Derived tables are query-local virtual relations. Execute them through
	// the same AST evaluator as correlated subqueries before catalog binding;
	// a parenthesized SELECT has no physical catalog identity.
	if root := rootSelectIndex(doc); root >= 0 && root < len(doc.SelectStmts) && selectHasDerivedRelation(doc, &doc.SelectStmts[root]) {
		return db.executeSubquerySelect(ctx, src, doc, boundParams, legacyParams)
	}
	// Uncorrelated IN (SELECT ...) and EXISTS (SELECT ...) predicates are
	// evaluated as virtual membership filters before the ordinary binder. This
	// keeps subquery rows out of the catalog while retaining snapshot/epoch
	// visibility through the recursive query path.
	if len(doc.SubqueryExprs) > 0 && len(doc.SelectStmts) > 0 {
		return db.executeSubquerySelect(ctx, src, doc, boundParams, legacyParams)
	}
	// Evaluate complete expression predicates before entering the write phase.
	if len(doc.UpdateStmts)+len(doc.DeleteStmts) == 1 && (usesRelationalScalars(src, doc) || len(doc.CaseExprs) > 0 || updateHasVirtualJSONPredicate(src, doc)) {
		return db.executeVirtualMutation(ctx, src, doc, boundParams, legacyParams)
	}

	// Empty statement list is a valid no-op.
	if len(doc.SelectStmts) == 0 && len(doc.InsertStmts) == 0 &&
		len(doc.InsertGraphEdgeStmts) == 0 &&
		len(doc.UpdateStmts) == 0 && len(doc.DeleteStmts) == 0 &&
		len(doc.CreateTableStmts) == 0 && len(doc.CreateEdgeTypeStmts) == 0 && len(doc.DropTableStmts) == 0 &&
		len(doc.CreateIndexStmts) == 0 && len(doc.DropIndexStmts) == 0 &&
		len(doc.AlterTableStmts) == 0 {
		if len(doc.TransactionStmts) > 0 {
			if epoch := epochFromContext(ctx); epoch != nil {
				return db.handleEpochTransactionStmts(ctx, epoch, doc.TransactionStmts)
			}
		}
		return &SearchResults{}, nil
	}

	cacheable, parameterSlots := sqlPlanCacheEligible(src, doc)
	if prepared != nil && epochFromContext(ctx) != nil && len(doc.InsertStmts) == 1 {
		cacheable, parameterSlots = preparedInsertSlots(src, doc)
	}
	// Cache slots refer to byte offsets in this exact rewritten SQL string.
	cacheKey := sql
	if cacheable && db.sqlPlanCache != nil {
		if prepared == nil {
			if cached, ok := db.sqlPlanCache.get(cacheKey, generation, cat, boundParams, src); ok {
				if tracker != nil {
					tracker.planCacheHits++
				}
				return tracker.executor.Execute(ctx, cached)
			}
		}
		if tracker != nil {
			tracker.planCacheMisses++
		}
	}

	binder := catalog.NewBinder(cat, src)
	if err := binder.Bind(doc); err != nil {
		return nil, fmt.Errorf("bind error: %w", err)
	}

	// 4. Optimize (AST -> Physical Plan)
	opt := optimizer.NewOptimizer(cat)
	opt.StatementOptions = options
	var plan *optimizer.PhysicalPlan
	var err error
	if boundParams != nil {
		plan, err = opt.OptimizeWithBoundParams(doc, src, boundParams)
	} else {
		plan, err = opt.OptimizeWithParams(doc, src, legacyParams)
	}
	if err != nil {
		return nil, fmt.Errorf("optimize error: %w", err)
	}
	if cacheable && (plan.Kind == optimizer.QueryKindRelational || plan.Kind == optimizer.QueryKindAggregate ||
		(prepared != nil && plan.Kind == optimizer.QueryKindInsert && len(plan.InsertValues) == len(parameterSlots))) {
		if prepared != nil {
			entry := newSQLPlanEntry(generation, cat, plan, parameterSlots)
			prepared.plan.Store(&entry)
		} else {
			db.sqlPlanCache.put(cacheKey, generation, cat, plan, parameterSlots)
		}
	}

	// 5. Execute Physical Plan
	return tracker.executor.Execute(ctx, plan)
}

// probeSQLPlanCache returns a rebound cached plan when one is valid for this
// exact SQL text, catalog snapshot, and parameter set.
//
// An entry can only exist if an earlier execution parsed this same text, fell
// through every special-form route in queryWithBoundParamsAndConfigInternal,
// and found sqlPlanCacheEligible true — put is reached only after all of those.
// Those routing decisions are pure functions of src, and get revalidates
// catalog identity and generation, so a hit here returns exactly what the full
// parse path would have returned. Probing first keeps lex+parse off the
// cache-hit path.
//
// Misses are not counted here: the caller falls through to the ordinary
// post-parse probe, which owns the miss accounting.
func (db *Database) probeSQLPlanCache(prepared *PreparedStatement, sql string, src []byte, params *optimizer.ParameterSet, tracker *sqlQueryTracker) (*optimizer.PhysicalPlan, bool) {
	if prepared == nil && db.sqlPlanCache == nil {
		return nil, false
	}
	db.mu.RLock()
	cat := db.catalog
	generation := db.catalogGeneration.Load()
	db.mu.RUnlock()
	if cat == nil {
		return nil, false
	}
	var cached *optimizer.PhysicalPlan
	var ok bool
	if prepared != nil {
		// A handle owns one immutable plan. Validate it against the same
		// catalog snapshot as a shared hit before binding caller values.
		entry := prepared.plan.Load()
		if entry == nil || entry.generation != generation || entry.catalog != cat {
			return nil, false
		}
		cached, ok = entry.bind(params, src)
	} else {
		cached, ok = db.sqlPlanCache.get(sql, generation, cat, params, src)
	}
	if ok && tracker != nil {
		tracker.planCacheHits++
	}
	return cached, ok
}

func rewriteNativePgCatalogPrefix(query string) string {
	const prefix = "pg_catalog."
	if !strings.Contains(query, ".") {
		return query
	}
	var rewritten strings.Builder
	rewritten.Grow(len(query))
	inSingleQuote := false
	inDoubleQuote := false
	replaced := false
	for i := 0; i < len(query); {
		if inSingleQuote {
			rewritten.WriteByte(query[i])
			if query[i] == '\'' {
				if i+1 < len(query) && query[i+1] == '\'' {
					rewritten.WriteByte(query[i+1])
					i += 2
					continue
				}
				inSingleQuote = false
			}
			i++
			continue
		}
		if inDoubleQuote {
			rewritten.WriteByte(query[i])
			if query[i] == '"' {
				if i+1 < len(query) && query[i+1] == '"' {
					rewritten.WriteByte(query[i+1])
					i += 2
					continue
				}
				inDoubleQuote = false
			}
			i++
			continue
		}

		switch query[i] {
		case '\'':
			inSingleQuote = true
			rewritten.WriteByte(query[i])
			i++
			continue
		case '"':
			inDoubleQuote = true
			rewritten.WriteByte(query[i])
			i++
			continue
		}
		if i+len(prefix) <= len(query) && strings.EqualFold(query[i:i+len(prefix)], prefix) &&
			(i == 0 || !isSQLIdentifierByte(query[i-1])) {
			replaced = true
			i += len(prefix)
			continue
		}
		rewritten.WriteByte(query[i])
		i++
	}
	if !replaced {
		return query
	}
	return rewritten.String()
}

func isSQLIdentifierByte(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') ||
		(b >= '0' && b <= '9') || b == '_' || b == '$'
}

func updateHasVirtualJSONPredicate(src []byte, doc *parser.QueryDoc) bool {
	if doc == nil {
		return false
	}
	for i := range doc.UpdateStmts {
		where := doc.UpdateStmts[i].WhereExpr
		if where.Kind != parser.NodeKindUnknown && nodeHasJSON(src, doc, where) {
			return true
		}
	}
	return false
}

// executeVirtualMutation reuses the physical mutation planner for targets
// and RETURNING. Scalar expressions are evaluated against the original row.
func (db *Database) executeVirtualMutation(ctx context.Context, src []byte, doc *parser.QueryDoc, boundParams *optimizer.ParameterSet, legacyParams QueryParams) (*SearchResults, error) {
	cat := db.Catalog()
	if err := catalog.NewBinder(cat, src).Bind(doc); err != nil {
		return nil, fmt.Errorf("bind error: %w", err)
	}
	ctx, runtime := withSQLJSONRuntime(ctx)
	defer runtime.Free()
	ctx, err := prepareScalars(ctx, src, doc, boundParams, true)
	if err != nil {
		return nil, err
	}
	var where parser.NodeRef
	var assignments []parser.NodeRef
	scalarSet := false
	update := len(doc.UpdateStmts) == 1
	if update {
		stmt := &doc.UpdateStmts[0]
		where, assignments = stmt.WhereExpr, stmt.SetValues
		stmt.WhereExpr = parser.NodeRef{}
		for _, v := range assignments {
			switch v.Kind {
			case parser.NodeKindFunctionExpr, parser.NodeKindBinaryExpr, parser.NodeKindCaseExpr, parser.NodeKindUnaryExpr:
				if !nodeHasJSON(src, doc, v) || usesRelationalScalars(src, doc) {
					scalarSet = true
				}
			}
		}
		if scalarSet {
			stmt.SetValues = nil
		}
	} else {
		where = doc.DeleteStmts[0].WhereExpr
		doc.DeleteStmts[0].WhereExpr = parser.NodeRef{}
	}
	if where.Kind == parser.NodeKindUnknown {
		return nil, fmt.Errorf("mutation requires a WHERE clause")
	}
	opt := optimizer.NewOptimizer(cat)
	var plan *optimizer.PhysicalPlan
	if boundParams != nil {
		plan, err = opt.OptimizeWithBoundParams(doc, src, boundParams)
	} else {
		plan, err = opt.OptimizeWithParams(doc, src, legacyParams)
	}
	if update {
		doc.UpdateStmts[0].WhereExpr = where
		doc.UpdateStmts[0].SetValues = assignments
	} else {
		doc.DeleteStmts[0].WhereExpr = where
	}
	if err != nil {
		return nil, fmt.Errorf("optimize error: %w", err)
	}
	if plan == nil || update && plan.Kind != optimizer.QueryKindUpdate || !update && plan.Kind != optimizer.QueryKindDelete || plan.GraphEdgeDelete || isSystemTableName(plan.CollectionName) {
		return nil, fmt.Errorf("unsupported scalar mutation target")
	}
	col, err := db.GetCollection(plan.CollectionName)
	if err != nil {
		return nil, err
	}
	records, used, err := scalarPoint(ctx, col, doc, src, where, boundParams)
	if !used {
		records, err = recordsVisibleInContext(ctx, col)
	}
	if err != nil {
		return nil, err
	}
	e := newExecutor(db)
	rows := &SearchResults{}
	input := func(id string, meta map[string]any) virtualSQLRow {
		return virtualSQLRow{ID: id, Scopes: []virtualSQLScope{{Alias: plan.CollectionName, Values: meta}, {Alias: plan.CollectionName, Values: map[string]any{"id": id}}}}
	}
	for _, r := range records {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		matched, err := db.evalVirtualExpr(ctx, src, doc, where, input(r.ID, r.Metadata), boundParams, legacyParams)
		if err != nil {
			return nil, fmt.Errorf("WHERE row %q: %w", r.ID, err)
		}
		if matched {
			rows.Results = append(rows.Results, &SearchResult{ID: r.ID, Metadata: r.Metadata, Vector: r.Vector})
		}
	}
	rows.Total = len(rows.Results)
	if !update {
		return e.executeDeleteRows(ctx, plan, rows)
	}
	evaluate := e.evaluateUpdateMetadata
	if scalarSet {
		if len(plan.SetColumns) != len(assignments) {
			return nil, fmt.Errorf("invalid UPDATE assignments")
		}
		evaluate = func(plan *optimizer.PhysicalPlan, r *SearchResult) (map[string]any, error) {
			meta := make(map[string]any, len(assignments))
			row := input(r.ID, r.Metadata)
			for i, expr := range assignments {
				value, _, err := db.virtualExprValue(ctx, src, doc, expr, row, boundParams, legacyParams)
				if err != nil {
					return nil, err
				}
				meta[plan.SetColumns[i]] = materializeSQLJSONValue(value)
			}
			return meta, nil
		}
	}
	return e.executeUpdateRows(ctx, plan, rows, evaluate)
}

// executeComputeLeiden runs the full COMPUTE LEIDEN pipeline:
// parse → lower → resolve collection → bind → execute → materialize → SearchResults.
func (db *Database) executeComputeLeiden(ctx context.Context, src []byte, doc *parser.QueryDoc) (*SearchResults, error) {
	epoch := epochFromContext(ctx)
	if epoch == nil {
		return nil, fmt.Errorf("COMPUTE LEIDEN requires an active epoch transaction")
	}

	if len(doc.ComputeLeidenStmts) != 1 {
		return nil, fmt.Errorf("COMPUTE LEIDEN: expected 1 statement, got %d", len(doc.ComputeLeidenStmts))
	}

	// Lower AST → logical plan.
	plan, err := LowerComputeLeidenPlan(src, doc, 0)
	if err != nil {
		return nil, fmt.Errorf("lower COMPUTE LEIDEN plan: %w", err)
	}

	// Resolve collection: find the collection whose graph has labeled nodes
	// matching the seed label. For the standalone COMPUTE LEIDEN grammar,
	// the collection is not specified in the SQL text.
	if plan.Collection == "" {
		coll, err := db.resolveLeidenCollection(ctx, plan.SeedLabel)
		if err != nil {
			return nil, fmt.Errorf("resolve COMPUTE LEIDEN collection: %w", err)
		}
		plan.Collection = coll
	}

	// Bind against the active epoch.
	bound, err := epoch.BindLeidenMatchPlan(ctx, plan, "")
	if err != nil {
		return nil, fmt.Errorf("bind COMPUTE LEIDEN plan: %w", err)
	}

	// Execute.
	result, err := epoch.ExecuteBoundLeidenMatchPlan(ctx, bound)
	if err != nil {
		return nil, fmt.Errorf("execute COMPUTE LEIDEN: %w", err)
	}

	// Convert LeidenRelation rows to SearchResults.
	return leidenRelationToSearchResults(result.Relation), nil
}

// leidenRelationToSearchResults converts a LeidenRelation into the standard
// SearchResults shape. Each community row becomes one result with node_id and
// community_id in metadata, plus the propagated Leiden diagnostics.
func leidenRelationToSearchResults(rel *LeidenRelation) *SearchResults {
	if rel == nil {
		return &SearchResults{}
	}
	results := &SearchResults{
		Results: make([]*SearchResult, len(rel.Rows)),
		Total:   len(rel.Rows),
		// COMPUTE LEIDEN result columns in exact order:
		//   node_id, community_id, collection, record_id, truncated, scope, modularity
		Columns: []string{
			"node_id", "community_id", "collection", "record_id",
			"truncated", "scope", "modularity",
		},
	}
	for i, row := range rel.Rows {
		results.Results[i] = &SearchResult{
			ID:    fmt.Sprintf("%d", row.NodeID),
			Score: 1.0,
			Metadata: map[string]interface{}{
				"node_id":      row.NodeID,
				"community_id": row.CommunityID,
				"collection":   row.Collection,
				"record_id":    row.RecordID,
				"truncated":    rel.Truncated,
				"scope":        string(rel.Scope),
				"modularity":   rel.Modularity,
			},
		}
	}
	return results
}

// executeLeidenCTE executes a CTE SELECT: binds the CTE, executes the Leiden
// plan, builds the local_clusters virtual relation, and performs the JOIN
// against the outer FROM table.
func (db *Database) executeLeidenCTE(ctx context.Context, src []byte, doc *parser.QueryDoc, params *optimizer.ParameterSet) (*SearchResults, error) {
	epoch := epochFromContext(ctx)
	if epoch == nil {
		return nil, fmt.Errorf("COMPUTE LEIDEN CTE requires an active epoch transaction")
	}

	// Bind the CTE.
	bound, err := epoch.BindLeidenCTE(ctx, src, doc, 0)
	if err != nil {
		return nil, fmt.Errorf("bind CTE: %w", err)
	}

	// Execute the full pipeline: Leiden → JOIN → SearchResults.
	return epoch.ExecuteLeidenCTE(ctx, src, doc, bound, 0, params)
}

// handleEpochTransactionStmts processes transaction statements inside an epoch.
func (db *Database) handleEpochTransactionStmts(ctx context.Context, epoch *EpochTx, stmts []parser.TransactionStmt) (*SearchResults, error) {
	for _, stmt := range stmts {
		switch stmt.Kind {
		case parser.TransactionBeginEpoch:
		case parser.TransactionCommit:
			if err := epoch.Commit(ctx); err != nil {
				return nil, fmt.Errorf("COMMIT: %w", err)
			}
		case parser.TransactionRollback:
			if err := epoch.Rollback(ctx); err != nil {
				return nil, fmt.Errorf("ROLLBACK: %w", err)
			}
		case parser.TransactionSavepoint:
			if err := epoch.Savepoint(stmt.SavepointName); err != nil {
				return nil, fmt.Errorf("SAVEPOINT: %w", err)
			}
		case parser.TransactionRollbackToSavepoint:
			if err := epoch.RollbackTo(stmt.SavepointName); err != nil {
				return nil, fmt.Errorf("ROLLBACK TO SAVEPOINT: %w", err)
			}
		case parser.TransactionReleaseSavepoint:
			if err := epoch.ReleaseSavepoint(stmt.SavepointName); err != nil {
				return nil, fmt.Errorf("RELEASE SAVEPOINT: %w", err)
			}
		}
	}
	return &SearchResults{}, nil
}
