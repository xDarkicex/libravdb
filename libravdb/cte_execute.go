package libravdb

// This file contains the first relational virtual-relation executor.  A
// generic SELECT CTE is evaluated into an owned in-memory row set and joined
// directly; no temporary collection, catalog entry, graph node, or WAL record
// is created. The implementation deliberately covers the SQL shapes that can
// be represented by the current SoA parser: multiple declaration-ordered CTEs,
// projections, scalar predicates, ordering, OFFSET/LIMIT, IN subqueries, and
// uncorrelated EXISTS.

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"reflect"
	"runtime"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	apexjson "github.com/xDarkicex/apexJSON/v2"
	"github.com/xDarkicex/lexer"
	"github.com/xDarkicex/lexer/parser"
	"github.com/xDarkicex/libravdb/internal/catalog"
	"github.com/xDarkicex/libravdb/internal/optimizer"
	"github.com/xDarkicex/libravdb/internal/util"
)

type virtualSQLScope struct {
	NullGraphVertex bool
	CypherNode      uint64
	Collection      string
	Alias           string
	Values          map[string]interface{}
	Vector          []float32
}

type virtualSQLRow struct {
	ID string

	// Values is used for a single unqualified scope and for rows produced by
	// projection/aggregation. Joined execution rows use Scopes instead so an
	// alias does not require duplicating every field as "alias.column".
	Values map[string]interface{}
	Scopes []virtualSQLScope
}

type virtualColumnRequirementsContextKey struct{}

type virtualColumnRequirements map[string]map[string]struct{}

func withVirtualColumnRequirements(ctx context.Context, requirements virtualColumnRequirements) context.Context {
	if len(requirements) == 0 {
		return ctx
	}
	return context.WithValue(ctx, virtualColumnRequirementsContextKey{}, requirements)
}

func virtualRequiredColumns(ctx context.Context, alias, table string) map[string]struct{} {
	if ctx == nil {
		return nil
	}
	requirements, _ := ctx.Value(virtualColumnRequirementsContextKey{}).(virtualColumnRequirements)
	if requirements == nil {
		return nil
	}
	if fields := requirements[strings.ToLower(alias)]; fields != nil {
		return fields
	}
	return requirements[strings.ToLower(table)]
}

func addVirtualColumnRequirement(requirements virtualColumnRequirements, aliases []string, qualifier, name string) {
	name = strings.ToLower(strings.TrimSpace(name))
	if name == "" {
		return
	}
	if qualifier != "" {
		if fields := requirements[strings.ToLower(qualifier)]; fields != nil {
			fields[name] = struct{}{}
		}
		return
	}
	for _, alias := range aliases {
		requirements[alias][name] = struct{}{}
	}
}

func collectVirtualColumnRefs(src []byte, doc *parser.QueryDoc, ref parser.NodeRef, requirements virtualColumnRequirements, aliases []string, safe *bool) {
	if !*safe || doc == nil {
		return
	}
	switch ref.Kind {
	case parser.NodeKindIdentifier:
		if ref.ID < 0 || int(ref.ID) >= len(doc.Identifiers) {
			*safe = false
			return
		}
		id := &doc.Identifiers[ref.ID]
		qualifier := sourceSpan(src, id.QualStart, id.QualEnd)
		name := sourceSpan(src, id.Start, id.End)
		addVirtualColumnRequirement(requirements, aliases, qualifier, name)
	case parser.NodeKindBinaryExpr:
		if ref.ID < 0 || int(ref.ID) >= len(doc.BinaryExprs) {
			*safe = false
			return
		}
		be := doc.BinaryExprs[ref.ID]
		collectVirtualColumnRefs(src, doc, be.Left, requirements, aliases, safe)
		collectVirtualColumnRefs(src, doc, be.Right, requirements, aliases, safe)
	case parser.NodeKindVectorFunc:
		if ref.ID < 0 || int(ref.ID) >= len(doc.VectorFuncs) {
			*safe = false
			return
		}
		vf := doc.VectorFuncs[ref.ID]
		collectVirtualColumnRefs(src, doc, vf.VectorA, requirements, aliases, safe)
		collectVirtualColumnRefs(src, doc, vf.VectorB, requirements, aliases, safe)
	case parser.NodeKindGraphMetric:
		if ref.ID < 0 || int(ref.ID) >= len(doc.GraphMetrics) {
			*safe = false
			return
		}
		collectVirtualColumnRefs(src, doc, doc.GraphMetrics[ref.ID].Operand, requirements, aliases, safe)
	case parser.NodeKindUnaryExpr:
		if ref.ID < 0 || int(ref.ID) >= len(doc.UnaryExprs) {
			*safe = false
			return
		}
		collectVirtualColumnRefs(src, doc, doc.UnaryExprs[ref.ID].Expr, requirements, aliases, safe)
	case parser.NodeKindBetweenExpr:
		if ref.ID < 0 || int(ref.ID) >= len(doc.BetweenExprs) {
			*safe = false
			return
		}
		between := doc.BetweenExprs[ref.ID]
		collectVirtualColumnRefs(src, doc, between.Expr, requirements, aliases, safe)
		collectVirtualColumnRefs(src, doc, between.Lower, requirements, aliases, safe)
		collectVirtualColumnRefs(src, doc, between.Upper, requirements, aliases, safe)
	case parser.NodeKindInExpr:
		if ref.ID < 0 || int(ref.ID) >= len(doc.InExprs) {
			*safe = false
			return
		}
		in := doc.InExprs[ref.ID]
		collectVirtualColumnRefs(src, doc, in.Expr, requirements, aliases, safe)
		for i := int32(0); i < in.ListCount; i++ {
			index := in.ListStart + i
			if index < 0 || int(index) >= len(doc.Nodes) {
				*safe = false
				return
			}
			collectVirtualColumnRefs(src, doc, doc.Nodes[index], requirements, aliases, safe)
		}
		if in.HasSubquery {
			// Correlated subqueries can reference an outer scope through an
			// expression that belongs to another SELECT. Keep the conservative
			// full-row path until that dependency is analyzed separately.
			*safe = false
		}
	case parser.NodeKindCaseExpr:
		if ref.ID < 0 || int(ref.ID) >= len(doc.CaseExprs) {
			*safe = false
			return
		}
		ce := doc.CaseExprs[ref.ID]
		if operand := cypherCaseOperand(ce); operand.Kind != parser.NodeKindUnknown {
			collectVirtualColumnRefs(src, doc, operand, requirements, aliases, safe)
		}
		for i := int32(0); i < ce.WhensCount; i++ {
			index := ce.WhensStart + i
			if index < 0 || int(index) >= len(doc.CaseWhens) {
				*safe = false
				return
			}
			when := doc.CaseWhens[index]
			collectVirtualColumnRefs(src, doc, when.Condition, requirements, aliases, safe)
			collectVirtualColumnRefs(src, doc, when.Value, requirements, aliases, safe)
		}
		if ce.HasElse {
			collectVirtualColumnRefs(src, doc, ce.Else, requirements, aliases, safe)
		}
	case parser.NodeKindFunctionExpr:
		if ref.ID < 0 || int(ref.ID) >= len(doc.FunctionExprs) {
			*safe = false
			return
		}
		fn := doc.FunctionExprs[ref.ID]
		if fn.HasWindow {
			*safe = false
			return
		}
		for i := int32(0); i < fn.ArgsCount; i++ {
			index := fn.ArgsStart + i
			if index < 0 || int(index) >= len(doc.FunctionArgs) {
				*safe = false
				return
			}
			collectVirtualColumnRefs(src, doc, doc.FunctionArgs[index], requirements, aliases, safe)
		}
	case parser.NodeKindAggregateExpr:
		if ref.ID < 0 || int(ref.ID) >= len(doc.AggregateExprs) {
			*safe = false
			return
		}
		aggregate := doc.AggregateExprs[ref.ID]
		if aggregate.HasWindow {
			*safe = false
			return
		}
		collectVirtualColumnRefs(src, doc, aggregate.Expr, requirements, aliases, safe)
		collectVirtualColumnRefs(src, doc, aggregate.OrderExpr, requirements, aliases, safe)
	case parser.NodeKindCastExpr:
		if ref.ID < 0 || int(ref.ID) >= len(doc.CastExprs) {
			*safe = false
			return
		}
		collectVirtualColumnRefs(src, doc, doc.CastExprs[ref.ID].Expr, requirements, aliases, safe)
	case parser.NodeKindSubqueryExpr:
		*safe = false
	}
}

func virtualColumnRequirementsForSelect(src []byte, doc *parser.QueryDoc, stmt *parser.SelectStmt) (virtualColumnRequirements, bool) {
	if doc == nil || stmt == nil || stmt.CTEsCount > 0 {
		return nil, false
	}
	requirements := make(virtualColumnRequirements)
	aliases := make([]string, 0, 1+len(stmt.Joins))
	addTable := func(ref parser.NodeRef, start, end, aliasStart, aliasEnd uint32) bool {
		if ref.Kind != parser.NodeKindUnknown && ref.Kind != parser.NodeKindTableExpr {
			return false
		}
		if start >= end || end > uint32(len(src)) {
			return false
		}
		table := strings.ToLower(sourceSpan(src, start, end))
		alias := table
		if aliasEnd > aliasStart {
			alias = strings.ToLower(sourceSpan(src, aliasStart, aliasEnd))
		}
		if table == "" || alias == "" {
			return false
		}
		if _, exists := requirements[alias]; !exists {
			requirements[alias] = map[string]struct{}{"id": {}}
			aliases = append(aliases, alias)
		}
		return true
	}
	if stmt.FromTable.Kind != parser.NodeKindTableExpr || stmt.FromTable.ID < 0 || int(stmt.FromTable.ID) >= len(doc.TableExprs) {
		return nil, false
	}
	from := &doc.TableExprs[stmt.FromTable.ID]
	if from.IsDerived || from.IsFunction || !addTable(stmt.FromTable, from.Start, from.End, from.Alias, from.AliasEnd) {
		return nil, false
	}
	for i := range stmt.Joins {
		join := &stmt.Joins[i]
		if join.Derived.Kind == parser.NodeKindTableExpr {
			return nil, false
		}
		if join.IsFunction || join.MatchPath.Kind == parser.NodeKindMatchPath {
			continue
		}
		if join.TableEnd <= join.TableStart || !addTable(parser.NodeRef{Kind: parser.NodeKindTableExpr}, join.TableStart, join.TableEnd, join.Alias, join.AliasEnd) {
			return nil, false
		}
	}
	safe := true
	for i := int32(0); i < stmt.ProjectionsCount; i++ {
		projection := doc.Projections[stmt.ProjectionsStart+i]
		if projection.Star {
			return nil, false
		}
		collectVirtualColumnRefs(src, doc, projection.Expr, requirements, aliases, &safe)
	}
	collectVirtualColumnRefs(src, doc, stmt.WhereExpr, requirements, aliases, &safe)
	collectVirtualColumnRefs(src, doc, stmt.HavingExpr, requirements, aliases, &safe)
	collectVirtualColumnRefs(src, doc, stmt.OrderBy, requirements, aliases, &safe)
	for _, term := range stmt.OrderTerms {
		collectVirtualColumnRefs(src, doc, term.Expr, requirements, aliases, &safe)
	}
	for _, ref := range stmt.GroupBy {
		collectVirtualColumnRefs(src, doc, ref, requirements, aliases, &safe)
	}
	for i := range stmt.Joins {
		join := &stmt.Joins[i]
		collectVirtualColumnRefs(src, doc, join.OnExpr, requirements, aliases, &safe)
		if join.IsFunction {
			collectVirtualColumnRefs(src, doc, join.Function, requirements, aliases, &safe)
		}
	}
	if !safe {
		return nil, false
	}
	return requirements, true
}

func (row virtualSQLRow) lookup(qualifier, name string) (interface{}, bool) {
	if qualifier != "" {
		if value, ok := row.lookupQualified(qualifier, name); ok {
			return value, true
		}
	}
	for _, scope := range row.Scopes {
		if value, ok := lookupVirtualMapValue(scope.Values, name); ok {
			return value, true
		}
	}
	if value, ok := lookupVirtualMapValue(row.Values, name); ok {
		return value, true
	}
	return nil, false
}

func (row virtualSQLRow) lookupQualified(qualifier, name string) (interface{}, bool) {
	for _, scope := range row.Scopes {
		if strings.EqualFold(scope.Alias, qualifier) {
			if value, ok := lookupVirtualMapValue(scope.Values, name); ok {
				return value, true
			}
		}
	}
	return lookupVirtualMapValue(row.Values, qualifier+"."+name)
}

func lookupVirtualMapValue(values map[string]interface{}, name string) (interface{}, bool) {
	if values == nil {
		return nil, false
	}
	if value, ok := values[name]; ok {
		return value, true
	}
	for key, value := range values {
		if strings.EqualFold(key, name) {
			return value, true
		}
	}
	return nil, false
}

// forEachVisibleVirtualValue enumerates the same unqualified visible fields
// that the legacy merged map exposed. Earlier scopes win on duplicate keys,
// matching mergeVirtualRows' previous left-side precedence.
func (row virtualSQLRow) forEachVisibleVirtualValue(fn func(string, interface{})) {
	if len(row.Scopes) == 0 {
		for key, value := range row.Values {
			fn(key, value)
		}
		return
	}
	for scopeIndex, scope := range row.Scopes {
		for key, value := range scope.Values {
			duplicate := false
			for priorIndex := 0; priorIndex < scopeIndex && !duplicate; priorIndex++ {
				_, duplicate = lookupVirtualMapValue(row.Scopes[priorIndex].Values, key)
			}
			if !duplicate {
				fn(key, value)
			}
		}
	}
}

func (row virtualSQLRow) visibleVirtualKeys() []string {
	keys := make([]string, 0)
	row.forEachVisibleVirtualValue(func(key string, _ interface{}) {
		keys = append(keys, key)
	})
	return keys
}

func cloneVisibleVirtualValues(row virtualSQLRow) map[string]interface{} {
	if len(row.Scopes) == 0 {
		return cloneMetadata(row.Values)
	}
	values := make(map[string]interface{})
	row.forEachVisibleVirtualValue(func(key string, value interface{}) {
		values[key] = value
	})
	return cloneMetadata(values)
}

// cloneMetadataForVirtualColumns keeps the source-row contract owned while
// avoiding work for metadata fields that cannot be observed by a provably
// simple SELECT. A nil requirement set means that the caller must preserve
// the existing full-row behavior.
func cloneMetadataForVirtualColumns(metadata map[string]interface{}, required map[string]struct{}) map[string]interface{} {
	if required == nil {
		return cloneMetadata(metadata)
	}
	values := make(map[string]interface{}, len(required))
	for key, value := range metadata {
		if _, ok := required[strings.ToLower(key)]; !ok {
			continue
		}
		values[key] = cloneMetadataValue(value)
	}
	return values
}

type virtualCTEEnv map[string][]virtualSQLRow

type virtualCTEContextKey struct{}

type sqlJSONRuntimeContextKey struct{}

var sqlJSONDecoderPool sync.Pool

type sqlJSONRuntime struct {
	decoders []*apexjson.Decoder
}

func withSQLJSONRuntime(ctx context.Context) (context.Context, *sqlJSONRuntime) {
	runtime := &sqlJSONRuntime{}
	return context.WithValue(ctx, sqlJSONRuntimeContextKey{}, runtime), runtime
}

func sqlJSONRuntimeFromContext(ctx context.Context) *sqlJSONRuntime {
	if ctx == nil {
		return nil
	}
	runtime, _ := ctx.Value(sqlJSONRuntimeContextKey{}).(*sqlJSONRuntime)
	return runtime
}

func getSQLJSONDecoder() (*apexjson.Decoder, error) {
	if dec, ok := sqlJSONDecoderPool.Get().(*apexjson.Decoder); ok {
		return dec, nil
	}
	dec, err := apexjson.NewDecoder()
	if err == nil {
		// sync.Pool can evict a decoder at any GC. Its off-heap tape needs explicit release.
		runtime.SetFinalizer(dec, (*apexjson.Decoder).Free)
	}
	return dec, err
}

func putSQLJSONDecoder(dec *apexjson.Decoder) {
	if dec != nil {
		dec.Reset()
		sqlJSONDecoderPool.Put(dec)
	}
}

func (runtime *sqlJSONRuntime) parse(raw []byte) (sqlLazyJSONValue, bool) {
	if runtime == nil {
		return lazyJSONDocument(raw)
	}
	decoder, err := getSQLJSONDecoder()
	if err != nil {
		return sqlLazyJSONValue{}, false
	}
	if err := decoder.Parse(raw); err != nil {
		putSQLJSONDecoder(decoder)
		return sqlLazyJSONValue{}, false
	}
	root := decoder.Root()
	runtime.decoders = append(runtime.decoders, decoder)
	return sqlLazyJSONValue{raw: raw, decoder: decoder, value: root, decoderRoot: true}, true
}

func (runtime *sqlJSONRuntime) Free() {
	if runtime == nil {
		return
	}
	for _, decoder := range runtime.decoders {
		putSQLJSONDecoder(decoder)
	}
	runtime.decoders = nil
}

type virtualCTEState struct {
	env    virtualCTEEnv
	config *SessionConfig
}

func withVirtualCTEs(ctx context.Context, env virtualCTEEnv, config *SessionConfig) context.Context {
	return context.WithValue(ctx, virtualCTEContextKey{}, virtualCTEState{env: env, config: config})
}

func virtualCTEsFromContext(ctx context.Context) virtualCTEEnv {
	if ctx == nil {
		return nil
	}
	state, _ := ctx.Value(virtualCTEContextKey{}).(virtualCTEState)
	return state.env
}

func virtualSessionConfigFromContext(ctx context.Context) *SessionConfig {
	if ctx == nil {
		return nil
	}
	state, _ := ctx.Value(virtualCTEContextKey{}).(virtualCTEState)
	return state.config
}

func virtualCTEName(name string) string { return strings.ToLower(strings.TrimSpace(name)) }

func rootSelectIndex(doc *parser.QueryDoc) int {
	for i := len(doc.Nodes) - 1; i >= 0; i-- {
		if doc.Nodes[i].Kind == parser.NodeKindSelectStmt {
			return int(doc.Nodes[i].ID)
		}
	}
	if len(doc.SelectStmts) == 0 {
		return -1
	}
	return len(doc.SelectStmts) - 1
}

func selectHasDerivedRelation(doc *parser.QueryDoc, stmt *parser.SelectStmt) bool {
	if stmt == nil {
		return false
	}
	if stmt.FromTable.Kind == parser.NodeKindTableExpr && stmt.FromTable.ID >= 0 && int(stmt.FromTable.ID) < len(doc.TableExprs) && doc.TableExprs[stmt.FromTable.ID].IsDerived {
		return true
	}
	for i := range stmt.Joins {
		if stmt.Joins[i].Derived.Kind == parser.NodeKindTableExpr {
			return true
		}
	}
	return false
}

func (db *Database) executeGenericCTE(ctx context.Context, src []byte, doc *parser.QueryDoc, params *optimizer.ParameterSet, legacy QueryParams, config *SessionConfig) (*SearchResults, error) {
	ctx, jsonRuntime := withSQLJSONRuntime(ctx)
	defer jsonRuntime.Free()
	root := rootSelectIndex(doc)
	if root < 0 || root >= len(doc.SelectStmts) {
		return nil, fmt.Errorf("generic CTE has no outer SELECT")
	}
	outer := &doc.SelectStmts[root]
	if outer.CTEsCount <= 0 || outer.CTEsStart < 0 || outer.CTEsStart+outer.CTEsCount > int32(len(doc.CTEs)) {
		return nil, fmt.Errorf("invalid CTE range")
	}
	cteCtx, err := db.evaluateQueryCTEs(ctx, src, doc, outer, params, legacy, config)
	if err != nil {
		return nil, err
	}
	if outer.SetOp != parser.SetOpNone {
		return db.mixedUnion(cteCtx, src, doc, outer, params, legacy)
	}
	rows, columns, err := db.evaluateVirtualSelectRows(cteCtx, src, doc, outer, nil, params, legacy)
	if err != nil {
		return nil, err
	}
	return db.finishOrderedVirtualSelect(cteCtx, src, doc, outer, rows, columns, params, legacy)
}

func (db *Database) evaluateQueryCTEs(ctx context.Context, src []byte, doc *parser.QueryDoc, outer *parser.SelectStmt, params *optimizer.ParameterSet, legacy QueryParams, config *SessionConfig) (context.Context, error) {
	env := make(virtualCTEEnv, outer.CTEsCount)
	cteCtx := withVirtualCTEs(ctx, env, config)
	for i := int32(0); i < outer.CTEsCount; i++ {
		cte := &doc.CTEs[outer.CTEsStart+i]
		name := sourceSpan(src, cte.NameStart, cte.NameEnd)
		if cte.Body.Kind != parser.NodeKindSelectStmt || cte.Body.ID < 0 || int(cte.Body.ID) >= len(doc.SelectStmts) {
			return nil, fmt.Errorf("CTE %q is not a relational SELECT", name)
		}
		bodyStmt := &doc.SelectStmts[cte.Body.ID]
		if histories, _ := ctx.Value(graphHistoryKey{}).(graphHistoryRows); histories != nil {
			if materialized, ok := histories[bodyStmt]; ok {
				env[virtualCTEName(name)] = materialized
				continue
			}
		}
		var rows []virtualSQLRow
		var err error
		if cte.Recursive {
			rows, err = db.evaluateRecursiveCTE(cteCtx, src, doc, bodyStmt, virtualCTEName(name), params, legacy)
		} else {
			rows, _, err = db.virtualRelationRows(cteCtx, src, doc, bodyStmt, nil, params, legacy)
		}
		if err != nil {
			return nil, fmt.Errorf("execute CTE %q: %w", name, err)
		}
		env[virtualCTEName(name)] = rows
	}
	return cteCtx, nil
}

const maxRecursiveCTEIterations = 10000

func (db *Database) evaluateRecursiveCTE(ctx context.Context, src []byte, doc *parser.QueryDoc, stmt *parser.SelectStmt, name string, params *optimizer.ParameterSet, legacy QueryParams) ([]virtualSQLRow, error) {
	if stmt.SetOp != parser.SetOpUnion || stmt.UnionNext.Kind != parser.NodeKindSelectStmt {
		return nil, fmt.Errorf("recursive CTE %q requires UNION or UNION ALL", name)
	}
	anchor, _, err := db.evaluateVirtualSelectRows(ctx, src, doc, stmt, nil, params, legacy)
	if err != nil {
		return nil, fmt.Errorf("recursive CTE %q anchor: %w", name, err)
	}
	env := virtualCTEsFromContext(ctx)
	if env == nil {
		return nil, fmt.Errorf("recursive CTE %q has no evaluation environment", name)
	}
	accumulated := make([]virtualSQLRow, 0, len(anchor))
	working := append([]virtualSQLRow(nil), anchor...)
	seen := make(map[string]struct{}, len(anchor))
	for _, row := range anchor {
		key := virtualRowKey(row)
		if !stmt.SetOpAll {
			if _, exists := seen[key]; exists {
				continue
			}
			seen[key] = struct{}{}
		}
		accumulated = append(accumulated, row)
	}
	branch := &doc.SelectStmts[stmt.UnionNext.ID]
	for iteration := 0; ; iteration++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		maxIterations := maxRecursiveCTEIterations
		if config := virtualSessionConfigFromContext(ctx); config != nil && config.MaxRecursionDepth > 0 && uint32(maxIterations) > config.MaxRecursionDepth {
			maxIterations = int(config.MaxRecursionDepth)
		}
		if iteration >= maxIterations {
			return nil, fmt.Errorf("recursive CTE %q exceeded %d iterations", name, maxIterations)
		}
		// SQL recursive evaluation feeds only the previous iteration's working
		// set into the recursive term; the accumulated result is output state,
		// not the next join input. This prevents tree edges from being replayed
		// once for every ancestor while preserving UNION ALL multiplicity.
		env[name] = working
		delta, _, err := db.evaluateVirtualSelectRows(ctx, src, doc, branch, nil, params, legacy)
		if err != nil {
			return nil, fmt.Errorf("recursive CTE %q step %d: %w", name, iteration+1, err)
		}
		if len(delta) == 0 {
			break
		}
		nextWorking := make([]virtualSQLRow, 0, len(delta))
		added := 0
		for _, row := range delta {
			if !stmt.SetOpAll {
				key := virtualRowKey(row)
				if _, exists := seen[key]; exists {
					continue
				}
				seen[key] = struct{}{}
			}
			accumulated = append(accumulated, row)
			nextWorking = append(nextWorking, row)
			added++
		}
		working = nextWorking
		if !stmt.SetOpAll && added == 0 {
			break
		}
	}
	return accumulated, nil
}

func virtualRowKey(row virtualSQLRow) string {
	keys := row.visibleVirtualKeys()
	sort.Strings(keys)
	var b strings.Builder
	for _, key := range keys {
		value, _ := row.lookup("", key)
		valueText := fmt.Sprintf("%T:%v", value, value)
		b.WriteString(strconv.Itoa(len(key)))
		b.WriteByte(':')
		b.WriteString(key)
		b.WriteString(strconv.Itoa(len(valueText)))
		b.WriteByte(':')
		b.WriteString(valueText)
		b.WriteByte('|')
	}
	return b.String()
}

// executeSubquerySelect evaluates SELECT statements containing subqueries
// against epoch-visible virtual rows. Unlike the old membership-only path,
// this keeps the current outer row in scope, so correlated IN/EXISTS and
// scalar subqueries use the same AST without rewriting SQL text.
func (db *Database) executeSubquerySelect(ctx context.Context, src []byte, doc *parser.QueryDoc, params *optimizer.ParameterSet, legacy QueryParams) (*SearchResults, error) {
	ctx, jsonRuntime := withSQLJSONRuntime(ctx)
	defer jsonRuntime.Free()
	root := rootSelectIndex(doc)
	if root < 0 || root >= len(doc.SelectStmts) {
		return nil, fmt.Errorf("subquery query has no outer SELECT")
	}
	stmt := &doc.SelectStmts[root]
	if usesRelationalScalars(src, doc) {
		var err error
		// Reject invalid bounds before evaluating rows. The virtual executor
		// otherwise interprets an invalid parameter as an omitted clause.
		if stmt.LimitExpr.Kind != parser.NodeKindUnknown && virtualClauseInt(doc, src, stmt.Limit, stmt.LimitExpr, params) < 0 {
			return nil, fmt.Errorf("LIMIT must be a non-negative integer")
		}
		if stmt.OffsetExpr.Kind != parser.NodeKindUnknown && virtualClauseInt(doc, src, stmt.Offset, stmt.OffsetExpr, params) < 0 {
			return nil, fmt.Errorf("OFFSET must be a non-negative integer")
		}
		ctx, err = prepareScalars(ctx, src, doc, params, false)
		if err != nil {
			return nil, err
		}
		if len(doc.SelectStmts) == 1 && len(doc.CTEs) == 0 && !virtualSelectHasWindow(doc, stmt) && !virtualSelectHasJSON(src, doc, stmt) {
			if err := catalog.NewBinder(db.Catalog(), src).Bind(doc); err != nil {
				return nil, fmt.Errorf("bind error: %w", err)
			}
		}
	}
	if stmt.SetOp != parser.SetOpNone {
		return db.mixedUnion(ctx, src, doc, stmt, params, legacy)
	}
	if result, handled, err := db.tryExecuteGraphSemijoin(ctx, src, doc, stmt, params, legacy); handled {
		return result, err
	}
	rows, columns, err := db.evaluateVirtualSelectRows(ctx, src, doc, stmt, nil, params, legacy)
	if err != nil {
		return nil, err
	}
	return db.finishOrderedVirtualSelect(ctx, src, doc, stmt, rows, columns, params, legacy)
}

func (db *Database) finishOrderedVirtualSelect(ctx context.Context, src []byte, doc *parser.QueryDoc, stmt *parser.SelectStmt, rows []virtualSQLRow, columns []string, params *optimizer.ParameterSet, legacy QueryParams) (*SearchResults, error) {
	var err error
	if len(stmt.OrderTerms) > 1 || (scalarPlan(ctx, doc) != nil && len(stmt.OrderTerms) > 0) {
		// Plain SELECT sorts with access to the source row in projectVirtualRows.
		if len(stmt.GroupBy) > 0 || virtualSelectHasAggregate(doc, stmt) || virtualSelectHasWindow(doc, stmt) {
			rows, err = applyGroupedCypherOrderTerms(ctx, src, doc, stmt.OrderTerms, rows, params, legacy, db)
			if err != nil {
				return nil, err
			}
		}
		ordered := *stmt
		ordered.OrderBy = parser.NodeRef{}
		stmt = &ordered
	}
	return finishVirtualRows(db, doc, src, stmt, rows, columns, params), nil
}

func firstVirtualValue(row virtualSQLRow, columns []string) (interface{}, bool) {
	if len(columns) > 0 {
		value, ok := row.lookup("", columns[0])
		if ok {
			return value, true
		}
	}
	var first interface{}
	found := false
	row.forEachVisibleVirtualValue(func(_ string, value interface{}) {
		if !found {
			first = value
			found = true
		}
	})
	if found {
		return first, true
	}
	return nil, false
}

// A direct ORDER BY distance needs both operand bindings, which disappear
// at projection. Resolve sibling sort aliases to their expressions too.
func orderByBoundScore(doc *parser.QueryDoc, stmt *parser.SelectStmt) bool {
	for _, term := range stmt.OrderTerms {
		if term.Expr.Kind == parser.NodeKindVectorFunc || containsVectorScore(doc, term.Expr, true) {
			return true
		}
	}
	return false
}

func boundOrderTerms(src []byte, doc *parser.QueryDoc, stmt *parser.SelectStmt) []parser.OrderTerm {
	terms := append([]parser.OrderTerm(nil), stmt.OrderTerms...)
	for i, term := range terms {
		if term.Expr.Kind != parser.NodeKindIdentifier {
			continue
		}
		id := doc.Identifiers[term.Expr.ID]
		if id.QualEnd > id.QualStart {
			continue
		}
		for _, p := range doc.Projections[stmt.ProjectionsStart : stmt.ProjectionsStart+stmt.ProjectionsCount] {
			if p.AliasEnd > p.Alias && strings.EqualFold(sourceSpan(src, p.Alias, p.AliasEnd), sourceSpan(src, id.Start, id.End)) {
				terms[i].Expr = p.Expr
				break
			}
		}
	}
	return terms
}

// evaluateVirtualSelectRows evaluates a relational SELECT into owned rows.
// It is intentionally separate from the catalog executor: derived tables and
// correlated subqueries are query-local virtual relations, so they must not
// create collections, graph nodes, or WAL records. Physical source rows still
// come from recordsVisibleInContext, preserving epoch and snapshot visibility.
func (db *Database) evaluateVirtualSelectRows(ctx context.Context, src []byte, doc *parser.QueryDoc, stmt *parser.SelectStmt, outer *virtualSQLRow, params *optimizer.ParameterSet, legacy QueryParams) ([]virtualSQLRow, []string, error) {
	if stmt == nil {
		return nil, nil, fmt.Errorf("nil virtual SELECT")
	}
	if requirements, ok := virtualColumnRequirementsForSelect(src, doc, stmt); ok && mixedGraphReadFrom(ctx) == nil {
		ctx = withVirtualColumnRequirements(ctx, requirements)
	}

	var rows []virtualSQLRow
	var usedIndex bool
	var err error
	if mixedGraphReadFrom(ctx) == nil {
		rows, usedIndex, err = db.virtualIndexedSourceRows(ctx, src, doc, stmt, outer, params, legacy)
	}
	if !usedIndex {
		rows, err = db.virtualSourceRowsForSelect(ctx, src, doc, stmt.FromTable, outer, params, legacy, stmt)
	}
	if err != nil {
		return nil, nil, err
	}

	for i := range stmt.Joins {
		join := &stmt.Joins[i]
		// JOIN MATCH has no relational right-hand table in the AST. Its right
		// side is produced from the left row's graph node, so it follows the
		// same per-left-row evaluation path as a correlated derived relation.
		graphMatch := join.MatchPath.Kind == parser.NodeKindMatchPath
		correlatedDerived := graphMatch || join.Derived.Kind == parser.NodeKindTableExpr || join.IsFunction
		if correlatedDerived && (join.Type == parser.JoinRight || join.Type == parser.JoinFull) {
			if graphMatch {
				return nil, nil, fmt.Errorf("graph JOIN MATCH supports INNER, LEFT, and CROSS JOIN only")
			}
			return nil, nil, fmt.Errorf("correlated derived tables support INNER, LEFT, and CROSS JOIN only")
		}
		var right []virtualSQLRow
		if !correlatedDerived {
			var err error
			right, err = db.virtualJoinRows(ctx, src, doc, stmt, join, outer, params, legacy)
			if err != nil {
				return nil, nil, err
			}
		}
		var lookup *mixedJoinLookup
		if !correlatedDerived && outer == nil {
			lookup, err = indexMixedJoin(ctx, src, doc, join, rows, right)
			if err != nil {
				return nil, nil, err
			}
		}
		next := make([]virtualSQLRow, 0, len(rows))
		matchedRight := make([]bool, len(right))
		for _, left := range rows {
			currentRight := right
			if correlatedDerived {
				var err error
				currentRight, err = db.virtualJoinRows(ctx, src, doc, stmt, join, &left, params, legacy)
				if err != nil {
					return nil, nil, err
				}
			}
			matched := false
			n := len(currentRight)
			var positions []int
			if lookup != nil {
				if err := mixedGraphReadFrom(ctx).charge(ctx, 1); err != nil {
					return nil, nil, err
				}
				positions = lookup.matches(left)
				n = len(positions)
			}
			for pos := range n {
				j := pos
				if lookup != nil {
					j = positions[pos]
				}
				if runtime := mixedGraphReadFrom(ctx); runtime != nil {
					if err := runtime.charge(ctx, 1); err != nil {
						return nil, nil, err
					}
				}
				merged := mergeVirtualRows(left, currentRight[j])
				// A graph MATCH relation has already applied its join condition
				// while traversing from the left row. Unlike a relational derived
				// table, it does not require an additional ON expression.
				ok := join.Type == parser.JoinCross || graphMatch && (mixedGraphReadFrom(ctx) == nil || join.OnExpr.Kind == parser.NodeKindUnknown)
				if !ok && join.OnExpr.Kind != parser.NodeKindUnknown {
					var evalErr error
					ok, evalErr = db.evalVirtualExpr(ctx, src, doc, join.OnExpr, merged, params, legacy)
					if evalErr != nil {
						return nil, nil, evalErr
					}
				}
				if !ok {
					continue
				}
				matched = true
				if !correlatedDerived {
					matchedRight[j] = true
				}
				next = append(next, merged)
			}
			if !matched && (join.Type == parser.JoinLeft || join.Type == parser.JoinFull) {
				if graphMatch && mixedGraphReadFrom(ctx) != nil && len(currentRight) > 0 {
					left = nullExtendMixedGraphJoin(left, currentRight[0])
				}
				next = append(next, left)
			}
		}
		if !correlatedDerived && (join.Type == parser.JoinRight || join.Type == parser.JoinFull) {
			for j := range right {
				if matchedRight[j] {
					continue
				}
				next = append(next, right[j])
			}
		}
		rows = next
	}

	filtered := make([]virtualSQLRow, 0, len(rows))
	for _, row := range rows {
		if stmt.WhereExpr.Kind != parser.NodeKindUnknown {
			ok, err := db.evalVirtualExpr(ctx, src, doc, stmt.WhereExpr, row, params, legacy)
			if err != nil {
				return nil, nil, err
			}
			if !ok {
				continue
			}
		}
		filtered = append(filtered, row)
	}

	if orderByBoundScore(doc, stmt) && !virtualSelectHasWindow(doc, stmt) {
		filtered, err = applyGroupedCypherOrderTerms(ctx, src, doc, boundOrderTerms(src, doc, stmt), filtered, params, legacy, db)
		if err != nil {
			return nil, nil, err
		}
	}
	projected, columns, err := db.projectVirtualRows(ctx, src, doc, stmt, filtered, params, legacy)
	if err != nil {
		return nil, nil, err
	}
	return projected, columns, nil
}

func (db *Database) virtualIndexedSourceRows(ctx context.Context, src []byte, doc *parser.QueryDoc, stmt *parser.SelectStmt, outer *virtualSQLRow, params *optimizer.ParameterSet, legacy QueryParams) ([]virtualSQLRow, bool, error) {
	if outer != nil || stmt == nil || stmt.FromTable.Kind != parser.NodeKindTableExpr || stmt.FromTable.ID < 0 || int(stmt.FromTable.ID) >= len(doc.TableExprs) {
		return nil, false, nil
	}
	t := &doc.TableExprs[stmt.FromTable.ID]
	if t.IsFunction || t.IsDerived || t.Temporal || t.TemporalLSN || t.TemporalRange {
		return nil, false, nil
	}
	table := sourceSpan(src, t.Start, t.End)
	if _, cte := virtualCTEsFromContext(ctx)[virtualCTEName(table)]; cte {
		return nil, false, nil
	}
	col, err := db.GetCollection(table)
	if err != nil {
		return nil, false, err
	}
	alias := sourceSpan(src, t.Alias, t.AliasEnd)
	if alias == "" {
		alias = table
	}
	required := virtualRequiredColumns(ctx, alias, table)
	if scalarPlan(ctx, doc) != nil && len(stmt.Joins) == 0 {
		records, used, err := scalarPoint(ctx, col, doc, src, stmt.WhereExpr, params)
		if !used {
			records, used, err = db.expressionRows(ctx, col, doc, src, stmt.WhereExpr, params, legacy)
		}
		if used {
			if err != nil || len(records) == 0 {
				return nil, true, err
			}
			rows := make([]virtualSQLRow, 0, len(records))
			for _, r := range records {
				values := cloneMetadataForVirtualColumns(r.Metadata, required)
				if values == nil {
					values = make(map[string]any)
				}
				values["id"] = r.ID
				if len(r.Vector) > 0 {
					if name := db.vectorColumnName(table); name != "" {
						values[name] = r.Vector
					}
				}
				row := virtualSQLRow{ID: r.ID, Values: values}
				qualifyVirtualRow(&row, alias)
				rows = append(rows, row)
			}
			return rows, true, nil
		}
	}
	if column, operator, valueRef, ok := virtualJSONContainmentPredicate(src, doc, stmt.WhereExpr); ok {
		value, valueOK, err := db.virtualExprValue(ctx, src, doc, valueRef, virtualSQLRow{}, params, legacy)
		if err != nil {
			return nil, true, err
		}
		if !valueOK {
			return []virtualSQLRow{}, true, nil
		}
		records, used, err := col.lookupJSONContainment(ctx, column, operator, value)
		if err != nil || !used {
			return nil, used, err
		}
		rows := make([]virtualSQLRow, 0, len(records))
		for _, record := range records {
			values := cloneMetadataForVirtualColumns(record.Metadata, required)
			if values == nil {
				values = make(map[string]interface{})
			}
			values["id"] = record.ID
			row := virtualSQLRow{ID: record.ID, Values: values}
			qualifyVirtualRow(&row, alias)
			rows = append(rows, row)
		}
		return rows, true, nil
	}
	column, path, textResult, valueRef, ok := virtualJSONIndexPredicate(src, doc, stmt.WhereExpr)
	if !ok {
		return nil, false, nil
	}
	value, valueOK, err := db.virtualExprValue(ctx, src, doc, valueRef, virtualSQLRow{}, params, legacy)
	if err != nil {
		return nil, true, err
	}
	if !valueOK {
		return []virtualSQLRow{}, true, nil
	}
	var records []Record
	var used bool
	if epochFromContext(ctx) != nil || transactionFromContext(ctx) != nil {
		records, used, err = col.lookupVisibleJSONOverlay(ctx, column, path, textResult, value)
	} else {
		records, used, err = col.lookupIndexedJSON(ctx, column, path, textResult, value)
	}
	if err != nil || !used {
		return nil, used, err
	}
	rows := make([]virtualSQLRow, 0, len(records))
	for _, record := range records {
		values := cloneMetadataForVirtualColumns(record.Metadata, required)
		if values == nil {
			values = make(map[string]interface{})
		}
		values["id"] = record.ID
		if vectorColumn := db.vectorColumnName(table); vectorColumn != "" && len(record.Vector) > 0 {
			values[vectorColumn] = cloneVector(record.Vector)
		}
		row := virtualSQLRow{ID: record.ID, Values: values}
		qualifyVirtualRow(&row, alias)
		rows = append(rows, row)
	}
	return rows, true, nil
}

func virtualJSONContainmentPredicate(src []byte, doc *parser.QueryDoc, ref parser.NodeRef) (string, lexer.Kind, parser.NodeRef, bool) {
	if doc == nil || ref.Kind != parser.NodeKindBinaryExpr || ref.ID < 0 || int(ref.ID) >= len(doc.BinaryExprs) {
		return "", 0, parser.NodeRef{}, false
	}
	be := doc.BinaryExprs[ref.ID]
	operator := lexer.Kind(be.Operator)
	if operator != lexer.KindJSONContains && operator != lexer.KindJSONContainedBy && operator != lexer.KindJSONExists {
		return "", 0, parser.NodeRef{}, false
	}
	if be.Left.Kind != parser.NodeKindIdentifier || be.Left.ID < 0 || int(be.Left.ID) >= len(doc.Identifiers) {
		return "", 0, parser.NodeRef{}, false
	}
	id := doc.Identifiers[be.Left.ID]
	return sourceSpan(src, id.Start, id.End), operator, be.Right, true
}

func (db *Database) virtualSourceRows(ctx context.Context, src []byte, doc *parser.QueryDoc, ref parser.NodeRef, outer *virtualSQLRow, params *optimizer.ParameterSet, legacy QueryParams) ([]virtualSQLRow, error) {
	return db.virtualSourceRowsForSelect(ctx, src, doc, ref, outer, params, legacy, nil)
}

func (db *Database) virtualSourceRowsForSelect(ctx context.Context, src []byte, doc *parser.QueryDoc, ref parser.NodeRef, outer *virtualSQLRow, params *optimizer.ParameterSet, legacy QueryParams, stmt *parser.SelectStmt) ([]virtualSQLRow, error) {
	if ref.Kind == parser.NodeKindUnknown {
		values := make(map[string]interface{})
		if outer != nil {
			values = cloneVisibleVirtualValues(*outer)
		}
		return []virtualSQLRow{{Values: values}}, nil
	}
	if ref.Kind == parser.NodeKindGraphTable && mixedGraphReadFrom(ctx) != nil {
		return db.mixedGraphSourceRows(ctx, src, doc, ref, outer, params, legacy)
	}
	if ref.Kind != parser.NodeKindTableExpr || ref.ID < 0 || int(ref.ID) >= len(doc.TableExprs) {
		return nil, fmt.Errorf("virtual SELECT requires a relational table source")
	}
	t := &doc.TableExprs[ref.ID]
	if t.TemporalRange {
		return db.temporalRangeRows(ctx, src, doc, t, params, temporalProjection(src, doc, stmt, params), temporalStringFilter(ctx, src, doc, stmt, "id", params))
	}
	if t.IsFunction {
		if t.Function.Kind != parser.NodeKindFunctionExpr || t.Function.ID < 0 || int(t.Function.ID) >= len(doc.FunctionExprs) {
			return nil, fmt.Errorf("invalid table function reference")
		}
		fn := doc.FunctionExprs[t.Function.ID]
		args := make([]interface{}, 0, fn.ArgsCount)
		for i := int32(0); i < fn.ArgsCount; i++ {
			if fn.ArgsStart+i < 0 || int(fn.ArgsStart+i) >= len(doc.FunctionArgs) {
				return nil, fmt.Errorf("invalid table function argument reference")
			}
			functionRow := virtualSQLRow{}
			if outer != nil {
				functionRow = *outer
			}
			value, ok, err := db.virtualExprValue(ctx, src, doc, doc.FunctionArgs[fn.ArgsStart+i], functionRow, params, legacy)
			if err != nil {
				return nil, err
			}
			if !ok {
				return nil, fmt.Errorf("table function argument is unavailable")
			}
			args = append(args, value)
		}
		name := strings.ToUpper(sourceSpan(src, fn.NameStart, fn.NameEnd))
		switch name {
		case "GRAPH_SEMIJOIN", "CAUSAL_DAG", "TEMPORAL_REACH", "TEMPORAL_HOP_COUNTS", "TEMPORAL_COUNTS", "CAUSAL_COMPACT", "TEMPORAL_PATHS", "CAUSAL_LINEAGE", "VALID_AT", "TEMPORAL_STATS", "IMPACT_AT", "EVENT_PATTERN", "TEMPORAL_ROUTES", "GRAPH_REACH", "GRAPH_METRICS":
			var rows []virtualSQLRow
			var err error
			if name == "GRAPH_SEMIJOIN" {
				rows, err = db.virtualGraphSemijoinRelationRows(ctx, args)
			} else {
				projection := temporalProjection(src, doc, stmt, params)
				if name == "TEMPORAL_PATHS" || name == "CAUSAL_LINEAGE" {
					projection.reduction = planWalkReduction(src, doc, stmt, t)
				}
				if name == "CAUSAL_LINEAGE" {
					projection.target = temporalStringFilter(ctx, src, doc, stmt, "target", nil)
				}
				rows, err = db.temporalRelation(ctx, name, args, projection)
			}
			if err != nil {
				return nil, err
			}
			alias := sourceSpan(src, t.Alias, t.AliasEnd)
			if alias != "" {
				for i := range rows {
					qualifyVirtualRow(&rows[i], alias)
				}
			}
			return rows, nil
		}
		items, handled, err := evaluateJSONArrayExpansion(sourceSpan(src, fn.NameStart, fn.NameEnd), args)
		if err != nil {
			return nil, err
		}
		if !handled {
			return nil, fmt.Errorf("unsupported JSON table function %q", sourceSpan(src, fn.NameStart, fn.NameEnd))
		}
		alias := sourceSpan(src, t.Alias, t.AliasEnd)
		rows := make([]virtualSQLRow, 0, len(items))
		for _, item := range items {
			values := map[string]interface{}{alias: item, "value": item}
			if object, ok := item.(map[string]interface{}); ok {
				for key, value := range object {
					values[key] = value
				}
			}
			row := virtualSQLRow{Values: values}
			qualifyVirtualRow(&row, alias)
			rows = append(rows, row)
		}
		return rows, nil
	}
	if call := sqlGraphCall(*t); call.Kind != parser.NodeKindUnknown {
		_, block := graphSubquery(doc, call)
		var input virtualSQLRow
		if outer != nil {
			input = *outer
		}
		rows, _, err := db.graphBlockRows(ctx, src, doc, block, input, params, legacy)
		if err != nil {
			return nil, err
		}
		alias := sourceSpan(src, t.Alias, t.AliasEnd)
		for i := range rows {
			for key, value := range rows[i].Values {
				rows[i].Values[key], _ = publicCypherValue(value)
			}
			qualifyVirtualRow(&rows[i], alias)
		}
		return rows, nil
	}
	if t.IsDerived {
		if t.Derived.Kind != parser.NodeKindSelectStmt || t.Derived.ID < 0 || int(t.Derived.ID) >= len(doc.SelectStmts) {
			return nil, fmt.Errorf("invalid derived table SELECT")
		}
		// Preserve the enclosing row scope. This is what makes a derived table
		// behave like a correlated/lateral relation when it references aliases
		// from one or more outer SELECT levels.
		body := &doc.SelectStmts[t.Derived.ID]
		inner, _, err := db.virtualRelationRows(ctx, src, doc, body, outer, params, legacy)
		if err != nil {
			return nil, fmt.Errorf("execute derived table: %w", err)
		}
		alias := sourceSpan(src, t.Alias, t.AliasEnd)
		if alias == "" {
			return nil, fmt.Errorf("derived table requires an alias")
		}
		for i := range inner {
			qualifyVirtualRow(&inner[i], alias)
		}
		return inner, nil
	}
	table := sourceSpan(src, t.Start, t.End)
	if env := virtualCTEsFromContext(ctx); env != nil {
		if cteRows, ok := env[virtualCTEName(table)]; ok {
			alias := sourceSpan(src, t.Alias, t.AliasEnd)
			if alias == "" {
				alias = table
			}
			rows := make([]virtualSQLRow, 0, len(cteRows))
			for _, cteRow := range cteRows {
				row := virtualSQLRow{ID: cteRow.ID, Values: cloneVisibleVirtualValues(cteRow)}
				qualifyVirtualRow(&row, alias)
				if outer != nil {
					row = overlayVirtualRow(*outer, row)
				}
				rows = append(rows, row)
			}
			return rows, nil
		}
	}
	col, err := db.GetCollection(table)
	if err != nil {
		return nil, err
	}
	if state, ok := virtualGraphSemijoinFromContext(ctx); ok && outer == nil && strings.EqualFold(state.collection, table) {
		return db.virtualGraphSemijoinSourceRows(ctx, src, t, state, outer)
	}
	runtime := mixedGraphReadFrom(ctx)
	if runtime == nil && (t.Temporal || t.TemporalLSN) {
		return db.virtualTemporalSourceRows(ctx, src, t, col, params, outer)
	}
	alias := sourceSpan(src, t.Alias, t.AliasEnd)
	if alias == "" {
		alias = table
	}
	required := virtualRequiredColumns(ctx, alias, table)
	var records []Record
	owned := false
	if runtime != nil {
		records, err = runtime.epoch.listRecords(ctx, table, func() error { return runtime.charge(ctx, 1) })
		if err == nil {
			runtime.sourceRows += uint64(len(records))
			trackSQLRowsExamined(ctx, len(records))
		}
	} else {
		if epochFromContext(ctx) == nil && transactionFromContext(ctx) == nil {
			records, owned, err = col.liveVirtualRecords(ctx, required)
		}
		if !owned {
			records, err = recordsVisibleInContext(ctx, col)
		}
	}
	if err != nil {
		return nil, err
	}
	rows := make([]virtualSQLRow, 0, len(records))
	for _, record := range records {
		values := record.Metadata
		if !owned {
			values = cloneMetadataForVirtualColumns(values, required)
		}
		if values == nil {
			values = make(map[string]interface{})
		}
		values["id"] = record.ID
		if vectorColumn := db.vectorColumnName(table); vectorColumn != "" && len(record.Vector) > 0 {
			values[vectorColumn] = cloneVector(record.Vector)
		}
		row := virtualSQLRow{ID: record.ID, Values: values}
		qualifyVirtualRow(&row, alias)
		if runtime != nil && len(row.Scopes) > 0 {
			row.Scopes[0].Collection = table
		}
		if outer != nil {
			row = overlayVirtualRow(*outer, row)
		}
		rows = append(rows, row)
	}
	return rows, nil
}

// virtualTemporalSourceRows materializes a table source at its AS OF
// TIMESTAMP or AS OF LSN snapshot. This is intentionally query-local so a temporal source
// inside a CTE can be bounded before its rows feed an outer aggregate.
func (db *Database) virtualTemporalSourceRows(ctx context.Context, src []byte, table *parser.TableExpr, col *Collection, params *optimizer.ParameterSet, outer *virtualSQLRow) ([]virtualSQLRow, error) {
	var snapshot *TemporalSnapshot
	var err error
	if table.TemporalLSN {
		lsn, lsnErr := parseTemporalLSN(src, table.LSNStart, table.LSNEnd, params)
		if lsnErr != nil {
			return nil, fmt.Errorf("AS OF LSN: %w", lsnErr)
		}
		snapshot, err = db.SnapshotAtLSN(ctx, lsn)
		if err != nil {
			return nil, fmt.Errorf("AS OF LSN %d: %w", lsn, err)
		}
	} else {
		when, timeErr := parseTemporalRangeTime(src, table.TimestampStart, table.TimestampEnd, params)
		if timeErr != nil {
			return nil, fmt.Errorf("AS OF TIMESTAMP: %w", timeErr)
		}
		snapshot, err = db.SnapshotAt(ctx, when)
		if err != nil {
			return nil, fmt.Errorf("AS OF TIMESTAMP: %w", err)
		}
	}
	defer snapshot.Close()
	alias := sourceSpan(src, table.Alias, table.AliasEnd)
	if alias == "" {
		alias = sourceSpan(src, table.Start, table.End)
	}
	required := virtualRequiredColumns(ctx, alias, sourceSpan(src, table.Start, table.End))
	rows := make([]virtualSQLRow, 0)
	vectorColumn := db.vectorColumnName(col.name)
	err = col.ListVisibleAtLSN(ctx, snapshot.LSN, func(record *Record) bool {
		values := cloneMetadataForVirtualColumns(record.Metadata, required)
		if values == nil {
			values = make(map[string]interface{})
		}
		values["id"] = record.ID
		if vectorColumn != "" && len(record.Vector) > 0 {
			values[vectorColumn] = cloneVector(record.Vector)
		}
		row := virtualSQLRow{ID: record.ID, Values: values}
		qualifyVirtualRow(&row, alias)
		if outer != nil {
			row = overlayVirtualRow(*outer, row)
		}
		rows = append(rows, row)
		return ctx.Err() == nil
	})
	if err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return rows, nil
}

// virtualJSONIndexPredicate recognizes the narrow, indexable form
// `payload#>>'{a,b}' = $1` (and its #> counterpart). The full evaluator still
// runs afterward, so an index can only remove candidates and never change
// SQL semantics.
func virtualJSONIndexPredicate(src []byte, doc *parser.QueryDoc, ref parser.NodeRef) (column, path string, textResult bool, value parser.NodeRef, ok bool) {
	if doc == nil || ref.Kind != parser.NodeKindBinaryExpr || ref.ID < 0 || int(ref.ID) >= len(doc.BinaryExprs) {
		return "", "", false, parser.NodeRef{}, false
	}
	comparison := doc.BinaryExprs[ref.ID]
	if lexer.Kind(comparison.Operator) != lexer.KindEquals {
		return "", "", false, parser.NodeRef{}, false
	}
	left, right := comparison.Left, comparison.Right
	if left.Kind != parser.NodeKindBinaryExpr {
		left, right = right, left
	}
	if left.Kind != parser.NodeKindBinaryExpr || left.ID < 0 || int(left.ID) >= len(doc.BinaryExprs) {
		return "", "", false, parser.NodeRef{}, false
	}
	jsonExpr := doc.BinaryExprs[left.ID]
	if lexer.Kind(jsonExpr.Operator) != lexer.KindJSONPath && lexer.Kind(jsonExpr.Operator) != lexer.KindJSONPathText {
		return "", "", false, parser.NodeRef{}, false
	}
	if jsonExpr.Left.Kind != parser.NodeKindIdentifier || jsonExpr.Left.ID < 0 || int(jsonExpr.Left.ID) >= len(doc.Identifiers) {
		return "", "", false, parser.NodeRef{}, false
	}
	if jsonExpr.Right.Kind != parser.NodeKindString || jsonExpr.Right.ID < 0 || int(jsonExpr.Right.ID) >= len(doc.Strings) {
		return "", "", false, parser.NodeRef{}, false
	}
	identifier := doc.Identifiers[jsonExpr.Left.ID]
	literal := doc.Strings[jsonExpr.Right.ID]
	if literal.End <= literal.Start+1 || literal.End > uint32(len(src)) {
		return "", "", false, parser.NodeRef{}, false
	}
	column = sourceSpan(src, identifier.Start, identifier.End)
	path = sourceSpan(src, literal.Start+1, literal.End-1)
	return column, path, lexer.Kind(jsonExpr.Operator) == lexer.KindJSONPathText, right, true
}

func (db *Database) virtualJoinRows(ctx context.Context, src []byte, doc *parser.QueryDoc, stmt *parser.SelectStmt, join *parser.JoinClause, outer *virtualSQLRow, params *optimizer.ParameterSet, legacy QueryParams) ([]virtualSQLRow, error) {
	if join.MatchPath.Kind == parser.NodeKindMatchPath {
		if mixedGraphReadFrom(ctx) != nil {
			return db.mixedGraphJoinRows(ctx, src, doc, join, outer, params, legacy)
		}
		return db.virtualGraphJoinRows(ctx, src, doc, stmt, join, outer, params)
	}
	if join.IsFunction {
		ref := parser.NodeRef{Kind: parser.NodeKindTableExpr, ID: int32(len(doc.TableExprs))}
		doc.TableExprs = append(doc.TableExprs, parser.TableExpr{ID: ref.ID, Function: join.Function, IsFunction: true, Alias: join.Alias, AliasEnd: join.AliasEnd})
		rows, err := db.virtualSourceRows(ctx, src, doc, ref, outer, params, legacy)
		doc.TableExprs = doc.TableExprs[:len(doc.TableExprs)-1]
		return rows, err
	}
	if join.Derived.Kind == parser.NodeKindTableExpr {
		return db.virtualSourceRows(ctx, src, doc, join.Derived, outer, params, legacy)
	}
	if join.TableEnd <= join.TableStart {
		return nil, fmt.Errorf("virtual JOIN requires a table or derived relation")
	}
	ref := parser.NodeRef{Kind: parser.NodeKindTableExpr, ID: int32(len(doc.TableExprs))}
	doc.TableExprs = append(doc.TableExprs, parser.TableExpr{ID: ref.ID, Start: join.TableStart, End: join.TableEnd, Alias: join.Alias, AliasEnd: join.AliasEnd})
	rows, err := db.virtualSourceRows(ctx, src, doc, ref, outer, params, legacy)
	doc.TableExprs = doc.TableExprs[:len(doc.TableExprs)-1]
	return rows, err
}

// virtualGraphJoinRows evaluates one JOIN MATCH stage for one left row.  A
// graph join is a row-dependent relation: the path's first vertex identifies
// the left row and the final vertex becomes the qualified right-side row.
// Keeping this in the virtual executor is what lets graph results participate
// in IN/EXISTS/derived subqueries without creating a temporary collection.
func (db *Database) virtualGraphJoinRows(ctx context.Context, src []byte, doc *parser.QueryDoc, stmt *parser.SelectStmt, join *parser.JoinClause, left *virtualSQLRow, params *optimizer.ParameterSet) ([]virtualSQLRow, error) {
	if stmt == nil || left == nil {
		return nil, fmt.Errorf("JOIN MATCH requires a left row")
	}
	if stmt.FromTable.Kind != parser.NodeKindTableExpr || stmt.FromTable.ID < 0 || int(stmt.FromTable.ID) >= len(doc.TableExprs) {
		return nil, fmt.Errorf("JOIN MATCH subquery requires a relational table source")
	}
	from := &doc.TableExprs[stmt.FromTable.ID]
	if from.IsDerived || from.IsFunction {
		return nil, fmt.Errorf("JOIN MATCH subquery requires a base collection source")
	}
	table := sourceSpan(src, from.Start, from.End)
	col, err := db.GetCollection(table)
	if err != nil {
		return nil, err
	}
	g := col.GetGraph()
	if g == nil {
		return nil, fmt.Errorf("JOIN MATCH left collection %q has no graph", table)
	}
	if join.MatchPath.ID < 0 || int(join.MatchPath.ID) >= len(doc.MatchPaths) {
		return nil, fmt.Errorf("invalid JOIN MATCH path reference")
	}
	matchPath := &doc.MatchPaths[join.MatchPath.ID]
	anchorAlias := virtualMatchAnchor(src, doc, matchPath)
	anchorRecordID := left.ID
	if anchorAlias != "" {
		if value, ok := left.lookup(anchorAlias, "id"); ok && value != nil {
			anchorRecordID = recordMetaToString(value)
		}
	}
	if anchorRecordID == "" {
		return nil, nil
	}
	db.mu.RLock()
	cat := db.catalog
	db.mu.RUnlock()
	optimizerEdges, maxHops, err := optimizer.NewOptimizer(cat).ExtractMatchPath(doc, src, matchPath, params)
	if err != nil {
		return nil, err
	}
	if len(optimizerEdges) == 0 {
		return nil, fmt.Errorf("JOIN MATCH path has no edges")
	}
	edges := make([]EdgePlan, len(optimizerEdges))
	for i, edge := range optimizerEdges {
		edges[i] = graphEdgePlanForTraversal(edge)
	}

	nodeID, err := newExecutor(db).lookupNodeIDInContext(ctx, table, anchorRecordID)
	if err != nil {
		return nil, nil
	}
	records, err := recordsVisibleInContext(ctx, col)
	if err != nil {
		return nil, err
	}
	recordsByNode := make(map[uint64]Record, len(records))
	for i := range records {
		id, lookupErr := newExecutor(db).lookupNodeIDInContext(ctx, table, records[i].ID)
		if lookupErr == nil {
			recordsByNode[id] = records[i]
		}
	}

	bitset, err := g.GetBitset()
	if err != nil {
		return nil, err
	}
	defer g.PutBitset(bitset)
	frontier, err := g.GetFrontierBuf()
	if err != nil {
		return nil, err
	}
	defer g.PutFrontierBuf(frontier)

	terminalAlias, terminalLabel := virtualMatchTerminal(src, doc, matchPath)
	labelNodes := map[uint64]struct{}(nil)
	if terminalLabel != "" {
		labelNodes = make(map[uint64]struct{})
		for _, id := range g.GetLabelNodes(terminalLabel) {
			labelNodes[id] = struct{}{}
		}
	}
	terminalIDs := make([]uint64, 0)
	seen := make(map[uint64]struct{})
	if err := g.BFSPattern(nodeID, edges, maxHops, func(id uint64, band int, step int) bool {
		lastBand := len(edges) - 1
		if band != lastBand || step < edges[band].Min {
			return true
		}
		// An unquantified edge is exactly one hop; do not emit the seed.
		if id == nodeID && band == 0 && step == 0 && edges[0].Min > 0 {
			return true
		}
		if len(labelNodes) > 0 {
			if _, ok := labelNodes[id]; !ok {
				return true
			}
		}
		if _, ok := seen[id]; !ok {
			seen[id] = struct{}{}
			terminalIDs = append(terminalIDs, id)
		}
		return true
	}, bitset, frontier); err != nil {
		return nil, err
	}

	rows := make([]virtualSQLRow, 0, len(terminalIDs))
	for _, id := range terminalIDs {
		record, ok := recordsByNode[id]
		if !ok {
			continue
		}
		values := cloneMetadata(record.Metadata)
		if values == nil {
			values = make(map[string]interface{})
		}
		values["id"] = record.ID
		row := virtualSQLRow{ID: record.ID, Values: values}
		if terminalAlias == "" {
			terminalAlias = table
		}
		qualifyVirtualRow(&row, terminalAlias)
		rows = append(rows, row)
	}
	return rows, nil
}

func virtualMatchTerminal(src []byte, doc *parser.QueryDoc, path *parser.MatchPath) (alias, label string) {
	if path == nil {
		return "", ""
	}
	for i := path.PathNodesCount - 1; i >= 0; i-- {
		index := path.PathNodesStart + i
		if index < 0 || int(index) >= len(doc.Nodes) {
			continue
		}
		ref := doc.Nodes[index]
		if ref.Kind != parser.NodeKindVertex || ref.ID < 0 || int(ref.ID) >= len(doc.Vertexes) {
			continue
		}
		vertex := &doc.Vertexes[ref.ID]
		return sourceSpan(src, vertex.Alias, vertex.AliasEnd), sourceSpan(src, vertex.LabelStart, vertex.LabelEnd)
	}
	return "", ""
}

func virtualMatchAnchor(src []byte, doc *parser.QueryDoc, path *parser.MatchPath) string {
	if path == nil {
		return ""
	}
	for i := int32(0); i < path.PathNodesCount; i++ {
		index := path.PathNodesStart + i
		if index < 0 || int(index) >= len(doc.Nodes) {
			continue
		}
		ref := doc.Nodes[index]
		if ref.Kind != parser.NodeKindVertex || ref.ID < 0 || int(ref.ID) >= len(doc.Vertexes) {
			continue
		}
		vertex := &doc.Vertexes[ref.ID]
		return sourceSpan(src, vertex.Alias, vertex.AliasEnd)
	}
	return ""
}

func qualifyVirtualRow(row *virtualSQLRow, alias string) {
	if row == nil || alias == "" {
		return
	}
	if len(row.Scopes) > 0 {
		values := make(map[string]interface{})
		row.forEachVisibleVirtualValue(func(key string, value interface{}) {
			values[key] = value
		})
		row.Values = values
		row.Scopes = nil
	}
	row.Scopes = []virtualSQLScope{{Alias: alias, Values: row.Values}}
}

func mergeVirtualRows(left, right virtualSQLRow) virtualSQLRow {
	leftScopes := virtualRowScopes(left)
	rightScopes := virtualRowScopes(right)
	scopes := make([]virtualSQLScope, 0, len(leftScopes)+len(rightScopes))
	scopes = append(scopes, leftScopes...)
	scopes = append(scopes, rightScopes...)
	id := left.ID
	if id == "" {
		id = right.ID
	}
	return virtualSQLRow{ID: id, Scopes: scopes}
}

func virtualRowScopes(row virtualSQLRow) []virtualSQLScope {
	if len(row.Scopes) > 0 {
		return row.Scopes
	}
	if row.Values == nil {
		return nil
	}
	return []virtualSQLScope{{Values: row.Values}}
}

// overlayVirtualRow adds an inner/subquery row to an outer scope. Unqualified
// names must resolve to the innermost relation, while qualified outer names
// remain available for correlated predicates such as d.author_id = a.id.
func overlayVirtualRow(outer, inner virtualSQLRow) virtualSQLRow {
	innerScopes := virtualRowScopes(inner)
	outerScopes := virtualRowScopes(outer)
	scopes := make([]virtualSQLScope, 0, len(innerScopes)+len(outerScopes))
	scopes = append(scopes, innerScopes...)
	scopes = append(scopes, outerScopes...)
	id := inner.ID
	if id == "" {
		id = outer.ID
	}
	return virtualSQLRow{ID: id, Scopes: scopes}
}

func (db *Database) projectVirtualRows(ctx context.Context, src []byte, doc *parser.QueryDoc, stmt *parser.SelectStmt, rows []virtualSQLRow, params *optimizer.ParameterSet, legacy QueryParams) ([]virtualSQLRow, []string, error) {
	if stmt.ProjectionsCount == 0 {
		return rows, nil, nil
	}
	if virtualSelectHasWindow(doc, stmt) {
		if len(stmt.GroupBy) > 0 || virtualSelectHasAggregate(doc, stmt) || virtualSelectHasCollectionAggregate(src, doc, stmt) {
			var projected []virtualSQLRow
			var err error
			if len(stmt.GroupBy) > 0 {
				projected, _, err = db.projectVirtualGroupedAggregateRows(ctx, src, doc, stmt, rows, params, legacy)
			} else {
				projected, _, err = db.projectVirtualAggregateRows(ctx, src, doc, stmt, rows, params, legacy)
			}
			if err != nil {
				return nil, nil, err
			}
			return db.projectVirtualWindowRows(ctx, src, doc, stmt, projected, params, legacy)
		}
		return db.projectVirtualWindowRows(ctx, src, doc, stmt, rows, params, legacy)
	}
	if len(stmt.GroupBy) > 0 || virtualSelectHasAggregate(doc, stmt) || virtualSelectHasCollectionAggregate(src, doc, stmt) {
		if len(stmt.GroupBy) > 0 {
			return db.projectVirtualGroupedAggregateRows(ctx, src, doc, stmt, rows, params, legacy)
		}
		return db.projectVirtualAggregateRows(ctx, src, doc, stmt, rows, params, legacy)
	}
	columns := make([]string, 0, stmt.ProjectionsCount)
	var expanded []string
	for j := int32(0); j < stmt.ProjectionsCount; j++ {
		projection := &doc.Projections[stmt.ProjectionsStart+j]
		if projection.Star {
			if stmt.ProjectionsCount > 1 && expanded == nil {
				expanded = make([]string, stmt.ProjectionsCount)
				copy(expanded, columns)
			}
			if len(rows) > 0 {
				rows[0].forEachVisibleVirtualValue(func(key string, _ interface{}) {
					columns = append(columns, key)
				})
				sort.Strings(columns)
			} else if stmt.FromTable.Kind == parser.NodeKindTableExpr {
				schemas, _ := ctx.Value(historyColumnsKey{}).(map[string][]string)
				table := doc.TableExprs[stmt.FromTable.ID]
				columns = append(columns, schemas[virtualCTEName(sourceSpan(src, table.Start, table.End))]...)
				sort.Strings(columns)
			}
			continue
		}
		name := ""
		switch projection.Expr.Kind {
		case parser.NodeKindIdentifier:
			id := &doc.Identifiers[projection.Expr.ID]
			name = sourceSpan(src, id.Start, id.End)
		case parser.NodeKindSubqueryExpr:
			name = "scalar_subquery"
		case parser.NodeKindBinaryExpr:
			if projection.AliasEnd > projection.Alias {
				name = sourceSpan(src, projection.Alias, projection.AliasEnd)
			} else {
				name = "json_expression"
			}
		case parser.NodeKindInExpr, parser.NodeKindBetweenExpr, parser.NodeKindUnaryExpr:
			if mixedGraphReadFrom(ctx) == nil && scalarPlan(ctx, doc) == nil {
				return nil, nil, fmt.Errorf("unsupported virtual SELECT projection")
			}
			name = "expression"
		case parser.NodeKindVectorFunc:
			name = "vector_distance"
			if doc.VectorFuncs[projection.Expr.ID].IsMaxSim {
				name = "similarity"
			}
		case parser.NodeKindFunctionExpr:
			if projection.Expr.ID < 0 || int(projection.Expr.ID) >= len(doc.FunctionExprs) {
				return nil, nil, fmt.Errorf("invalid function expression reference")
			}
			fn := doc.FunctionExprs[projection.Expr.ID]
			name = sourceSpan(src, fn.NameStart, fn.NameEnd)
		case parser.NodeKindCaseExpr:
			name = "case"
		case parser.NodeKindCastExpr:
			name = "cast"
		default:
			return nil, nil, fmt.Errorf("virtual SELECT projection supports identifiers, CASE, casts, JSON expressions, functions, scalar subqueries, and *")
		}
		if projection.AliasEnd > projection.Alias {
			name = sourceSpan(src, projection.Alias, projection.AliasEnd)
		}
		if expanded != nil {
			expanded[j] = name
		}
		columns = append(columns, name)
	}
	var fused map[int32][]float64
	if mixedGraphReadFrom(ctx) != nil {
		for j := int32(0); j < stmt.ProjectionsCount; j++ {
			ref := doc.Projections[stmt.ProjectionsStart+j].Expr
			if ref.Kind != parser.NodeKindFunctionExpr {
				continue
			}
			fn := doc.FunctionExprs[ref.ID]
			if !strings.EqualFold(sourceSpan(src, fn.NameStart, fn.NameEnd), "RRF") {
				continue
			}
			scores, err := db.rankMixedRows(ctx, src, doc, ref, rows, params, legacy)
			if err != nil {
				return nil, nil, err
			}
			if fused == nil {
				fused = make(map[int32][]float64)
			}
			fused[j] = scores
		}
	}
	out := make([]virtualSQLRow, 0, len(rows))
	for index, row := range rows {
		values := make(map[string]interface{})
		for j := int32(0); j < stmt.ProjectionsCount; j++ {
			projection := &doc.Projections[stmt.ProjectionsStart+j]
			if projection.Star {
				row.forEachVisibleVirtualValue(func(key string, value interface{}) {
					values[key] = value
				})
				continue
			}
			names := columns
			if expanded != nil {
				names = expanded
			}
			name := names[j]
			var value interface{}
			var ok bool
			var err error
			if scores, ok := fused[j]; ok {
				values[name] = scores[index]
				continue
			}
			switch projection.Expr.Kind {
			case parser.NodeKindIdentifier:
				value, ok = resolveVirtualIdentifier(ctx, src, &doc.Identifiers[projection.Expr.ID], row)
			case parser.NodeKindSubqueryExpr:
				value, ok, err = db.virtualSubqueryValue(ctx, src, doc, projection.Expr, row, params, legacy)
			case parser.NodeKindBinaryExpr, parser.NodeKindInExpr, parser.NodeKindBetweenExpr, parser.NodeKindUnaryExpr:
				value, ok, err = db.virtualExprValue(ctx, src, doc, projection.Expr, row, params, legacy)
			case parser.NodeKindFunctionExpr, parser.NodeKindVectorFunc:
				value, ok, err = db.virtualExprValue(ctx, src, doc, projection.Expr, row, params, legacy)
			case parser.NodeKindCaseExpr, parser.NodeKindCastExpr:
				value, ok, err = db.virtualExprValue(ctx, src, doc, projection.Expr, row, params, legacy)
			}
			if err != nil {
				return nil, nil, err
			}
			if ok {
				values[name] = value
			} else {
				values[name] = nil
			}
		}
		out = append(out, virtualSQLRow{ID: row.ID, Values: values})
	}
	if p := scalarPlan(ctx, doc); p != nil && p.sampleSeed != nil {
		if stmt.Distinct {
			slices.SortFunc(out, func(a, b virtualSQLRow) int { return strings.Compare(a.ID, b.ID) })
			var err error
			out, err = distinctGraphBlockRows(out, columns)
			if err != nil {
				return nil, nil, err
			}
		}
		out = sampleOrder(out, *p.sampleSeed, stmt.IsDesc, func(row virtualSQLRow) string { return row.ID })
		return out, columns, ctx.Err()
	}
	scalarRoot := len(stmt.OrderTerms) > 0 && scalarPlan(ctx, doc) != nil && stmt == &doc.SelectStmts[rootSelectIndex(doc)]
	if (len(stmt.OrderTerms) > 1 || scalarRoot) && !orderByBoundScore(doc, stmt) {
		// Resolve bare ORDER BY aliases against the projection and other keys
		// against source columns, including columns omitted from SELECT.
		aliases := make([]string, len(stmt.OrderTerms))
		for i, t := range stmt.OrderTerms {
			if t.Expr.Kind == parser.NodeKindIdentifier {
				id := doc.Identifiers[t.Expr.ID]
				name := sourceSpan(src, id.Start, id.End)
				if id.QualEnd == id.QualStart && planProjectsColumn(columns, name) {
					aliases[i] = name
				}
			}
		}
		var err error
		out, err = orderCypherRows(ctx, src, doc, stmt.OrderTerms, out, params, legacy, db, aliases, rows, 0)
		if err != nil {
			return nil, nil, err
		}
	}
	return out, columns, nil
}

// virtualSelectHasAggregate reports whether a SELECT contains an aggregate
// projection.  Aggregate scalar subqueries are evaluated by the virtual
// relation path, so they must not be sent through the physical planner (which
// would lose the correlated outer-row scope).
func virtualSelectHasAggregate(doc *parser.QueryDoc, stmt *parser.SelectStmt) bool {
	if doc == nil || stmt == nil {
		return false
	}
	for j := int32(0); j < stmt.ProjectionsCount; j++ {
		if stmt.ProjectionsStart+j < 0 || int(stmt.ProjectionsStart+j) >= len(doc.Projections) {
			continue
		}
		projection := doc.Projections[stmt.ProjectionsStart+j]
		refs := make(map[int32]struct{})
		collectVirtualAggregateRefs(doc, projection.Expr, refs)
		for id := range refs {
			if id >= 0 && int(id) < len(doc.AggregateExprs) && !doc.AggregateExprs[id].HasWindow {
				return true
			}
		}
	}
	return false
}

func virtualSelectHasNestedAggregateProjection(doc *parser.QueryDoc, stmt *parser.SelectStmt) bool {
	if doc == nil || stmt == nil {
		return false
	}
	for i := int32(0); i < stmt.ProjectionsCount; i++ {
		projection := doc.Projections[stmt.ProjectionsStart+i]
		if projection.Expr.Kind == parser.NodeKindAggregateExpr {
			continue
		}
		refs := make(map[int32]struct{})
		collectVirtualAggregateRefs(doc, projection.Expr, refs)
		for id := range refs {
			if id >= 0 && int(id) < len(doc.AggregateExprs) && !doc.AggregateExprs[id].HasWindow {
				return true
			}
		}
	}
	return false
}

// virtualSelectHasParameterizedAggregate identifies ordinary aggregate
// projections whose input expression depends on a bound SQL parameter. The
// physical aggregate planner is column-oriented; route this narrow shape to
// the virtual evaluator, which evaluates the parameter once per visible row
// and preserves MIN/MAX/SUM NULL and cardinality semantics.
func virtualSelectHasParameterizedAggregate(src []byte, doc *parser.QueryDoc, stmt *parser.SelectStmt) bool {
	if doc == nil || stmt == nil {
		return false
	}
	for i := int32(0); i < stmt.ProjectionsCount; i++ {
		index := stmt.ProjectionsStart + i
		if index < 0 || int(index) >= len(doc.Projections) {
			continue
		}
		projection := doc.Projections[index]
		if projection.Expr.Kind != parser.NodeKindAggregateExpr || projection.Expr.ID < 0 || int(projection.Expr.ID) >= len(doc.AggregateExprs) {
			continue
		}
		ae := doc.AggregateExprs[projection.Expr.ID]
		if ae.HasWindow {
			continue
		}
		if virtualExprContainsParameter(src, doc, ae.Expr) {
			return true
		}
	}
	return false
}

func virtualExprContainsParameter(src []byte, doc *parser.QueryDoc, ref parser.NodeRef) bool {
	if doc == nil || ref.Kind == parser.NodeKindUnknown {
		return false
	}
	switch ref.Kind {
	case parser.NodeKindIdentifier:
		if ref.ID < 0 || int(ref.ID) >= len(doc.Identifiers) {
			return false
		}
		id := doc.Identifiers[ref.ID]
		return id.Start < uint32(len(src)) && id.End > id.Start && (src[id.Start] == '$' || src[id.Start] == '@')
	case parser.NodeKindBinaryExpr:
		if ref.ID < 0 || int(ref.ID) >= len(doc.BinaryExprs) {
			return false
		}
		be := doc.BinaryExprs[ref.ID]
		return virtualExprContainsParameter(src, doc, be.Left) || virtualExprContainsParameter(src, doc, be.Right)
	case parser.NodeKindUnaryExpr:
		if ref.ID < 0 || int(ref.ID) >= len(doc.UnaryExprs) {
			return false
		}
		return virtualExprContainsParameter(src, doc, doc.UnaryExprs[ref.ID].Expr)
	case parser.NodeKindCastExpr:
		if ref.ID < 0 || int(ref.ID) >= len(doc.CastExprs) {
			return false
		}
		return virtualExprContainsParameter(src, doc, doc.CastExprs[ref.ID].Expr)
	case parser.NodeKindFunctionExpr:
		if ref.ID < 0 || int(ref.ID) >= len(doc.FunctionExprs) {
			return false
		}
		fn := doc.FunctionExprs[ref.ID]
		for i := int32(0); i < fn.ArgsCount; i++ {
			if fn.ArgsStart+i >= 0 && int(fn.ArgsStart+i) < len(doc.FunctionArgs) && virtualExprContainsParameter(src, doc, doc.FunctionArgs[fn.ArgsStart+i]) {
				return true
			}
		}
	}
	return false
}

func virtualSelectHasCollectionAggregate(src []byte, doc *parser.QueryDoc, stmt *parser.SelectStmt) bool {
	if doc == nil || stmt == nil {
		return false
	}
	for j := int32(0); j < stmt.ProjectionsCount; j++ {
		if stmt.ProjectionsStart+j < 0 || int(stmt.ProjectionsStart+j) >= len(doc.Projections) {
			continue
		}
		projection := doc.Projections[stmt.ProjectionsStart+j]
		if virtualFunctionNameIsCollectionAggregate(src, doc, projection.Expr) {
			return true
		}
	}
	return false
}

func virtualFunctionNameIsCollectionAggregate(src []byte, doc *parser.QueryDoc, ref parser.NodeRef) bool {
	if doc == nil || ref.Kind != parser.NodeKindFunctionExpr || ref.ID < 0 || int(ref.ID) >= len(doc.FunctionExprs) {
		return false
	}
	fn := doc.FunctionExprs[ref.ID]
	if fn.HasWindow || fn.NameEnd > uint32(len(src)) || fn.NameStart > fn.NameEnd {
		return false
	}
	name := sourceSpan(src, fn.NameStart, fn.NameEnd)
	return strings.EqualFold(name, "array_agg") || strings.EqualFold(name, "string_agg")
}

func virtualSelectHasJSON(src []byte, doc *parser.QueryDoc, stmt *parser.SelectStmt) bool {
	if doc == nil || stmt == nil {
		return false
	}
	if stmt.FromTable.Kind == parser.NodeKindTableExpr && stmt.FromTable.ID >= 0 && int(stmt.FromTable.ID) < len(doc.TableExprs) && doc.TableExprs[stmt.FromTable.ID].IsFunction {
		return true
	}
	for i := int32(0); i < stmt.ProjectionsCount; i++ {
		if stmt.ProjectionsStart+i >= 0 && int(stmt.ProjectionsStart+i) < len(doc.Projections) &&
			nodeHasJSON(src, doc, doc.Projections[stmt.ProjectionsStart+i].Expr) {
			return true
		}
	}
	if stmt.WhereExpr.Kind != parser.NodeKindUnknown && nodeHasJSON(src, doc, stmt.WhereExpr) {
		return true
	}
	for i := range stmt.Joins {
		if stmt.Joins[i].IsFunction {
			return true
		}
		if stmt.Joins[i].OnExpr.Kind != parser.NodeKindUnknown && nodeHasJSON(src, doc, stmt.Joins[i].OnExpr) {
			return true
		}
	}
	if stmt.OrderBy.Kind != parser.NodeKindUnknown && nodeHasJSON(src, doc, stmt.OrderBy) {
		return true
	}
	return false
}

// virtualSelectHasScalarExpressions identifies SELECT shapes whose result or
// predicate contains a CASE or an explicit SQL cast.  These expressions are
// represented in the parser's expression arena, but are intentionally not
// lowered into the catalog-column projection list by the physical planner.
func virtualSelectHasScalarExpressions(src []byte, doc *parser.QueryDoc, stmt *parser.SelectStmt) bool {
	if doc == nil || stmt == nil {
		return false
	}
	// An index returning only K distances cannot decide ties on the Kth
	// distance. Order the whole eligible population while bindings exist.
	if len(stmt.OrderTerms) > 1 && orderByBoundScore(doc, stmt) {
		return true
	}
	// Keep the source row when a join or an output alias can shadow a
	// qualified sort key. A single projected map cannot hold both values.
	if len(stmt.OrderTerms) > 1 && len(doc.VectorFuncs) == 0 {
		for _, join := range stmt.Joins {
			if join.MatchPath.Kind != parser.NodeKindMatchPath {
				return true
			}
		}
		for _, term := range stmt.OrderTerms {
			if term.Expr.Kind != parser.NodeKindIdentifier {
				continue
			}
			id := doc.Identifiers[term.Expr.ID]
			if id.QualEnd == id.QualStart {
				continue
			}
			for _, p := range doc.Projections[stmt.ProjectionsStart : stmt.ProjectionsStart+stmt.ProjectionsCount] {
				if p.AliasEnd > p.Alias && strings.EqualFold(sourceSpan(src, p.Alias, p.AliasEnd), sourceSpan(src, id.Start, id.End)) {
					return true
				}
			}
		}
	}
	if len(doc.VectorFuncs) == 0 && usesRelationalScalars(src, doc) && !physicalRandomOrder(src, doc, stmt) {
		return true
	}
	for i := int32(0); i < stmt.ProjectionsCount; i++ {
		if stmt.ProjectionsStart+i >= 0 && int(stmt.ProjectionsStart+i) < len(doc.Projections) && ((nodeHasScalarExpression(doc, doc.Projections[stmt.ProjectionsStart+i].Expr) && !nodeHasVectorDistanceExpression(doc, doc.Projections[stmt.ProjectionsStart+i].Expr)) || nodeHasScalarFunction(src, doc, doc.Projections[stmt.ProjectionsStart+i].Expr)) {
			return true
		}
	}
	if (nodeHasScalarExpression(doc, stmt.WhereExpr) && !nodeHasVectorDistanceExpression(doc, stmt.WhereExpr)) || (nodeHasScalarExpression(doc, stmt.HavingExpr) && !nodeHasVectorDistanceExpression(doc, stmt.HavingExpr)) || (nodeHasScalarExpression(doc, stmt.OrderBy) && !nodeHasVectorDistanceExpression(doc, stmt.OrderBy)) || nodeHasScalarFunction(src, doc, stmt.WhereExpr) || nodeHasScalarFunction(src, doc, stmt.HavingExpr) || nodeHasScalarFunction(src, doc, stmt.OrderBy) {
		return true
	}
	for i := range stmt.Joins {
		if (nodeHasScalarExpression(doc, stmt.Joins[i].OnExpr) && !nodeHasVectorDistanceExpression(doc, stmt.Joins[i].OnExpr)) || nodeHasScalarFunction(src, doc, stmt.Joins[i].OnExpr) {
			return true
		}
	}
	return false
}

// nodeHasVectorDistanceExpression identifies a pgvector distance operator
// anywhere in an expression tree. An explicit ::vector cast is part of that
// operator's typed operand and must not force the whole SELECT into the
// scalar virtual-row evaluator; the physical vector executor owns both the
// distance and the stored-vector projection.
func nodeHasVectorDistanceExpression(doc *parser.QueryDoc, ref parser.NodeRef) bool {
	return containsVectorScore(doc, ref, false)
}

func containsVectorScore(doc *parser.QueryDoc, ref parser.NodeRef, includeQualifiedFunctions bool) bool {
	if doc == nil || ref.Kind == parser.NodeKindUnknown {
		return false
	}
	switch ref.Kind {
	case parser.NodeKindVectorFunc:
		if !includeQualifiedFunctions || ref.ID < 0 || int(ref.ID) >= len(doc.VectorFuncs) {
			return false
		}
		a := doc.VectorFuncs[ref.ID].VectorA
		return a.Kind == parser.NodeKindIdentifier && doc.Identifiers[a.ID].QualEnd > doc.Identifiers[a.ID].QualStart
	case parser.NodeKindBinaryExpr:
		if ref.ID < 0 || int(ref.ID) >= len(doc.BinaryExprs) {
			return false
		}
		be := doc.BinaryExprs[ref.ID]
		switch lexer.Kind(be.Operator) {
		case lexer.KindL2Dist, lexer.KindIPDist, lexer.KindCosineDist:
			return true
		}
		return containsVectorScore(doc, be.Left, includeQualifiedFunctions) || containsVectorScore(doc, be.Right, includeQualifiedFunctions)
	case parser.NodeKindCastExpr:
		if ref.ID < 0 || int(ref.ID) >= len(doc.CastExprs) {
			return false
		}
		return containsVectorScore(doc, doc.CastExprs[ref.ID].Expr, includeQualifiedFunctions)
	case parser.NodeKindUnaryExpr:
		if ref.ID < 0 || int(ref.ID) >= len(doc.UnaryExprs) {
			return false
		}
		return containsVectorScore(doc, doc.UnaryExprs[ref.ID].Expr, includeQualifiedFunctions)
	}
	return false
}

func nodeHasScalarFunction(src []byte, doc *parser.QueryDoc, ref parser.NodeRef) bool {
	if doc == nil || ref.Kind == parser.NodeKindUnknown {
		return false
	}
	if ref.Kind == parser.NodeKindFunctionExpr {
		if ref.ID < 0 || int(ref.ID) >= len(doc.FunctionExprs) {
			return false
		}
		fn := doc.FunctionExprs[ref.ID]
		name := sourceSpan(src, fn.NameStart, fn.NameEnd)
		if strings.EqualFold(name, "now") || strings.EqualFold(name, "nullif") {
			return true
		}
		for i := int32(0); i < fn.ArgsCount; i++ {
			if fn.ArgsStart+i >= 0 && int(fn.ArgsStart+i) < len(doc.FunctionArgs) && nodeHasScalarFunction(src, doc, doc.FunctionArgs[fn.ArgsStart+i]) {
				return true
			}
		}
		return false
	}
	switch ref.Kind {
	case parser.NodeKindBinaryExpr:
		if ref.ID >= 0 && int(ref.ID) < len(doc.BinaryExprs) {
			be := doc.BinaryExprs[ref.ID]
			return nodeHasScalarFunction(src, doc, be.Left) || nodeHasScalarFunction(src, doc, be.Right)
		}
	case parser.NodeKindUnaryExpr:
		if ref.ID >= 0 && int(ref.ID) < len(doc.UnaryExprs) {
			return nodeHasScalarFunction(src, doc, doc.UnaryExprs[ref.ID].Expr)
		}
	case parser.NodeKindCaseExpr:
		if ref.ID >= 0 && int(ref.ID) < len(doc.CaseExprs) {
			ce := doc.CaseExprs[ref.ID]
			for i := int32(0); i < ce.WhensCount; i++ {
				when := doc.CaseWhens[ce.WhensStart+i]
				if nodeHasScalarFunction(src, doc, when.Condition) || nodeHasScalarFunction(src, doc, when.Value) {
					return true
				}
			}
			return ce.HasElse && nodeHasScalarFunction(src, doc, ce.Else)
		}
	case parser.NodeKindCastExpr:
		if ref.ID >= 0 && int(ref.ID) < len(doc.CastExprs) {
			return nodeHasScalarFunction(src, doc, doc.CastExprs[ref.ID].Expr)
		}
	}
	return false
}

func nodeHasScalarExpression(doc *parser.QueryDoc, ref parser.NodeRef) bool {
	if doc == nil || ref.Kind == parser.NodeKindUnknown {
		return false
	}
	switch ref.Kind {
	case parser.NodeKindCaseExpr, parser.NodeKindCastExpr:
		return true
	case parser.NodeKindBinaryExpr:
		if ref.ID < 0 || int(ref.ID) >= len(doc.BinaryExprs) {
			return false
		}
		be := doc.BinaryExprs[ref.ID]
		return nodeHasScalarExpression(doc, be.Left) || nodeHasScalarExpression(doc, be.Right)
	case parser.NodeKindUnaryExpr:
		if ref.ID < 0 || int(ref.ID) >= len(doc.UnaryExprs) {
			return false
		}
		return nodeHasScalarExpression(doc, doc.UnaryExprs[ref.ID].Expr)
	case parser.NodeKindBetweenExpr:
		if ref.ID < 0 || int(ref.ID) >= len(doc.BetweenExprs) {
			return false
		}
		b := doc.BetweenExprs[ref.ID]
		return nodeHasScalarExpression(doc, b.Expr) || nodeHasScalarExpression(doc, b.Lower) || nodeHasScalarExpression(doc, b.Upper)
	case parser.NodeKindInExpr:
		if ref.ID < 0 || int(ref.ID) >= len(doc.InExprs) {
			return false
		}
		in := doc.InExprs[ref.ID]
		if nodeHasScalarExpression(doc, in.Expr) {
			return true
		}
		for i := int32(0); i < in.ListCount; i++ {
			if in.ListStart+i >= 0 && int(in.ListStart+i) < len(doc.Nodes) && nodeHasScalarExpression(doc, doc.Nodes[in.ListStart+i]) {
				return true
			}
		}
		return false
	case parser.NodeKindFunctionExpr:
		if ref.ID < 0 || int(ref.ID) >= len(doc.FunctionExprs) {
			return false
		}
		fn := doc.FunctionExprs[ref.ID]
		for i := int32(0); i < fn.ArgsCount; i++ {
			if fn.ArgsStart+i >= 0 && int(fn.ArgsStart+i) < len(doc.FunctionArgs) && nodeHasScalarExpression(doc, doc.FunctionArgs[fn.ArgsStart+i]) {
				return true
			}
		}
	case parser.NodeKindSubqueryExpr:
		return false
	}
	return false
}

func nodeHasJSON(src []byte, doc *parser.QueryDoc, ref parser.NodeRef) bool {
	if doc == nil {
		return false
	}
	switch ref.Kind {
	case parser.NodeKindBinaryExpr:
		if ref.ID < 0 || int(ref.ID) >= len(doc.BinaryExprs) {
			return false
		}
		be := doc.BinaryExprs[ref.ID]
		if lexer.Kind(be.Operator) == lexer.KindConcat {
			// CONCAT is also the PostgreSQL JSONB merge operator. Route it
			// through the virtual evaluator; that evaluator preserves ordinary
			// text concatenation when the operands are not JSON trees.
			return true
		}
		if isJSONOperator(be.Operator) || isJSONPathPredicateOperator(be.Operator) && (be.Operator != uint8(lexer.KindFTSMatch) || jsonPathOperand(src, doc, be.Right)) {
			return true
		}
		return nodeHasJSON(src, doc, be.Left) || nodeHasJSON(src, doc, be.Right)
	case parser.NodeKindUnaryExpr:
		if ref.ID < 0 || int(ref.ID) >= len(doc.UnaryExprs) {
			return false
		}
		return nodeHasJSON(src, doc, doc.UnaryExprs[ref.ID].Expr)
	case parser.NodeKindCaseExpr:
		if ref.ID < 0 || int(ref.ID) >= len(doc.CaseExprs) {
			return false
		}
		ce := doc.CaseExprs[ref.ID]
		for i := int32(0); i < ce.WhensCount; i++ {
			when := doc.CaseWhens[ce.WhensStart+i]
			if nodeHasJSON(src, doc, when.Condition) || nodeHasJSON(src, doc, when.Value) {
				return true
			}
		}
		return ce.HasElse && nodeHasJSON(src, doc, ce.Else)
	case parser.NodeKindFunctionExpr:
		return functionNodeHasJSON(src, doc, ref)
	default:
		return false
	}
}

func jsonPathOperand(src []byte, doc *parser.QueryDoc, ref parser.NodeRef) bool {
	if doc == nil || ref.Kind != parser.NodeKindString || ref.ID < 0 || int(ref.ID) >= len(doc.Strings) {
		return false
	}
	lit := doc.Strings[ref.ID]
	if lit.Start >= uint32(len(src)) || lit.End > uint32(len(src)) || lit.End <= lit.Start+1 {
		return false
	}
	path := strings.TrimSpace(sourceSpan(src, lit.Start+1, lit.End-1))
	if strings.HasPrefix(strings.ToLower(path), "strict ") || strings.HasPrefix(strings.ToLower(path), "lax ") {
		path = strings.TrimSpace(path[4:])
	}
	return strings.HasPrefix(path, "$")
}

func functionNodeHasJSON(src []byte, doc *parser.QueryDoc, ref parser.NodeRef) bool {
	if doc == nil || ref.Kind != parser.NodeKindFunctionExpr || ref.ID < 0 || int(ref.ID) >= len(doc.FunctionExprs) {
		return false
	}
	fn := doc.FunctionExprs[ref.ID]
	if fn.NameEnd > uint32(len(src)) {
		return false
	}
	name := src[fn.NameStart:fn.NameEnd]
	for _, candidate := range []string{
		"jsonb_set", "json_set", "jsonb_insert", "json_insert",
		"jsonb_build_array", "json_build_array", "jsonb_build_object", "json_build_object",
		"jsonb_populate_record", "json_populate_record", "to_jsonb", "to_json",
		"jsonb_array_length", "jsonb_typeof", "json_typeof",
	} {
		if strings.EqualFold(string(name), candidate) {
			return true
		}
	}
	return false
}

// virtualSelectHasOrderedSetAggregate identifies ordered-set aggregates that
// require the query-local evaluator. The physical aggregate planner only
// understands the ordinary COUNT/SUM/AVG/MIN/MAX family.
func virtualSelectHasOrderedSetAggregate(doc *parser.QueryDoc, stmt *parser.SelectStmt) bool {
	if doc == nil || stmt == nil {
		return false
	}
	for j := int32(0); j < stmt.ProjectionsCount; j++ {
		index := stmt.ProjectionsStart + j
		if index < 0 || int(index) >= len(doc.Projections) {
			continue
		}
		projection := doc.Projections[index]
		if projection.Expr.Kind != parser.NodeKindAggregateExpr || projection.Expr.ID < 0 || int(projection.Expr.ID) >= len(doc.AggregateExprs) {
			continue
		}
		if doc.AggregateExprs[projection.Expr.ID].OrderedSet {
			return true
		}
	}
	return false
}

// projectVirtualAggregateRows evaluates the aggregate-only SELECT shape used
// by scalar subqueries.  It deliberately follows SQL's NULL rules: COUNT
// returns zero for an empty input, while SUM/AVG/MIN/MAX return NULL when no
// non-NULL argument exists.  Correlated predicates have already been applied
// to rows by evaluateVirtualSelectRows, so this works for both uncorrelated
// and correlated aggregate subqueries without rewriting SQL text.
func (db *Database) projectVirtualAggregateRows(ctx context.Context, src []byte, doc *parser.QueryDoc, stmt *parser.SelectStmt, rows []virtualSQLRow, params *optimizer.ParameterSet, legacy QueryParams) ([]virtualSQLRow, []string, error) {
	columns := make([]string, 0, stmt.ProjectionsCount)
	values := make(map[string]interface{}, stmt.ProjectionsCount)
	aggregateRow := virtualSQLRow{Values: values}
	if err := db.materializeVirtualAggregates(ctx, src, doc, stmt, rows, &aggregateRow, params, legacy); err != nil {
		return nil, nil, err
	}
	for j := int32(0); j < stmt.ProjectionsCount; j++ {
		projection := &doc.Projections[stmt.ProjectionsStart+j]
		if (projection.Expr.Kind == parser.NodeKindFunctionExpr && projection.Expr.ID >= 0 && int(projection.Expr.ID) < len(doc.FunctionExprs) && doc.FunctionExprs[projection.Expr.ID].HasWindow) || (projection.Expr.Kind == parser.NodeKindAggregateExpr && projection.Expr.ID >= 0 && int(projection.Expr.ID) < len(doc.AggregateExprs) && doc.AggregateExprs[projection.Expr.ID].HasWindow) {
			name, err := virtualProjectionName(src, doc, projection)
			if err != nil {
				return nil, nil, err
			}
			columns = append(columns, name)
			continue
		}
		switch projection.Expr.Kind {
		case parser.NodeKindAggregateExpr:
			if projection.Expr.ID < 0 || int(projection.Expr.ID) >= len(doc.AggregateExprs) {
				return nil, nil, fmt.Errorf("invalid aggregate expression reference")
			}
			ae := &doc.AggregateExprs[projection.Expr.ID]
			name := aggregateColumnName(uint8(ae.Func))
			if projection.AliasEnd > projection.Alias {
				name = sourceSpan(src, projection.Alias, projection.AliasEnd)
			}
			columns = append(columns, name)
			value, _, err := db.virtualExprValue(ctx, src, doc, projection.Expr, aggregateRow, params, legacy)
			if err != nil {
				return nil, nil, err
			}
			values[name] = value
		case parser.NodeKindBinaryExpr, parser.NodeKindCaseExpr, parser.NodeKindCastExpr:
			name, err := virtualProjectionName(src, doc, projection)
			if err != nil {
				return nil, nil, err
			}
			columns = append(columns, name)
			value, ok, err := db.virtualExprValue(ctx, src, doc, projection.Expr, aggregateRow, params, legacy)
			if err != nil {
				return nil, nil, err
			}
			if ok {
				values[name] = value
			} else {
				values[name] = nil
			}
		case parser.NodeKindFunctionExpr:

			name, err := virtualProjectionName(src, doc, projection)
			if err != nil {
				return nil, nil, err
			}
			columns = append(columns, name)
			var value any
			if virtualFunctionNameIsCollectionAggregate(src, doc, projection.Expr) {
				value, err = db.evaluateVirtualCollectionAggregate(ctx, src, doc, projection.Expr, rows, params, legacy)
			} else {
				value, _, err = db.virtualExprValue(ctx, src, doc, projection.Expr, aggregateRow, params, legacy)
			}
			if err != nil {
				return nil, nil, err
			}
			values[name] = value
		default:
			return nil, nil, fmt.Errorf("aggregate virtual SELECT supports aggregate and window projections only")
		}
	}
	// An ungrouped aggregate forms one group, even on empty input. Keep
	// expression IDs and aliases until HAVING has evaluated that group.
	if stmt.HavingExpr.Kind != parser.NodeKindUnknown {
		ok, err := db.evalVirtualExpr(ctx, src, doc, stmt.HavingExpr, aggregateRow, params, legacy)
		if err != nil {
			return nil, nil, err
		}
		if !ok {
			return nil, columns, nil
		}
	}
	// The aggregate evaluator also stores expression IDs and legacy names
	// for intermediate lookups. Only projected keys belong in a final row.
	// A window pass still needs the intermediate values.
	if !virtualSelectHasWindow(doc, stmt) {
		for key := range values {
			if !slices.Contains(columns, key) {
				delete(values, key)
			}
		}
	}
	return []virtualSQLRow{{Values: values}}, columns, nil
}

// projectVirtualGroupedAggregateRows evaluates the grouped SELECT shape used
// by aggregate queries whose HAVING clause contains a scalar subquery.  The
// physical planner cannot retain the correlated virtual scope for that shape,
// so grouping and HAVING are performed over the already epoch-visible rows.
func (db *Database) projectVirtualGroupedAggregateRows(ctx context.Context, src []byte, doc *parser.QueryDoc, stmt *parser.SelectStmt, rows []virtualSQLRow, params *optimizer.ParameterSet, legacy QueryParams) ([]virtualSQLRow, []string, error) {
	type virtualGroup struct {
		rows []virtualSQLRow
	}
	groups := make(map[any]*virtualGroup)
	order := make([]any, 0)
	for _, row := range rows {
		var key any
		var composite strings.Builder
		for _, ref := range stmt.GroupBy {
			value, ok, err := db.virtualExprValue(ctx, src, doc, ref, row, params, legacy)
			if err != nil {
				return nil, nil, err
			}
			if !ok {
				value = nil
			}
			part, err := distinctAggregateKey(value)
			if err != nil {
				return nil, nil, err
			}
			if len(stmt.GroupBy) == 1 {
				key = part
				break
			}
			// Length framing also permits embedded delimiters in text keys.
			component := aggregateValueKey(part)
			composite.WriteString(strconv.Itoa(len(component)))
			composite.WriteByte(':')
			composite.WriteString(component)
		}
		if len(stmt.GroupBy) > 1 {
			key = composite.String()
		}
		if _, exists := groups[key]; !exists {
			groups[key] = &virtualGroup{}
			order = append(order, key)
		}
		groups[key].rows = append(groups[key].rows, row)
	}

	columns := make([]string, 0, stmt.ProjectionsCount)
	for j := int32(0); j < stmt.ProjectionsCount; j++ {
		projection := &doc.Projections[stmt.ProjectionsStart+j]
		name, err := virtualProjectionName(src, doc, projection)
		if err != nil {
			return nil, nil, err
		}
		columns = append(columns, name)
	}

	out := make([]virtualSQLRow, 0, len(order))
	for _, key := range order {
		group := groups[key]
		if len(group.rows) == 0 {
			continue
		}
		representative := group.rows[0]
		havingRow := virtualSQLRow{ID: representative.ID, Values: cloneVisibleVirtualValues(representative)}
		if havingRow.Values == nil {
			havingRow.Values = make(map[string]interface{})
		}
		// Keep projection aliases first for unqualified lookups while
		// retaining the original bindings for qualified group expressions.
		if len(representative.Scopes) > 0 {
			havingRow.Scopes = overlayVirtualRow(representative, havingRow).Scopes
		}
		if err := db.materializeVirtualAggregates(ctx, src, doc, stmt, group.rows, &havingRow, params, legacy); err != nil {
			return nil, nil, err
		}
		for j := int32(0); j < stmt.ProjectionsCount; j++ {
			projection := &doc.Projections[stmt.ProjectionsStart+j]
			switch projection.Expr.Kind {
			case parser.NodeKindAggregateExpr:
				if projection.Expr.ID < 0 || int(projection.Expr.ID) >= len(doc.AggregateExprs) {
					return nil, nil, fmt.Errorf("invalid aggregate expression reference")
				}
				ae := &doc.AggregateExprs[projection.Expr.ID]
				if ae.HasWindow {
					continue
				}
				value, ok, err := db.virtualExprValue(ctx, src, doc, projection.Expr, havingRow, params, legacy)
				if err != nil {
					return nil, nil, err
				}
				if !ok {
					continue
				}
				if projection.AliasEnd > projection.Alias {
					havingRow.Values[sourceSpan(src, projection.Alias, projection.AliasEnd)] = value
				}
			case parser.NodeKindFunctionExpr:
				if !virtualFunctionNameIsCollectionAggregate(src, doc, projection.Expr) {
					continue
				}
				value, err := db.evaluateVirtualCollectionAggregate(ctx, src, doc, projection.Expr, group.rows, params, legacy)
				if err != nil {
					return nil, nil, err
				}
				fn := doc.FunctionExprs[projection.Expr.ID]
				fnName := sourceSpan(src, fn.NameStart, fn.NameEnd)
				havingRow.Values[fnName] = value
				if projection.AliasEnd > projection.Alias {
					havingRow.Values[sourceSpan(src, projection.Alias, projection.AliasEnd)] = value
				}
			}
			if projection.Expr.Kind != parser.NodeKindFunctionExpr && projection.AliasEnd > projection.Alias {
				value, ok, err := db.virtualExprValue(ctx, src, doc, projection.Expr, havingRow, params, legacy)
				if err != nil {
					return nil, nil, err
				}
				if ok {
					havingRow.Values[sourceSpan(src, projection.Alias, projection.AliasEnd)] = value
				}
			}
		}
		if stmt.HavingExpr.Kind != parser.NodeKindUnknown {
			ok, err := db.evalVirtualExpr(ctx, src, doc, stmt.HavingExpr, havingRow, params, legacy)
			if err != nil {
				return nil, nil, err
			}
			if !ok {
				continue
			}
		}
		values := make(map[string]interface{}, stmt.ProjectionsCount)
		for j := int32(0); j < stmt.ProjectionsCount; j++ {
			projection := &doc.Projections[stmt.ProjectionsStart+j]
			name := columns[j]
			var value interface{}
			var ok bool
			var err error
			switch projection.Expr.Kind {
			case parser.NodeKindIdentifier:
				value, ok = virtualIdentifierValue(src, &doc.Identifiers[projection.Expr.ID], representative)
			case parser.NodeKindAggregateExpr:
				ae := &doc.AggregateExprs[projection.Expr.ID]
				if ae.HasWindow {
					// Window aggregates are evaluated in the subsequent window pass.
					continue
				}
				value, ok, err = db.virtualExprValue(ctx, src, doc, projection.Expr, havingRow, params, legacy)
			case parser.NodeKindBinaryExpr:
				value, ok, err = db.virtualExprValue(ctx, src, doc, projection.Expr, havingRow, params, legacy)
			case parser.NodeKindFunctionExpr:
				if virtualFunctionNameIsCollectionAggregate(src, doc, projection.Expr) {
					value, err = db.evaluateVirtualCollectionAggregate(ctx, src, doc, projection.Expr, group.rows, params, legacy)
					ok = true
				} else if projection.Expr.ID >= 0 && int(projection.Expr.ID) < len(doc.FunctionExprs) && doc.FunctionExprs[projection.Expr.ID].HasWindow {
					// Window values are evaluated in the subsequent window pass.
					continue
				} else {
					value, ok, err = db.virtualExprValue(ctx, src, doc, projection.Expr, havingRow, params, legacy)
				}
			case parser.NodeKindSubqueryExpr:
				value, ok, err = db.virtualSubqueryValue(ctx, src, doc, projection.Expr, representative, params, legacy)
			case parser.NodeKindCaseExpr, parser.NodeKindCastExpr:
				value, ok, err = db.virtualExprValue(ctx, src, doc, projection.Expr, havingRow, params, legacy)
			default:
				return nil, nil, fmt.Errorf("unsupported grouped virtual projection")
			}
			if err != nil {
				return nil, nil, err
			}
			if ok {
				values[name] = value
			} else {
				values[name] = nil
			}
		}
		out = append(out, virtualSQLRow{ID: representative.ID, Values: values})
	}
	return out, columns, nil
}

func virtualProjectionName(src []byte, doc *parser.QueryDoc, projection *parser.Projection) (string, error) {
	if projection == nil {
		return "", fmt.Errorf("nil virtual projection")
	}
	name := ""
	switch projection.Expr.Kind {
	case parser.NodeKindIdentifier:
		id := &doc.Identifiers[projection.Expr.ID]
		name = sourceSpan(src, id.Start, id.End)
	case parser.NodeKindAggregateExpr:
		if projection.Expr.ID < 0 || int(projection.Expr.ID) >= len(doc.AggregateExprs) {
			return "", fmt.Errorf("invalid aggregate projection reference")
		}
		name = aggregateColumnName(uint8(doc.AggregateExprs[projection.Expr.ID].Func))
	case parser.NodeKindSubqueryExpr:
		name = "scalar_subquery"
	case parser.NodeKindFunctionExpr:
		if projection.Expr.ID < 0 || int(projection.Expr.ID) >= len(doc.FunctionExprs) {
			return "", fmt.Errorf("invalid function projection reference")
		}
		fn := &doc.FunctionExprs[projection.Expr.ID]
		name = sourceSpan(src, fn.NameStart, fn.NameEnd)
	case parser.NodeKindCaseExpr:
		name = "case"
	case parser.NodeKindCastExpr:
		name = "cast"
	case parser.NodeKindBinaryExpr:
		name = "expression"
	default:
		return "", fmt.Errorf("unsupported virtual projection %d", projection.Expr.Kind)
	}
	if projection.AliasEnd > projection.Alias {
		name = sourceSpan(src, projection.Alias, projection.AliasEnd)
	}
	return name, nil
}

// virtualAggregateExprKey distinguishes aggregate expressions with the same
// function name. SUM(alpha) and SUM(alpha + beta) must remain separate values
// when a later expression combines them.
func virtualAggregateExprKey(id int32) string {
	return "__virtual_aggregate_" + strconv.FormatInt(int64(id), 10)
}

func (db *Database) materializeVirtualAggregates(ctx context.Context, src []byte, doc *parser.QueryDoc, stmt *parser.SelectStmt, rows []virtualSQLRow, aggregateRow *virtualSQLRow, params *optimizer.ParameterSet, legacy QueryParams) error {
	if aggregateRow == nil {
		return fmt.Errorf("nil virtual aggregate row")
	}
	if aggregateRow.Values == nil {
		aggregateRow.Values = make(map[string]interface{})
	}
	refs := make(map[int32]struct{})
	for i := int32(0); i < stmt.ProjectionsCount; i++ {
		collectVirtualAggregateRefs(doc, doc.Projections[stmt.ProjectionsStart+i].Expr, refs)
	}
	collectVirtualAggregateRefs(doc, stmt.HavingExpr, refs)
	for id := range refs {
		if id < 0 || int(id) >= len(doc.AggregateExprs) {
			return fmt.Errorf("invalid aggregate expression reference")
		}
		ae := &doc.AggregateExprs[id]
		if ae.HasWindow {
			continue
		}
		value, err := db.evaluateVirtualAggregate(ctx, src, doc, ae, rows, params, legacy)
		if err != nil {
			return err
		}
		aggregateRow.Values[virtualAggregateExprKey(id)] = value
		// Keep the legacy function-name slot for existing direct aggregate and
		// HAVING paths. Expression-identity lookup remains authoritative.
		name := aggregateColumnName(uint8(ae.Func))
		if _, exists := aggregateRow.Values[name]; !exists {
			aggregateRow.Values[name] = value
		}
	}
	return nil
}

func collectVirtualAggregateRefs(doc *parser.QueryDoc, ref parser.NodeRef, seen map[int32]struct{}) {
	if doc == nil || ref.Kind == parser.NodeKindUnknown {
		return
	}
	switch ref.Kind {
	case parser.NodeKindAggregateExpr:
		if ref.ID >= 0 && int(ref.ID) < len(doc.AggregateExprs) {
			seen[ref.ID] = struct{}{}
		}
	case parser.NodeKindBinaryExpr:
		if ref.ID >= 0 && int(ref.ID) < len(doc.BinaryExprs) {
			be := doc.BinaryExprs[ref.ID]
			collectVirtualAggregateRefs(doc, be.Left, seen)
			collectVirtualAggregateRefs(doc, be.Right, seen)
		}
	case parser.NodeKindUnaryExpr:
		if ref.ID >= 0 && int(ref.ID) < len(doc.UnaryExprs) {
			collectVirtualAggregateRefs(doc, doc.UnaryExprs[ref.ID].Expr, seen)
		}
	case parser.NodeKindCaseExpr:
		if ref.ID >= 0 && int(ref.ID) < len(doc.CaseExprs) {
			ce := doc.CaseExprs[ref.ID]
			for i := int32(0); i < ce.WhensCount; i++ {
				when := doc.CaseWhens[ce.WhensStart+i]
				collectVirtualAggregateRefs(doc, when.Condition, seen)
				collectVirtualAggregateRefs(doc, when.Value, seen)
			}
			if ce.HasElse {
				collectVirtualAggregateRefs(doc, ce.Else, seen)
			}
		}
	case parser.NodeKindFunctionExpr:
		if ref.ID >= 0 && int(ref.ID) < len(doc.FunctionExprs) {
			fn := doc.FunctionExprs[ref.ID]
			for i := int32(0); i < fn.ArgsCount; i++ {
				collectVirtualAggregateRefs(doc, doc.FunctionArgs[fn.ArgsStart+i], seen)
			}
		}
	case parser.NodeKindBetweenExpr:
		if ref.ID >= 0 && int(ref.ID) < len(doc.BetweenExprs) {
			between := doc.BetweenExprs[ref.ID]
			collectVirtualAggregateRefs(doc, between.Expr, seen)
			collectVirtualAggregateRefs(doc, between.Lower, seen)
			collectVirtualAggregateRefs(doc, between.Upper, seen)
		}
	case parser.NodeKindInExpr:
		if ref.ID >= 0 && int(ref.ID) < len(doc.InExprs) {
			in := doc.InExprs[ref.ID]
			collectVirtualAggregateRefs(doc, in.Expr, seen)
			for i := int32(0); i < in.ListCount; i++ {
				collectVirtualAggregateRefs(doc, doc.Nodes[in.ListStart+i], seen)
			}
		}
	}
}

func (db *Database) evaluateVirtualAggregate(ctx context.Context, src []byte, doc *parser.QueryDoc, ae *parser.AggregateExpr, rows []virtualSQLRow, params *optimizer.ParameterSet, legacy QueryParams) (interface{}, error) {
	if ae == nil {
		return nil, fmt.Errorf("nil aggregate expression")
	}
	if ae.OrderedSet {
		return db.evaluateOrderedSetAggregate(ctx, src, doc, ae, rows, params, legacy)
	}
	// Reduction produces a complete weighted input, never a mixture.
	// Its COUNT arguments are guaranteed non-null by planWalkReduction.
	if ae.Func == parser.AggCount && !ae.Distinct && len(rows) > 0 {
		if first, ok := rows[0].Values[walkWeightKey].(walkWeight); ok {
			total := first
			for _, row := range rows[1:] {
				total += row.Values[walkWeightKey].(walkWeight)
			}
			return int64(total), nil
		}
	}
	count := int64(0)
	var sum float64
	var minValue, maxValue interface{}
	seen := make(map[any]struct{})
	hasValue := false
	for _, row := range rows {
		var value interface{}
		valueOK := true
		if ae.Expr.Kind != parser.NodeKindUnknown {
			var err error
			value, valueOK, err = db.virtualExprValue(ctx, src, doc, ae.Expr, row, params, legacy)
			if err != nil {
				return nil, err
			}
		}
		if ae.Expr.Kind == parser.NodeKindUnknown {
			value = row.ID
			valueOK = true
		}
		if !valueOK || value == nil {
			continue
		}
		if ae.Distinct {
			key, err := distinctAggregateKey(value)
			if err != nil {
				return nil, err
			}
			if _, exists := seen[key]; exists {
				continue
			}
			seen[key] = struct{}{}
		}
		if ae.Func == parser.AggCount {
			count++
			continue
		}
		if !hasValue {
			minValue, maxValue = value, value
			hasValue = true
		} else {
			if aggregateValueLess(value, minValue) {
				minValue = value
			}
			if aggregateValueLess(maxValue, value) {
				maxValue = value
			}
		}
		if ae.Func == parser.AggSum || ae.Func == parser.AggAvg {
			n, ok := toFloat(value)
			if !ok {
				return nil, fmt.Errorf("aggregate %s requires numeric values", aggregateColumnName(uint8(ae.Func)))
			}
			sum += n
		}
		count++
	}
	if ae.Func == parser.AggCount {
		return count, nil
	}
	if !hasValue {
		return nil, nil
	}
	switch ae.Func {
	case parser.AggSum:
		return sum, nil
	case parser.AggAvg:
		return sum / float64(count), nil
	case parser.AggMin:
		return minValue, nil
	case parser.AggMax:
		return maxValue, nil
	default:
		return nil, fmt.Errorf("unsupported aggregate function %d", ae.Func)
	}
}

func (db *Database) evaluateVirtualCollectionAggregate(ctx context.Context, src []byte, doc *parser.QueryDoc, ref parser.NodeRef, rows []virtualSQLRow, params *optimizer.ParameterSet, legacy QueryParams) (interface{}, error) {
	if !virtualFunctionNameIsCollectionAggregate(src, doc, ref) {
		return nil, fmt.Errorf("unsupported collection aggregate")
	}
	fn := doc.FunctionExprs[ref.ID]
	name := sourceSpan(src, fn.NameStart, fn.NameEnd)
	if fn.ArgsCount < 1 || (strings.EqualFold(name, "string_agg") && fn.ArgsCount != 2) || (strings.EqualFold(name, "array_agg") && fn.ArgsCount != 1) {
		return nil, fmt.Errorf("%s expects %d argument(s)", strings.ToUpper(name), map[bool]int{true: 2, false: 1}[strings.EqualFold(name, "string_agg")])
	}

	values := make([]interface{}, 0, len(rows))
	var delimiter string
	if strings.EqualFold(name, "string_agg") && len(rows) > 0 {
		delimiterValue, ok, err := db.virtualExprValue(ctx, src, doc, doc.FunctionArgs[fn.ArgsStart+1], rows[0], params, legacy)
		if err != nil {
			return nil, err
		}
		if !ok || delimiterValue == nil {
			return nil, nil
		}
		delimiter = virtualAggregateText(delimiterValue)
	}

	for _, row := range rows {
		value, ok, err := db.virtualExprValue(ctx, src, doc, doc.FunctionArgs[fn.ArgsStart], row, params, legacy)
		if err != nil {
			return nil, err
		}
		if strings.EqualFold(name, "array_agg") {
			if !ok {
				value = nil
			}
			values = append(values, value)
			continue
		}
		if !ok || value == nil {
			continue
		}
		values = append(values, virtualAggregateText(value))
	}
	if len(values) == 0 {
		return nil, nil
	}
	if strings.EqualFold(name, "string_agg") {
		var out strings.Builder
		for i, value := range values {
			if i > 0 {
				out.WriteString(delimiter)
			}
			out.WriteString(value.(string))
		}
		return out.String(), nil
	}
	return values, nil
}

func virtualAggregateText(value interface{}) string {
	switch v := value.(type) {
	case string:
		return v
	case []byte:
		return string(v)
	case nil:
		return ""
	default:
		return fmt.Sprint(v)
	}
}

type orderedSetValue struct {
	value interface{}
	valid bool
}

// evaluateOrderedSetAggregate implements the high-value PostgreSQL ordered
// set aggregates for scalar and grouped queries. Values are sorted according
// to the WITHIN GROUP order expression; NULL order values are ignored, as
// they cannot contribute to a percentile or mode result.
func (db *Database) evaluateOrderedSetAggregate(ctx context.Context, src []byte, doc *parser.QueryDoc, ae *parser.AggregateExpr, rows []virtualSQLRow, params *optimizer.ParameterSet, legacy QueryParams) (interface{}, error) {
	if ae.OrderExpr.Kind == parser.NodeKindUnknown {
		return nil, fmt.Errorf("ordered-set aggregate is missing WITHIN GROUP ORDER BY expression")
	}
	values := make([]orderedSetValue, 0, len(rows))
	for _, row := range rows {
		value, ok, err := db.virtualExprValue(ctx, src, doc, ae.OrderExpr, row, params, legacy)
		if err != nil {
			return nil, err
		}
		if ok && value != nil {
			values = append(values, orderedSetValue{value: value, valid: true})
		}
	}
	if len(values) == 0 {
		return nil, nil
	}
	sort.SliceStable(values, func(i, j int) bool {
		cmp := compareVirtualValues(values[i].value, values[j].value)
		if ae.OrderDesc {
			return cmp > 0
		}
		return cmp < 0
	})

	switch ae.Func {
	case parser.AggMode:
		best := values[0].value
		bestCount := 0
		for i := 0; i < len(values); {
			j := i + 1
			for j < len(values) && compareVirtualValues(values[i].value, values[j].value) == 0 {
				j++
			}
			if j-i > bestCount {
				best, bestCount = values[i].value, j-i
			}
			i = j
		}
		return best, nil
	case parser.AggPercentileCont, parser.AggPercentileDisc:
		if ae.Expr.Kind == parser.NodeKindUnknown {
			return nil, fmt.Errorf("ordered-set percentile is missing fraction")
		}
		fractionValue, ok, err := db.virtualExprValue(ctx, src, doc, ae.Expr, virtualSQLRow{}, params, legacy)
		if err != nil {
			return nil, err
		}
		if !ok || fractionValue == nil {
			return nil, nil
		}
		fraction, ok := toFloat(fractionValue)
		if !ok || fraction < 0 || fraction > 1 {
			return nil, fmt.Errorf("ordered-set percentile fraction must be between 0 and 1")
		}
		if ae.Func == parser.AggPercentileDisc {
			index := int(math.Ceil(fraction*float64(len(values)))) - 1
			if index < 0 {
				index = 0
			}
			if index >= len(values) {
				index = len(values) - 1
			}
			return values[index].value, nil
		}
		if len(values) == 1 {
			value, ok := toFloat(values[0].value)
			if !ok {
				return nil, fmt.Errorf("PERCENTILE_CONT requires numeric ORDER BY values")
			}
			return value, nil
		}
		position := fraction * float64(len(values)-1)
		lower := int(math.Floor(position))
		upper := int(math.Ceil(position))
		lowerValue, lowerOK := toFloat(values[lower].value)
		upperValue, upperOK := toFloat(values[upper].value)
		if !lowerOK || !upperOK {
			return nil, fmt.Errorf("PERCENTILE_CONT requires numeric ORDER BY values")
		}
		if lower == upper {
			return lowerValue, nil
		}
		weight := position - float64(lower)
		return lowerValue + (upperValue-lowerValue)*weight, nil
	default:
		return nil, fmt.Errorf("unsupported ordered-set aggregate %d", ae.Func)
	}
}

// Scalar keys retain their SQL representation without formatting each row.
// Encode compound values with element boundaries and deterministic map order.
func distinctAggregateKey(value any) (any, error) {
	value = materializeSQLJSONValue(value)
	switch value.(type) {
	case nil, string, bool, int, int32, int64, uint32, uint64, float32, float64, time.Time:
		return value, nil
	}
	value, _ = publicCypherValue(value)
	encoded, err := json.Marshal(value)
	if err != nil {
		return nil, err
	}
	return struct {
		kind reflect.Type
		data string
	}{reflect.TypeOf(value), string(encoded)}, nil
}

func aggregateValueKey(value interface{}) string {
	return fmt.Sprintf("%T:%v", value, value)
}

func aggregateValueLess(left, right interface{}) bool {
	return compareVirtualValues(left, right) < 0
}

func compareVirtualValues(left, right interface{}) int {
	lf, lok := toFloat(left)
	rf, rok := toFloat(right)
	if lok && rok {
		switch {
		case lf < rf:
			return -1
		case lf > rf:
			return 1
		default:
			return 0
		}
	}
	ls, rs := recordMetaToString(left), recordMetaToString(right)
	if ls < rs {
		return -1
	}
	if ls > rs {
		return 1
	}
	return 0
}

func (db *Database) virtualSubqueryValue(ctx context.Context, src []byte, doc *parser.QueryDoc, ref parser.NodeRef, outer virtualSQLRow, params *optimizer.ParameterSet, legacy QueryParams) (interface{}, bool, error) {
	if ref.Kind != parser.NodeKindSubqueryExpr || ref.ID < 0 || int(ref.ID) >= len(doc.SubqueryExprs) {
		return nil, false, fmt.Errorf("invalid scalar subquery reference")
	}
	if mode, stmt := graphSubquery(doc, ref); mode != "" {
		return db.evaluateGraphSubquery(ctx, src, doc, mode, stmt, outer, params, legacy)
	}
	sq := &doc.SubqueryExprs[ref.ID]
	if sq.Stmt.Kind != parser.NodeKindSelectStmt || sq.Stmt.ID < 0 || int(sq.Stmt.ID) >= len(doc.SelectStmts) {
		return nil, false, fmt.Errorf("invalid scalar subquery SELECT")
	}
	rows, columns, err := db.virtualRelationRows(ctx, src, doc, &doc.SelectStmts[sq.Stmt.ID], &outer, params, legacy)
	if err != nil {
		return nil, false, err
	}
	if sq.Exists {
		return len(rows) > 0, true, nil
	}
	if len(rows) == 0 {
		// A scalar subquery with no rows is SQL NULL.
		return nil, true, nil
	}
	value, ok := firstVirtualValue(rows[0], columns)
	if !ok {
		return nil, true, nil
	}
	return value, true, nil
}

func (db *Database) evalVirtualExpr(ctx context.Context, src []byte, doc *parser.QueryDoc, ref parser.NodeRef, row virtualSQLRow, params *optimizer.ParameterSet, legacy QueryParams) (bool, error) {
	if scalarPlan(ctx, doc) != nil {
		value, ok, err := db.virtualExprValue(ctx, src, doc, ref, row, params, legacy)
		if err != nil {
			return false, err
		}
		if !ok {
			return false, fmt.Errorf("unsupported predicate expression")
		}
		if value == nil {
			return false, nil
		}
		b, ok := value.(bool)
		if !ok {
			return false, fmt.Errorf("predicate must be boolean")
		}
		return b, nil
	}
	if mixedGraphReadFrom(ctx) != nil {
		switch ref.Kind {
		case parser.NodeKindIdentifier, parser.NodeKindInExpr,
			parser.NodeKindBetweenExpr, parser.NodeKindUnaryExpr:
			value, handled, err := db.evaluateComposedPredicate(ctx, src, doc, ref, row, params, legacy)
			if handled || err != nil {
				matches, _ := value.(bool)
				return matches, err
			}
		case parser.NodeKindBinaryExpr:
			be := &doc.BinaryExprs[ref.ID]
			switch lexer.Kind(be.Operator) {
			case lexer.KindAnd, lexer.KindOr, lexer.KindEquals, lexer.KindNotEqual,
				lexer.KindLessThan, lexer.KindLessEqual, lexer.KindGreaterThan, lexer.KindGreaterEqual:
				value, _, err := db.virtualExprValue(ctx, src, doc, ref, row, params, legacy)
				matches, _ := value.(bool)
				return matches, err
			}
			if be.NullTest != parser.NullTestNone {
				value, _, err := db.virtualExprValue(ctx, src, doc, ref, row, params, legacy)
				matches, _ := value.(bool)
				return matches, err
			}
		}
	}
	switch ref.Kind {
	case parser.NodeKindCaseExpr, parser.NodeKindCastExpr:
		value, ok, err := db.virtualExprValue(ctx, src, doc, ref, row, params, legacy)
		if err != nil || !ok || value == nil {
			return false, err
		}
		if boolean, isBool := value.(bool); isBool {
			return boolean, nil
		}
		return true, nil
	case parser.NodeKindBinaryExpr:
		be := &doc.BinaryExprs[ref.ID]
		if be.Operator == uint8(lexer.KindAnd) {
			left, err := db.evalVirtualExpr(ctx, src, doc, be.Left, row, params, legacy)
			if err != nil || !left {
				return left, err
			}
			return db.evalVirtualExpr(ctx, src, doc, be.Right, row, params, legacy)
		}
		if be.Operator == uint8(lexer.KindOr) {
			left, err := db.evalVirtualExpr(ctx, src, doc, be.Left, row, params, legacy)
			if err != nil || left {
				return left, err
			}
			return db.evalVirtualExpr(ctx, src, doc, be.Right, row, params, legacy)
		}
		left, lok, err := db.virtualExprValue(ctx, src, doc, be.Left, row, params, legacy)
		if err != nil {
			return false, err
		}
		if be.NullTest != parser.NullTestNone {
			isNull := !lok || left == nil
			if be.NullTest == parser.NullTestIsNull {
				return isNull, nil
			}
			return !isNull, nil
		}
		right, rok, err := db.virtualExprValue(ctx, src, doc, be.Right, row, params, legacy)
		if err != nil {
			return false, err
		}
		if !lok || !rok || left == nil || right == nil {
			return false, nil
		}
		switch be.Operator {
		case uint8(lexer.KindEquals):
			return sqlValueEqual(left, right), nil
		case uint8(lexer.KindGreaterThan):
			return compareVirtualValues(left, right) > 0, nil
		case uint8(lexer.KindLessThan):
			return compareVirtualValues(left, right) < 0, nil
		case uint8(lexer.KindGreaterEqual):
			return compareVirtualValues(left, right) >= 0, nil
		case uint8(lexer.KindLessEqual):
			return compareVirtualValues(left, right) <= 0, nil
		case uint8(lexer.KindNotEqual):
			return !sqlValueEqual(left, right), nil
		case uint8(lexer.KindLike), uint8(lexer.KindILike):
			return virtualLikeMatch(recordMetaToString(left), recordMetaToString(right), be.Operator == uint8(lexer.KindILike)), nil
		case uint8(lexer.KindJSONContains), uint8(lexer.KindJSONContainedBy), uint8(lexer.KindJSONExists),
			uint8(lexer.KindJSONAny), uint8(lexer.KindJSONAll), uint8(lexer.KindJSONPathExists), uint8(lexer.KindFTSMatch):
			matched, _, evalErr := evaluateJSONBinary(be.Operator, left, right)
			if evalErr != nil {
				return false, evalErr
			}
			boolean, _ := matched.(bool)
			return boolean, nil
		default:
			return false, nil
		}
	case parser.NodeKindBetweenExpr:
		bw := &doc.BetweenExprs[ref.ID]
		value, vok, err := db.virtualExprValue(ctx, src, doc, bw.Expr, row, params, legacy)
		if err != nil || !vok || value == nil {
			return false, err
		}
		lower, lok, err := db.virtualExprValue(ctx, src, doc, bw.Lower, row, params, legacy)
		if err != nil || !lok || lower == nil {
			return false, err
		}
		upper, uok, err := db.virtualExprValue(ctx, src, doc, bw.Upper, row, params, legacy)
		if err != nil || !uok || upper == nil {
			return false, err
		}
		matched := compareVirtualValues(value, lower) >= 0 && compareVirtualValues(value, upper) <= 0
		if bw.Not {
			return !matched, nil
		}
		return matched, nil
	case parser.NodeKindInExpr:
		in := &doc.InExprs[ref.ID]
		value, ok, err := db.virtualExprValue(ctx, src, doc, in.Expr, row, params, legacy)
		if err != nil || !ok || value == nil {
			return false, err
		}
		matched := false
		if in.HasSubquery {
			if semijoin, optimized := virtualGraphSemijoinFromContext(ctx); optimized && semijoin.subqueryID == in.Subquery.ID {
				_, matched = semijoin.candidateSet[recordMetaToString(value)]
				if in.Not && !matched && semijoin.subqueryHasNull {
					return false, nil
				}
			} else {
				candidate, exists, err := db.virtualSubqueryRows(ctx, src, doc, in.Subquery, row, params, legacy)
				if err != nil {
					return false, err
				}
				if exists {
					for _, subrow := range candidate {
						candidateValue, candidateOK := firstVirtualValue(subrow, nil)
						if candidateOK && candidateValue != nil && sqlValueEqual(value, candidateValue) {
							matched = true
							break
						}
					}
				}
			}
		} else {
			for i := int32(0); i < in.ListCount; i++ {
				candidate, candidateOK, err := db.virtualExprValue(ctx, src, doc, doc.Nodes[in.ListStart+i], row, params, legacy)
				if err != nil {
					return false, err
				}
				if candidateOK && candidate != nil && sqlValueEqual(value, candidate) {
					matched = true
					break
				}
			}
			if in.IsParam {
				parameter, parameterOK, parameterErr := db.virtualExprValue(ctx, src, doc, in.ParamRef, row, params, legacy)
				if parameterErr != nil {
					return false, parameterErr
				}
				if !parameterOK {
					return false, fmt.Errorf("IN expects list parameter; parameter is not bound")
				}
				candidates, listErr := virtualInParameterValues(parameter)
				if listErr != nil {
					return false, listErr
				}
				for _, candidate := range candidates {
					if candidate != nil && sqlValueEqual(value, candidate) {
						matched = true
						break
					}
				}
			}
		}
		if in.Not {
			return !matched, nil
		}
		return matched, nil
	case parser.NodeKindSubqueryExpr:
		value, ok, err := db.virtualSubqueryValue(ctx, src, doc, ref, row, params, legacy)
		if err != nil || !ok || value == nil {
			return false, err
		}
		if boolean, ok := value.(bool); ok {
			return boolean, nil
		}
		return true, nil
	case parser.NodeKindUnaryExpr:
		un := &doc.UnaryExprs[ref.ID]
		value, err := db.evalVirtualExpr(ctx, src, doc, un.Expr, row, params, legacy)
		if err != nil {
			return false, err
		}
		if un.Operator == uint8(lexer.KindNot) {
			return !value, nil
		}
		return value, nil
	case parser.NodeKindFunctionExpr:
		value, ok, err := db.virtualExprValue(ctx, src, doc, ref, row, params, legacy)
		if err != nil || !ok || value == nil {
			return false, err
		}
		if boolean, isBool := value.(bool); isBool {
			return boolean, nil
		}
		return true, nil
	}
	return false, nil
}

func virtualInParameterValues(value interface{}) ([]interface{}, error) {
	value = materializeSQLJSONValue(value)
	if value == nil {
		return nil, fmt.Errorf("IN expects list parameter; got NULL")
	}
	rv := reflect.ValueOf(value)
	if rv.Kind() != reflect.Array && rv.Kind() != reflect.Slice {
		return nil, fmt.Errorf("IN expects list parameter; got %T", value)
	}
	if rv.Type().Elem().Kind() == reflect.Uint8 {
		return nil, fmt.Errorf("IN expects list parameter; got %T", value)
	}
	values := make([]interface{}, rv.Len())
	for i := 0; i < rv.Len(); i++ {
		values[i] = rv.Index(i).Interface()
	}
	return values, nil
}

func (db *Database) virtualExprValue(ctx context.Context, src []byte, doc *parser.QueryDoc, ref parser.NodeRef, row virtualSQLRow, params *optimizer.ParameterSet, legacy QueryParams) (interface{}, bool, error) {
	if query := groupedCypherQuery(ctx); query != nil {
		e := cypherValueEvaluator{ctx, db, src, doc, params, legacy, query}
		if value, handled, err := e.evaluate(ref, row); handled {
			return value, err == nil, err
		}
	}

	// Only composed predicates need these query-local context lookups.
	switch ref.Kind {
	case parser.NodeKindInExpr, parser.NodeKindBetweenExpr, parser.NodeKindUnaryExpr:
		if mixedGraphReadFrom(ctx) != nil || scalarPlan(ctx, doc) != nil {
			if value, handled, err := db.evaluateComposedPredicate(ctx, src, doc, ref, row, params, legacy); handled || err != nil {
				return value, err == nil, err
			}
		}
	}

	switch ref.Kind {
	case parser.NodeKindUnaryExpr:
		u := doc.UnaryExprs[ref.ID]
		v, ok, err := db.virtualExprValue(ctx, src, doc, u.Expr, row, params, legacy)
		if err != nil || v == nil {
			return v, ok, err
		}
		switch lexer.Kind(u.Operator) {
		case lexer.KindDash:
			return virtualArithmetic(int64(0), v, lexer.KindDash)
		case lexer.KindPlus:
			return v, true, nil
		}
		return nil, false, fmt.Errorf("unsupported unary expression")
	case parser.NodeKindIdentifier:
		id := &doc.Identifiers[ref.ID]
		identifierText := sourceSpan(src, id.Start, id.End)
		// TRUE/FALSE are ordinary identifier tokens in the shared lexer. The
		// virtual JSON/subquery path intentionally runs before catalog binding,
		// so recognize these literals from their source span as well as from a
		// binder-provided ResolvedKindLiteral.
		switch {
		case strings.EqualFold(identifierText, "NULL"):
			return nil, true, nil
		case strings.EqualFold(identifierText, "TRUE"):
			return true, true, nil
		case strings.EqualFold(identifierText, "FALSE"):
			return false, true, nil
		}
		if len(identifierText) >= 6 && strings.EqualFold(identifierText[:6], "array[") {
			array, ok := parseJSONArrayConstructor(identifierText)
			return array, ok, nil
		}
		// The parser keeps bracketed numeric vectors source-backed to avoid a
		// second array AST. Decode that representation here for virtual Cypher
		// expressions such as array_cosine_similarity(n.embedding, [1, 0]).
		if strings.HasPrefix(strings.TrimSpace(identifierText), "[") {
			if vector := parseVectorLiteral(strings.TrimSpace(identifierText)); len(vector) > 0 {
				return vector, true, nil
			}
		}
		if id.Start < uint32(len(src)) && (src[id.Start] == '$' || src[id.Start] == '@') && params != nil {
			if value, found := params.Lookup(src, id.Start, id.End); found {
				return virtualScalarInterface(value), true, nil
			}
		}
		value, ok := resolveVirtualIdentifier(ctx, src, id, row)
		return value, ok, nil
	case parser.NodeKindString:
		literal := &doc.Strings[ref.ID]
		if literal.End <= literal.Start+1 {
			return "", true, nil
		}
		return strings.ReplaceAll(sourceSpan(src, literal.Start+1, literal.End-1), "''", "'"), true, nil
	case parser.NodeKindNumber:
		literal := &doc.Numbers[ref.ID]
		text := sourceSpan(src, literal.Start, literal.End)
		if strings.ContainsAny(text, ".eE") {
			value, err := strconv.ParseFloat(text, 64)
			if err != nil {
				return nil, false, fmt.Errorf("invalid numeric literal %q", text)
			}
			return value, true, nil
		}
		value, err := strconv.ParseInt(text, 10, 64)
		if err == nil {
			return value, true, nil
		}
		unsigned, unsignedErr := strconv.ParseUint(text, 10, 64)
		if unsignedErr == nil {
			return unsigned, true, nil
		}
		return nil, false, fmt.Errorf("invalid numeric literal %q", text)
	case parser.NodeKindCastExpr:
		if ref.ID < 0 || int(ref.ID) >= len(doc.CastExprs) {
			return nil, false, fmt.Errorf("invalid cast expression reference")
		}
		cast := doc.CastExprs[ref.ID]
		value, ok, err := db.virtualExprValue(ctx, src, doc, cast.Expr, row, params, legacy)
		if err != nil || !ok {
			return value, ok, err
		}
		if value == nil {
			return nil, true, nil
		}
		typeName := sourceSpan(src, cast.TypeStart, cast.TypeEnd)
		typeName = strings.ToLower(strings.TrimSpace(typeName))
		switch typeName {
		case "json", "jsonb":
			if raw, rawOK := jsonCastSourceRaw(value); rawOK {
				lazy, valid := sqlJSONRuntimeFromContext(ctx).parse(raw)
				if !valid {
					return nil, false, fmt.Errorf("cannot cast value to %s: invalid JSON", typeName)
				}
				return lazy, true, nil
			}
			decoded, valid := decodeJSONValue(value)
			if !valid {
				return nil, false, fmt.Errorf("cannot cast value to %s: invalid JSON", typeName)
			}
			return decoded, true, nil
		case "text", "varchar", "character varying", "char", "string":
			if raw, rawOK := jsonDocumentRaw(value); rawOK {
				return string(raw), true, nil
			}
			if object, isObject := value.(map[string]interface{}); isObject {
				enc := util.AcquireJSONEncoder(util.EstimateJSONCapacity(object))
				var err error
				enc.Buf, err = apexjson.AppendMarshal(enc.Buf, object)
				if err != nil {
					util.ReleaseJSONEncoder(enc)
					return nil, false, err
				}
				s := string(enc.Buf)
				util.ReleaseJSONEncoder(enc)
				return s, true, nil
			}
			if array, isArray := value.([]interface{}); isArray {
				enc := util.AcquireJSONEncoder(util.EstimateJSONCapacity(array))
				var err error
				enc.Buf, err = apexjson.AppendMarshal(enc.Buf, array)
				if err != nil {
					util.ReleaseJSONEncoder(enc)
					return nil, false, err
				}
				s := string(enc.Buf)
				util.ReleaseJSONEncoder(enc)
				return s, true, nil
			}
			return recordMetaToString(value), true, nil
		case "uuid":
			text := recordMetaToString(value)
			if !validVirtualUUID(text) {
				return nil, false, fmt.Errorf("cannot cast %q to uuid", text)
			}
			return text, true, nil
		case "int", "int2", "int4", "integer", "smallint", "bigint":
			parsed, err := strconv.ParseInt(strings.TrimSpace(recordMetaToString(value)), 10, 64)
			if err != nil {
				return nil, false, fmt.Errorf("cannot cast %q to %s: %w", recordMetaToString(value), typeName, err)
			}
			return parsed, true, nil
		case "float", "float4", "float8", "real", "double", "double precision", "numeric", "decimal":
			parsed, err := strconv.ParseFloat(strings.TrimSpace(recordMetaToString(value)), 64)
			if err != nil {
				return nil, false, fmt.Errorf("cannot cast %q to %s: %w", recordMetaToString(value), typeName, err)
			}
			return parsed, true, nil
		case "bool", "boolean":
			parsed, err := strconv.ParseBool(strings.TrimSpace(recordMetaToString(value)))
			if err != nil {
				return nil, false, fmt.Errorf("cannot cast %q to %s: %w", recordMetaToString(value), typeName, err)
			}
			return parsed, true, nil
		case "vector":
			vector := parseVectorLiteral(strings.TrimSpace(recordMetaToString(value)))
			if len(vector) == 0 {
				return nil, false, fmt.Errorf("cannot cast %q to vector", recordMetaToString(value))
			}
			return vector, true, nil
		case "timestamp", "timestamptz", "date":
			instant, err := time.Parse(time.RFC3339Nano, strings.TrimSpace(recordMetaToString(value)))
			if err != nil {
				return nil, false, fmt.Errorf("cannot cast %q to %s: %w", recordMetaToString(value), typeName, err)
			}
			return instant, true, nil
		default:
			// Never silently treat an unknown cast target as the source type.
			// That would make a typo such as ::jston appear to succeed while
			// returning a value with the wrong SQL type and semantics.
			return nil, false, fmt.Errorf("unsupported cast target type %q", typeName)
		}
	case parser.NodeKindCaseExpr:
		if ref.ID < 0 || int(ref.ID) >= len(doc.CaseExprs) {
			return nil, false, fmt.Errorf("invalid CASE expression reference")
		}
		ce := doc.CaseExprs[ref.ID]
		if ce.WhensStart < 0 || ce.WhensCount < 0 || ce.WhensStart+ce.WhensCount > int32(len(doc.CaseWhens)) {
			return nil, false, fmt.Errorf("invalid CASE branch range")
		}
		operandRef := cypherCaseOperand(ce)
		var operand interface{}
		if operandRef.Kind != parser.NodeKindUnknown {
			value, _, err := db.virtualExprValue(ctx, src, doc, operandRef, row, params, legacy)
			if err != nil {
				return nil, false, err
			}
			operand = value
		}
		for i := int32(0); i < ce.WhensCount; i++ {
			when := doc.CaseWhens[ce.WhensStart+i]
			var matched bool
			var err error
			if operandRef.Kind == parser.NodeKindUnknown {
				matched, err = db.evalVirtualExpr(ctx, src, doc, when.Condition, row, params, legacy)
			} else {
				var value interface{}
				value, _, err = db.virtualExprValue(ctx, src, doc, when.Condition, row, params, legacy)
				matched = sqlValueEqual(operand, value)
			}
			if err != nil {
				return nil, false, err
			}
			if matched {
				return db.virtualExprValue(ctx, src, doc, when.Value, row, params, legacy)
			}
		}
		if ce.HasElse {
			return db.virtualExprValue(ctx, src, doc, ce.Else, row, params, legacy)
		}
		return nil, true, nil
	case parser.NodeKindBinaryExpr:
		if ref.ID < 0 || int(ref.ID) >= len(doc.BinaryExprs) {
			return nil, false, fmt.Errorf("invalid binary expression reference")
		}
		be := &doc.BinaryExprs[ref.ID]
		if !isJSONOperator(be.Operator) && !isJSONPathPredicateOperator(be.Operator) && lexer.Kind(be.Operator) != lexer.KindConcat {
			return db.evaluateVirtualScalarBinary(ctx, src, doc, be, row, params, legacy)
		}
		left, leftOK, err := db.virtualExprValue(ctx, src, doc, be.Left, row, params, legacy)
		if err != nil || !leftOK {
			return nil, false, err
		}
		right, rightOK, err := db.virtualExprValue(ctx, src, doc, be.Right, row, params, legacy)
		if err != nil || !rightOK {
			return nil, false, err
		}
		return evaluateJSONBinary(be.Operator, left, right)
	case parser.NodeKindFunctionExpr:
		if ref.ID < 0 || int(ref.ID) >= len(doc.FunctionExprs) {
			return nil, false, fmt.Errorf("invalid function expression reference")
		}
		fn := doc.FunctionExprs[ref.ID]
		if fn.NameEnd > uint32(len(src)) {
			return nil, false, fmt.Errorf("invalid function name span")
		}
		if p := scalarPlan(ctx, doc); p != nil && p.calls[ref.ID].name != "" {
			call := p.calls[ref.ID]
			if call.folded {
				return call.value, true, nil
			}
			return db.scalarCall(ctx, src, doc, ref, row, params, legacy, call.name)
		}
		name := strings.ToLower(sourceSpan(src, fn.NameStart, fn.NameEnd))
		if spec, ok := relationalFunctions[name]; ok {
			if int(fn.ArgsCount) < spec.min || int(fn.ArgsCount) > spec.max {
				return nil, false, fmt.Errorf("invalid arguments for %s", name)
			}
			return db.scalarCall(ctx, src, doc, ref, row, params, legacy, name)
		}
		args := make([]interface{}, 0, fn.ArgsCount)
		for i := int32(0); i < fn.ArgsCount; i++ {
			if fn.ArgsStart+i < 0 || int(fn.ArgsStart+i) >= len(doc.FunctionArgs) {
				return nil, false, fmt.Errorf("invalid function argument reference")
			}
			value, ok, err := db.virtualExprValue(ctx, src, doc, doc.FunctionArgs[fn.ArgsStart+i], row, params, legacy)
			if err != nil {
				return nil, false, err
			}
			if !ok {
				return nil, false, nil
			}
			args = append(args, value)
		}
		switch {
		case strings.EqualFold(name, "now"):
			if len(args) != 0 {
				return nil, false, fmt.Errorf("NOW() does not accept arguments")
			}
			return time.Now().UTC(), true, nil
		default:
			if scalarPlan(ctx, doc) != nil && !functionNodeHasJSON(src, doc, ref) {
				return nil, false, fmt.Errorf("unsupported scalar function %s", name)
			}
			return evaluateJSONFunction(name, args)
		}
	case parser.NodeKindVectorFunc:
		if ref.ID < 0 || int(ref.ID) >= len(doc.VectorFuncs) {
			return nil, false, fmt.Errorf("invalid vector function reference")
		}
		vf := doc.VectorFuncs[ref.ID]
		var stored []float32
		if vf.VectorA.Kind == parser.NodeKindIdentifier && vf.VectorA.ID >= 0 && int(vf.VectorA.ID) < len(doc.Identifiers) {
			id := &doc.Identifiers[vf.VectorA.ID]
			name := sourceSpan(src, id.Start, id.End)
			qualifier := sourceSpan(src, id.QualStart, id.QualEnd)
			for _, scope := range virtualRowScopes(row) {
				if qualifier != "" && !strings.EqualFold(scope.Alias, qualifier) {
					continue
				}
				// Native Cypher WITH is evaluated before catalog binding. A
				// declared vector column therefore may not yet carry
				// ResolvedKindVector, but the row scope still contains its
				// physical []float32 value. Prefer that typed value so named
				// vector columns work through the same path as `n.vector`.
				if value, ok := lookupVirtualMapValue(scope.Values, name); ok {
					if candidate := vectorValue(value); len(candidate) > 0 {
						stored = candidate
						break
					}
				}
				if id.ResolvedKind == parser.ResolvedKindVector || strings.EqualFold(name, "vector") || strings.EqualFold(name, "embedding") || strings.EqualFold(name, "vec") {
					stored = scope.Vector
					if stored != nil {
						break
					}
				}
			}
		}
		if len(stored) == 0 {
			value, ok, err := db.virtualExprValue(ctx, src, doc, vf.VectorA, row, params, legacy)
			if err != nil || !ok {
				return value, ok, err
			}
			if value == nil {
				return nil, true, nil
			}
			stored = vectorValue(value)
		}
		queryValue, ok, err := db.virtualExprValue(ctx, src, doc, vf.VectorB, row, params, legacy)
		if err != nil || !ok || queryValue == nil {
			return nil, ok, err
		}
		query := vectorOperand(queryValue)
		if len(stored) == 0 || len(query) == 0 || len(stored) != len(query) {
			return nil, false, fmt.Errorf("vector dimension mismatch")
		}
		if vf.VectorA.Kind == parser.NodeKindIdentifier {
			keyword := lexer.KindError
			if dialect, ok := any(doc).(interface{ VectorFunctionKeyword(int32) uint8 }); ok {
				keyword = lexer.Kind(dialect.VectorFunctionKeyword(ref.ID))
			}
			if keyword == lexer.KindVectorDistance || keyword == lexer.KindSimilarity {
				id := doc.Identifiers[vf.VectorA.ID]
				alias := sourceSpan(src, id.QualStart, id.QualEnd)
				for _, scope := range virtualRowScopes(row) {
					if scope.Collection == "" || (alias != "" && !strings.EqualFold(scope.Alias, alias)) {
						continue
					}
					collection, err := db.GetCollection(scope.Collection)
					if err != nil {
						return nil, false, err
					}
					return computeVectorScore(collection, optimizer.VectorFuncProjection{QueryVector: query, IsDistance: !vf.IsMaxSim}, stored), true, nil
				}
			}
		}
		distance := util.CosineDistance_func(query, stored)
		if vf.IsMaxSim {
			return float32(1 - distance), true, nil
		}
		return distance, true, nil
	case parser.NodeKindSubqueryExpr:
		return db.virtualSubqueryValue(ctx, src, doc, ref, row, params, legacy)
	case parser.NodeKindAggregateExpr:
		if ref.ID < 0 || int(ref.ID) >= len(doc.AggregateExprs) {
			return nil, false, fmt.Errorf("invalid aggregate expression reference")
		}
		if value, ok := row.lookup("", virtualAggregateExprKey(ref.ID)); ok {
			return value, true, nil
		}
		name := aggregateColumnName(uint8(doc.AggregateExprs[ref.ID].Func))
		value, ok := row.lookup("", name)
		return value, ok, nil
	}
	return nil, false, nil
}

func vectorOperand(value any) []float32 {
	if text, ok := value.(string); ok {
		return parseVectorLiteral(strings.TrimSpace(text))
	}
	return vectorValue(value)
}

func vectorValue(value interface{}) []float32 {
	switch vector := value.(type) {
	case []float32:
		return vector
	case []float64:
		out := make([]float32, len(vector))
		for i, item := range vector {
			out[i] = float32(item)
		}
		return out
	default:
		return nil
	}
}

func (db *Database) virtualSubqueryRows(ctx context.Context, src []byte, doc *parser.QueryDoc, ref parser.NodeRef, outer virtualSQLRow, params *optimizer.ParameterSet, legacy QueryParams) ([]virtualSQLRow, bool, error) {
	if ref.Kind != parser.NodeKindSubqueryExpr || ref.ID < 0 || int(ref.ID) >= len(doc.SubqueryExprs) {
		return nil, false, fmt.Errorf("invalid IN subquery reference")
	}
	sq := &doc.SubqueryExprs[ref.ID]
	if sq.Stmt.Kind != parser.NodeKindSelectStmt || sq.Stmt.ID < 0 || int(sq.Stmt.ID) >= len(doc.SelectStmts) {
		return nil, false, fmt.Errorf("invalid IN subquery SELECT")
	}
	rows, _, err := db.virtualRelationRows(ctx, src, doc, &doc.SelectStmts[sq.Stmt.ID], &outer, params, legacy)
	return rows, true, err
}

func virtualScalarInterface(value optimizer.ScalarValue) interface{} {
	switch value.Kind {
	case optimizer.ScalarNull, optimizer.ScalarInvalid:
		return nil
	case optimizer.ScalarString, optimizer.ScalarBytes:
		return string(value.BytesData)
	case optimizer.ScalarJSON:
		return sqlLazyJSONValue{raw: value.BytesData}
	case optimizer.ScalarInt:
		return value.Int
	case optimizer.ScalarFloat:
		return value.Float
	case optimizer.ScalarBool:
		return value.Bool
	case optimizer.ScalarVector:
		return value.Vector
	case optimizer.ScalarTimestamp:
		return value.Time
	default:
		return string(value.Bytes())
	}
}

func validVirtualUUID(value string) bool {
	if len(value) != 36 {
		return false
	}
	for i := 0; i < len(value); i++ {
		if i == 8 || i == 13 || i == 18 || i == 23 {
			if value[i] != '-' {
				return false
			}
			continue
		}
		c := value[i]
		if (c < '0' || c > '9') && (c < 'a' || c > 'f') && (c < 'A' || c > 'F') {
			return false
		}
	}
	return true
}

func (db *Database) evaluateVirtualScalarBinary(ctx context.Context, src []byte, doc *parser.QueryDoc, be *parser.BinaryExpr, row virtualSQLRow, params *optimizer.ParameterSet, legacy QueryParams) (interface{}, bool, error) {
	if be == nil {
		return nil, false, fmt.Errorf("nil binary expression")
	}
	if mixedGraphReadFrom(ctx) != nil || scalarPlan(ctx, doc) != nil {
		if be.NullTest != parser.NullTestNone {
			value, _, err := db.virtualExprValue(ctx, src, doc, be.Left, row, params, legacy)
			return (value == nil) == (be.NullTest == parser.NullTestIsNull), err == nil, err
		}
		if op := lexer.Kind(be.Operator); op == lexer.KindAnd || op == lexer.KindOr {
			left, _, err := db.virtualExprValue(ctx, src, doc, be.Left, row, params, legacy)
			if err != nil {
				return nil, false, err
			}
			result, err := threeValuedLogic(op == lexer.KindAnd, left, func() (interface{}, error) {
				right, _, err := db.virtualExprValue(ctx, src, doc, be.Right, row, params, legacy)
				return right, err
			})
			return result, err == nil, err
		}
	}

	if lexer.Kind(be.Operator) == lexer.KindAnd || lexer.Kind(be.Operator) == lexer.KindOr {
		left, lok, err := db.virtualExprValue(ctx, src, doc, be.Left, row, params, legacy)
		if err != nil {
			return nil, false, err
		}
		leftBool := lok && left != nil && isVirtualTrue(left)
		if lexer.Kind(be.Operator) == lexer.KindAnd && !leftBool {
			return false, true, nil
		}
		if lexer.Kind(be.Operator) == lexer.KindOr && leftBool {
			return true, true, nil
		}
		right, rok, err := db.virtualExprValue(ctx, src, doc, be.Right, row, params, legacy)
		if err != nil {
			return nil, false, err
		}
		return isVirtualTrue(right) && rok && right != nil, true, nil
	}
	left, lok, err := db.virtualExprValue(ctx, src, doc, be.Left, row, params, legacy)
	if err != nil {
		return nil, false, err
	}
	right, rok, err := db.virtualExprValue(ctx, src, doc, be.Right, row, params, legacy)
	if err != nil {
		return nil, false, err
	}
	if !lok || !rok || left == nil || right == nil {
		return nil, true, nil
	}
	op := lexer.Kind(be.Operator)
	switch op {
	case lexer.KindL2Dist, lexer.KindIPDist, lexer.KindCosineDist:
		score, ok := vectorOperatorScore(be.Operator, vectorOperand(right), vectorOperand(left))
		if !ok {
			return nil, false, fmt.Errorf("vector dimension mismatch or invalid operand")
		}
		return score, true, nil
	case lexer.KindLike, lexer.KindILike:
		return virtualLikeMatch(recordMetaToString(left), recordMetaToString(right), op == lexer.KindILike), true, nil
	case lexer.KindEquals:
		return sqlValueEqual(left, right), true, nil
	case lexer.KindNotEqual:
		return !sqlValueEqual(left, right), true, nil
	case lexer.KindGreaterThan:
		return compareVirtualValues(left, right) > 0, true, nil
	case lexer.KindLessThan:
		return compareVirtualValues(left, right) < 0, true, nil
	case lexer.KindGreaterEqual:
		return compareVirtualValues(left, right) >= 0, true, nil
	case lexer.KindLessEqual:
		return compareVirtualValues(left, right) <= 0, true, nil
	case lexer.KindConcat:
		return recordMetaToString(left) + recordMetaToString(right), true, nil
	case lexer.KindShiftLeft, lexer.KindShiftRight:
		li, lok := toInt64(left)
		ri, rok := toInt64(right)
		if !lok || !rok || ri < 0 || ri >= 64 {
			return nil, false, fmt.Errorf("shift requires integer operands and a shift count in [0,63]")
		}
		if op == lexer.KindShiftLeft {
			return li << uint(ri), true, nil
		}
		return li >> uint(ri), true, nil
	case lexer.KindPlus, lexer.KindDash, lexer.KindAsterisk, lexer.KindSlash, lexer.KindPercent:
		return virtualArithmetic(left, right, op)
	default:
		return nil, false, fmt.Errorf("unsupported scalar operator %d", be.Operator)
	}
}

func isVirtualTrue(value interface{}) bool {
	if b, ok := value.(bool); ok {
		return b
	}
	return strings.EqualFold(strings.TrimSpace(recordMetaToString(value)), "true")
}

func toInt64(value interface{}) (int64, bool) {
	switch n := value.(type) {
	case int:
		return int64(n), true
	case int64:
		return n, true
	case int32:
		return int64(n), true
	case uint64:
		if n > math.MaxInt64 {
			return 0, false
		}
		return int64(n), true
	case float64:
		return int64(n), n == math.Trunc(n)
	case string:
		parsed, err := strconv.ParseInt(strings.TrimSpace(n), 10, 64)
		return parsed, err == nil
	default:
		return 0, false
	}
}

func virtualArithmetic(left, right interface{}, op lexer.Kind) (interface{}, bool, error) {
	// Preserve fractional SQL division when either operand is a floating-point
	// value. Aggregate SUM over FLOAT metadata returns float64 even when the
	// numeric value happens to be integral (for example 4.0 / 6.0).
	if op == lexer.KindSlash {
		_, leftFloat := left.(float32)
		if _, ok := left.(float64); ok {
			leftFloat = true
		}
		_, rightFloat := right.(float32)
		if _, ok := right.(float64); ok {
			rightFloat = true
		}
		if leftFloat || rightFloat {
			lf, lok := toFloat(left)
			rf, rok := toFloat(right)
			if !lok || !rok {
				return nil, false, fmt.Errorf("operator %d requires numeric operands", op)
			}
			if rf == 0 {
				return nil, false, fmt.Errorf("division by zero")
			}
			return lf / rf, true, nil
		}
	}
	if li, lok := toInt64(left); lok {
		if ri, rok := toInt64(right); rok {
			switch op {
			case lexer.KindPlus:
				return li + ri, true, nil
			case lexer.KindDash:
				return li - ri, true, nil
			case lexer.KindAsterisk:
				return li * ri, true, nil
			case lexer.KindSlash:
				if ri == 0 {
					return nil, false, fmt.Errorf("division by zero")
				}
				return li / ri, true, nil
			case lexer.KindPercent:
				if ri == 0 {
					return nil, false, fmt.Errorf("modulo by zero")
				}
				return li % ri, true, nil
			}
		}
	}
	lf, lok := toFloat(left)
	rf, rok := toFloat(right)
	if !lok || !rok {
		return nil, false, fmt.Errorf("operator %d requires numeric operands", op)
	}
	switch op {
	case lexer.KindPlus:
		return lf + rf, true, nil
	case lexer.KindDash:
		return lf - rf, true, nil
	case lexer.KindAsterisk:
		return lf * rf, true, nil
	case lexer.KindSlash:
		if rf == 0 {
			return nil, false, fmt.Errorf("division by zero")
		}
		return lf / rf, true, nil
	default:
		return nil, false, fmt.Errorf("operator %d requires integer operands", op)
	}
}

func sourceSpan(src []byte, start, end uint32) string {
	if start > end || end > uint32(len(src)) {
		return ""
	}
	return string(src[start:end])
}

func sqlValueEqual(left, right interface{}) bool {
	if left == nil || right == nil {
		return false
	}
	// Compare floating scores numerically, without rounding them to six
	// decimal places or treating a score of 1.0 as different from integer 1.
	switch left.(type) {
	case float32, float64:
		switch right.(type) {
		case float32, float64:
			a, _ := toFloat(left)
			b, _ := toFloat(right)
			return a == b
		case int, int64:
			a, _ := toFloat(left)
			b, _ := toInt64(right)
			return a == float64(b) && int64(a) == b
		}
	case int, int64:
		switch right.(type) {
		case float32, float64:
			return sqlValueEqual(right, left)
		}
	}
	return recordMetaToString(left) == recordMetaToString(right)
}

func virtualIdentifierValue(src []byte, id *parser.Identifier, row virtualSQLRow) (interface{}, bool) {
	return resolveVirtualIdentifier(context.Background(), src, id, row)
}

func resolveVirtualIdentifier(ctx context.Context, src []byte, id *parser.Identifier, row virtualSQLRow) (interface{}, bool) {
	name := sourceSpan(src, id.Start, id.End)

	if id.QualEnd > id.QualStart {
		qualifier := sourceSpan(src, id.QualStart, id.QualEnd)
		if value, ok := row.lookupQualified(qualifier, name); ok {
			return value, true
		}
		if ctx != nil && (ctx.Value(scalarProgramKey{}) != nil || ctx.Value(cypherMatchPropertyScopeKey{}) != nil || mixedGraphReadFrom(ctx) != nil) {
			// A missing Cypher property is null in the referenced binding.
			return nil, true
		}
	}
	return row.lookup("", name)
}

func virtualLikeMatch(value, pattern string, insensitive bool) bool {
	if insensitive {
		value = strings.ToLower(value)
		pattern = strings.ToLower(pattern)
	}
	if pattern == "%" {
		return true
	}
	// Small allocation-free semantics are unnecessary here: this evaluator is
	// for query-local virtual rows, not the hot physical scan path.
	if !strings.Contains(pattern, "%") && !strings.Contains(pattern, "_") {
		return value == pattern
	}
	parts := strings.Split(pattern, "%")
	position := 0
	for i, part := range parts {
		if part == "" {
			continue
		}
		idx := strings.Index(value[position:], part)
		if idx < 0 || (i == 0 && !strings.HasPrefix(value, part)) {
			return false
		}
		position += idx + len(part)
	}
	if !strings.HasSuffix(pattern, "%") && position != len(value) {
		return false
	}
	return true
}

// Recursive anchors and deltas evaluate individual arms separately.
func (db *Database) virtualRelationRows(ctx context.Context, src []byte, doc *parser.QueryDoc, stmt *parser.SelectStmt, outer *virtualSQLRow, params *optimizer.ParameterSet, legacy QueryParams) ([]virtualSQLRow, []string, error) {
	if stmt.SetOp != parser.SetOpNone {
		return db.virtualUnionRows(ctx, src, doc, stmt, outer, params, legacy)
	}
	rows, columns, err := db.evaluateVirtualSelectRows(ctx, src, doc, stmt, outer, params, legacy)
	if err == nil {
		rows, err = db.applyVirtualSelectClauses(ctx, src, doc, stmt, rows, columns, params, legacy)
	}
	return rows, columns, err
}

func (db *Database) applyVirtualSelectClauses(ctx context.Context, src []byte, doc *parser.QueryDoc, stmt *parser.SelectStmt, rows []virtualSQLRow, columns []string, params *optimizer.ParameterSet, legacy QueryParams) ([]virtualSQLRow, error) {
	if stmt.Distinct && len(columns) != 0 {
		// Compare the projection, including aliases named id, before paging.
		var err error
		rows, err = distinctGraphBlockRows(rows, columns)
		if err != nil {
			return nil, err
		}
	}
	terms := stmt.OrderTerms
	if len(terms) == 0 && stmt.OrderBy.Kind != parser.NodeKindUnknown {
		terms = []parser.OrderTerm{{Expr: stmt.OrderBy, IsDesc: stmt.IsDesc}}
	}
	// Plain compound keys were evaluated against the source row in
	// projectVirtualRows, before hidden columns were discarded.
	projectedOrder := len(terms) > 1 && len(stmt.GroupBy) == 0 && !virtualSelectHasAggregate(doc, stmt) && !virtualSelectHasWindow(doc, stmt) && !virtualSelectHasCollectionAggregate(src, doc, stmt)
	if len(terms) > 0 && !projectedOrder && !orderByBoundScore(doc, stmt) {
		// A secondary key can decide which binding survives LIMIT. Use the
		// same null placement and tie rules as the outer mixed query.
		var err error
		rows, err = applyGroupedCypherOrderTerms(ctx, src, doc, terms, rows, params, legacy, db)
		if err != nil {
			return nil, err
		}
	}
	return pageVirtualRows(doc, src, stmt, rows, params), nil
}

func pageVirtualRows(doc *parser.QueryDoc, src []byte, stmt *parser.SelectStmt, rows []virtualSQLRow, params *optimizer.ParameterSet) []virtualSQLRow {
	offset := virtualClauseInt(doc, src, stmt.Offset, stmt.OffsetExpr, params)
	if offset > 0 {
		if offset >= len(rows) {
			return nil
		}
		rows = rows[offset:]
	}
	limit := virtualClauseInt(doc, src, stmt.Limit, stmt.LimitExpr, params)
	if limit >= 0 && limit < len(rows) {
		rows = rows[:limit]
	}
	return rows
}

func finishVirtualRows(db *Database, doc *parser.QueryDoc, src []byte, stmt *parser.SelectStmt, rows []virtualSQLRow, columns []string, params *optimizer.ParameterSet) *SearchResults {
	out := &SearchResults{Columns: columns, ColumnTypes: virtualProjectionTypes(db, doc, src, stmt, columns), Results: make([]*SearchResult, 0, len(rows))}
	for i := range rows {
		row := &rows[i]
		if len(row.Scopes) > 0 {
			// Joined scopes may share nested values internally. Materialize an
			// owned public map exactly once at the SQL result boundary.
			row.Values = cloneVisibleVirtualValues(*row)
			row.Scopes = nil
		}
		if row.Values == nil {
			row.Values = make(map[string]interface{})
		}
		for key, value := range row.Values {
			switch value.(type) {
			case sqlLazyJSONValue, apexjson.RawMessage:
				row.Values[key] = materializeSQLJSONValue(value)
			}
		}
		out.Results = append(out.Results, &SearchResult{ID: row.ID, Score: 1, Metadata: row.Values})
	}
	if stmt.Distinct {
		plan := &optimizer.PhysicalPlan{Distinct: true, Projections: columns}
		out.Results = distinctSearchResults(out.Results, columns)
		_ = plan
	}
	if stmt.OrderBy.Kind != parser.NodeKindUnknown {
		if stmt.OrderBy.Kind == parser.NodeKindIdentifier {
			id := &doc.Identifiers[stmt.OrderBy.ID]
			plan := &optimizer.PhysicalPlan{OrderBy: sourceSpan(src, id.Start, id.End), IsDesc: stmt.IsDesc}
			newExecutor(nil).applyOrderBy(out, plan)
		}
	}
	offset := virtualClauseInt(doc, src, stmt.Offset, stmt.OffsetExpr, params)
	if offset > 0 {
		if offset >= len(out.Results) {
			out.Results = nil
		} else {
			out.Results = out.Results[offset:]
		}
	}
	limit := virtualClauseInt(doc, src, stmt.Limit, stmt.LimitExpr, params)
	if limit >= 0 && limit < len(out.Results) {
		out.Results = out.Results[:limit]
	}
	out.Total = len(out.Results)
	return out
}

// virtualProjectionTypes carries the type of expression projections across
// the SQL executor/protocol boundary. Row values are intentionally decoded
// JSON values, so inferring a type from the first row would make empty result
// sets and NULL-only columns describe incorrectly.
func virtualProjectionTypes(db *Database, doc *parser.QueryDoc, src []byte, stmt *parser.SelectStmt, columns []string) []uint16 {
	if doc == nil || stmt == nil || len(columns) == 0 || stmt.ProjectionsCount != int32(len(columns)) {
		return nil
	}
	types := make([]uint16, len(columns))
	for i := range columns {
		projection := &doc.Projections[stmt.ProjectionsStart+int32(i)]
		types[i] = virtualExprCatalogType(doc, src, projection.Expr)
		if projection.Expr.Kind == parser.NodeKindFunctionExpr && projection.Expr.ID >= 0 && int(projection.Expr.ID) < len(doc.FunctionExprs) {
			fn := &doc.FunctionExprs[projection.Expr.ID]
			name := strings.ToLower(sourceSpan(src, fn.NameStart, fn.NameEnd))
			switch name {
			case "json_set", "jsonb_set", "json_insert", "jsonb_insert",
				"json_build_array", "jsonb_build_array", "json_build_object", "jsonb_build_object",
				"json_populate_record", "jsonb_populate_record", "to_json", "to_jsonb":
				types[i] = catalog.TypeJSONB
			}
		}
		if projection.Expr.Kind != parser.NodeKindBinaryExpr || projection.Expr.ID < 0 || int(projection.Expr.ID) >= len(doc.BinaryExprs) {
			continue
		}
		be := &doc.BinaryExprs[projection.Expr.ID]
		switch lexer.Kind(be.Operator) {
		case lexer.KindL2Dist, lexer.KindIPDist, lexer.KindCosineDist:
			types[i] = catalog.TypeFloat
		case lexer.KindJSONContains, lexer.KindJSONContainedBy, lexer.KindJSONExists, lexer.KindJSONAny, lexer.KindJSONAll, lexer.KindJSONPathExists:
			types[i] = catalog.TypeBool
		case lexer.KindJSONExtractText, lexer.KindJSONPathText:
			types[i] = catalog.TypeString
		case lexer.KindArrowRight, lexer.KindJSONExtract, lexer.KindJSONPath:
			types[i] = virtualJSONValueType(db, doc, src, stmt, be.Left)
		}
	}
	return types
}

func virtualExprCatalogType(doc *parser.QueryDoc, src []byte, ref parser.NodeRef) uint16 {
	if doc == nil {
		return 0
	}
	switch ref.Kind {
	case parser.NodeKindVectorFunc:
		return catalog.TypeFloat
	case parser.NodeKindString:
		return catalog.TypeString
	case parser.NodeKindNumber:
		if ref.ID >= 0 && int(ref.ID) < len(doc.Numbers) {
			text := sourceSpan(src, doc.Numbers[ref.ID].Start, doc.Numbers[ref.ID].End)
			if strings.ContainsAny(text, ".eE") {
				return catalog.TypeFloat
			}
		}
		return catalog.TypeBigInt
	case parser.NodeKindCastExpr:
		if ref.ID < 0 || int(ref.ID) >= len(doc.CastExprs) {
			return 0
		}
		typeName := strings.ToLower(strings.TrimSpace(sourceSpan(src, doc.CastExprs[ref.ID].TypeStart, doc.CastExprs[ref.ID].TypeEnd)))
		switch typeName {
		case "json":
			return catalog.TypeJSON
		case "jsonb":
			return catalog.TypeJSONB
		case "vector":
			return catalog.TypeVector
		case "text", "varchar", "character varying", "char", "string":
			return catalog.TypeString
		case "uuid":
			return catalog.TypeUUID
		case "bigint":
			return catalog.TypeBigInt
		case "int", "int2", "int4", "integer", "smallint":
			return catalog.TypeInt
		case "float", "float4", "float8", "real", "double", "double precision", "numeric", "decimal":
			return catalog.TypeFloat
		case "bool", "boolean":
			return catalog.TypeBool
		default:
			return virtualExprCatalogType(doc, src, doc.CastExprs[ref.ID].Expr)
		}
	case parser.NodeKindFunctionExpr:
		if ref.ID >= 0 && int(ref.ID) < len(doc.FunctionExprs) {
			fn := doc.FunctionExprs[ref.ID]
			name := sourceSpan(src, fn.NameStart, fn.NameEnd)
			if strings.EqualFold(name, "rrf") {
				return catalog.TypeFloat
			}
			if strings.EqualFold(name, "now") {
				return catalog.TypeTimestamp
			}
			if spec, ok := relationalFunctions[strings.ToLower(name)]; ok && spec.result != 0 {
				return spec.result
			}
			if (strings.EqualFold(name, "nullif") || strings.EqualFold(name, "abs") || strings.EqualFold(name, "coalesce")) && fn.ArgsCount > 0 && fn.ArgsStart >= 0 && fn.ArgsStart < int32(len(doc.FunctionArgs)) {
				return virtualExprCatalogType(doc, src, doc.FunctionArgs[fn.ArgsStart])
			}
		}
	case parser.NodeKindAggregateExpr:
		if ref.ID < 0 || int(ref.ID) >= len(doc.AggregateExprs) {
			return 0
		}
		ae := doc.AggregateExprs[ref.ID]
		switch ae.Func {
		case parser.AggCount:
			return catalog.TypeBigInt
		case parser.AggSum, parser.AggAvg:
			return catalog.TypeFloat
		case parser.AggVectorAvg:
			return catalog.TypeVector
		default:
			return virtualExprCatalogType(doc, src, ae.Expr)
		}
	case parser.NodeKindCaseExpr:
		if ref.ID < 0 || int(ref.ID) >= len(doc.CaseExprs) {
			return 0
		}
		ce := doc.CaseExprs[ref.ID]
		for i := int32(0); i < ce.WhensCount; i++ {
			if typ := virtualExprCatalogType(doc, src, doc.CaseWhens[ce.WhensStart+i].Value); typ != 0 {
				return typ
			}
		}
		if ce.HasElse {
			return virtualExprCatalogType(doc, src, ce.Else)
		}
	case parser.NodeKindBinaryExpr:
		if ref.ID >= 0 && int(ref.ID) < len(doc.BinaryExprs) {
			op := lexer.Kind(doc.BinaryExprs[ref.ID].Operator)
			switch op {
			case lexer.KindEquals, lexer.KindNotEqual, lexer.KindGreaterThan, lexer.KindLessThan, lexer.KindGreaterEqual, lexer.KindLessEqual, lexer.KindAnd, lexer.KindOr:
				return catalog.TypeBool
			case lexer.KindConcat:
				return catalog.TypeString
			case lexer.KindSlash:
				return catalog.TypeFloat
			}
			return virtualExprCatalogType(doc, src, doc.BinaryExprs[ref.ID].Left)
		}
	case parser.NodeKindIdentifier:
		if ref.ID >= 0 && int(ref.ID) < len(doc.Identifiers) {
			id := doc.Identifiers[ref.ID]
			name := strings.ToLower(sourceSpan(src, id.Start, id.End))
			if name == "true" || name == "false" {
				return catalog.TypeBool
			}
		}
	}
	return 0
}

func virtualJSONValueType(db *Database, doc *parser.QueryDoc, src []byte, stmt *parser.SelectStmt, ref parser.NodeRef) uint16 {
	if db == nil || doc == nil || stmt == nil || ref.Kind != parser.NodeKindIdentifier || ref.ID < 0 || int(ref.ID) >= len(doc.Identifiers) {
		return catalog.TypeJSONB
	}
	if stmt.FromTable.Kind != parser.NodeKindTableExpr || stmt.FromTable.ID < 0 || int(stmt.FromTable.ID) >= len(doc.TableExprs) {
		return catalog.TypeJSONB
	}
	table := &doc.TableExprs[stmt.FromTable.ID]
	if table.Start >= uint32(len(src)) || table.End > uint32(len(src)) || table.Start >= table.End {
		return catalog.TypeJSONB
	}
	collection, err := db.GetCollection(sourceSpan(src, table.Start, table.End))
	if err != nil || collection == nil {
		return catalog.TypeJSONB
	}
	name := sourceSpan(src, doc.Identifiers[ref.ID].Start, doc.Identifiers[ref.ID].End)
	for field, fieldType := range collection.Config().MetadataSchema {
		if !strings.EqualFold(field, name) {
			continue
		}
		if fieldType == JSONField {
			return catalog.TypeJSON
		}
		if fieldType == JSONBField {
			return catalog.TypeJSONB
		}
	}
	return catalog.TypeJSONB
}

func virtualClauseInt(doc *parser.QueryDoc, src []byte, numberID int32, expr parser.NodeRef, params *optimizer.ParameterSet) int {
	if numberID >= 0 && int(numberID) < len(doc.Numbers) {
		n := &doc.Numbers[numberID]
		v, _ := strconv.Atoi(sourceSpan(src, n.Start, n.End))
		return v
	}
	if expr.Kind == parser.NodeKindIdentifier && expr.ID >= 0 && int(expr.ID) < len(doc.Identifiers) && params != nil {
		id := doc.Identifiers[expr.ID]
		if value, found := params.Lookup(src, id.Start, id.End); found {
			if integer, ok := toInt64(virtualScalarInterface(value)); ok && integer >= 0 && integer <= int64(^uint(0)>>1) {
				return int(integer)
			}
		}
	}
	return -1
}

func virtualExprValue(doc *parser.QueryDoc, src []byte, ref parser.NodeRef, row virtualSQLRow) (interface{}, bool) {
	switch ref.Kind {
	case parser.NodeKindIdentifier:
		return virtualIdentifierValue(src, &doc.Identifiers[ref.ID], row)
	case parser.NodeKindString:
		s := &doc.Strings[ref.ID]
		return sourceSpan(src, s.Start+1, s.End-1), true
	case parser.NodeKindNumber:
		n := &doc.Numbers[ref.ID]
		return sourceSpan(src, n.Start, n.End), true
	}
	return nil, false
}
