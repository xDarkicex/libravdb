package libravdb

import (
	"strings"
	"sync"

	"github.com/xDarkicex/lexer"
	"github.com/xDarkicex/lexer/parser"
	"github.com/xDarkicex/libravdb/internal/catalog"
	graph "github.com/xDarkicex/libravdb/internal/graph"
	"github.com/xDarkicex/libravdb/internal/optimizer"
)

// sqlPlanCache is deliberately small and bounded. Catalogs are immutable
// snapshots, so a plan is valid only for the catalog generation and catalog
// object against which it was bound.
type sqlPlanCache struct {
	mu            sync.RWMutex
	maxEntries    int
	entries       map[string]sqlPlanCacheEntry
	cypherEntries map[string]cypherCachedPlan
}

type sqlPlanCacheEntry struct {
	catalog        *catalog.Catalog
	generation     uint64
	plan           *optimizer.PhysicalPlan
	parameterSlots []sqlPlanParameterSlot
}

type sqlPlanParameterSlot struct {
	kind           uint8
	predicateIndex int
	start          uint32
	end            uint32
}

const (
	sqlPlanParameterPredicate uint8 = iota
	sqlPlanParameterSnapshotLSN
	sqlPlanParameterLimit
	sqlPlanParameterOffset
	sqlPlanParameterSeed
	sqlPlanParameterInsert
)

func newSQLPlanCache(maxEntries int) *sqlPlanCache {
	if maxEntries < 1 {
		maxEntries = 1
	}
	return &sqlPlanCache{
		maxEntries: maxEntries,
		entries:    make(map[string]sqlPlanCacheEntry, maxEntries),
	}
}

func (c *sqlPlanCache) get(key string, generation uint64, cat *catalog.Catalog, params *optimizer.ParameterSet, src []byte) (*optimizer.PhysicalPlan, bool) {
	if c == nil {
		return nil, false
	}
	c.mu.RLock()
	entry, ok := c.entries[key]
	c.mu.RUnlock()
	if !ok || entry.generation != generation || entry.catalog != cat || entry.plan == nil {
		if ok {
			c.mu.Lock()
			current, stillPresent := c.entries[key]
			if stillPresent && (current.generation != generation || current.catalog != cat) {
				delete(c.entries, key)
			}
			c.mu.Unlock()
		}
		return nil, false
	}
	return entry.bind(params, src)
}

func (entry *sqlPlanCacheEntry) bind(params *optimizer.ParameterSet, src []byte) (*optimizer.PhysicalPlan, bool) {
	clone := cloneCachedSQLPlan(entry.plan)
	for _, slot := range entry.parameterSlots {
		if params == nil {
			return nil, false
		}
		value, found := params.Lookup(src, slot.start, slot.end)
		if !found {
			return nil, false
		}
		switch slot.kind {
		case sqlPlanParameterSnapshotLSN:
			lsn, err := parseTemporalLSN(src, slot.start, slot.end, params)
			if err != nil {
				return nil, false
			}
			clone.SnapshotLSN = lsn
		case sqlPlanParameterInsert:
			clone.InsertValues[slot.predicateIndex] = value.Bytes()
			clone.InsertValueNull[slot.predicateIndex] = value.IsNull()
		case sqlPlanParameterSeed:
			seed, ok := optimizer.SampleSeedValue(value)
			if !ok {
				return nil, false
			}
			clone.SampleSeed = seed
		case sqlPlanParameterLimit:
			limit, ok := sqlPlanIntegerValue(value)
			if !ok {
				return nil, false
			}
			clone.Limit = limit
		case sqlPlanParameterOffset:
			offset, ok := sqlPlanIntegerValue(value)
			if !ok {
				return nil, false
			}
			clone.Offset = offset
		default:
			if slot.predicateIndex < 0 || slot.predicateIndex >= len(clone.Predicates) {
				return nil, false
			}
			predicate := &clone.Predicates[slot.predicateIndex]
			predicate.TypedValue = value
			predicate.ValueIsNull = value.IsNull()
			predicate.Value = value.Bytes()
		}
	}
	return clone, true
}

func (c *sqlPlanCache) put(key string, generation uint64, cat *catalog.Catalog, plan *optimizer.PhysicalPlan, parameterSlots []sqlPlanParameterSlot) {
	if c == nil || plan == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if _, exists := c.entries[key]; !exists && len(c.entries) >= c.maxEntries {
		// The cache is an optimization, not a correctness boundary. Evict one
		// arbitrary old entry instead of adding LRU bookkeeping to the query hot
		// path; generation checks still provide precise schema invalidation.
		for oldKey := range c.entries {
			delete(c.entries, oldKey)
			break
		}
	}
	c.entries[key] = newSQLPlanEntry(generation, cat, plan, parameterSlots)
}

func newSQLPlanEntry(generation uint64, cat *catalog.Catalog, plan *optimizer.PhysicalPlan, parameterSlots []sqlPlanParameterSlot) sqlPlanCacheEntry {
	return sqlPlanCacheEntry{
		catalog:        cat,
		generation:     generation,
		parameterSlots: append([]sqlPlanParameterSlot(nil), parameterSlots...),
		// The caller executes its freshly optimized plan immediately. Keep a
		// separate copy in the cache so execution-time fields cannot race with
		// a concurrent cache hit.
		plan: cloneCachedSQLPlan(plan),
	}
}

// cloneCachedSQLPlan copies the mutable plan slices used by relational,
// aggregate, and the specialized graph-semijoin execution paths. The cache
// never stores execution cursors or snapshot pins; those remain query-local.
func cloneCachedSQLPlan(plan *optimizer.PhysicalPlan) *optimizer.PhysicalPlan {
	clone := *plan
	if plan.Kind == optimizer.QueryKindInsert {
		// Only fully parameterized VALUES lists use this path. Never retain
		// the first execution's data or share a writable parameter slice.
		clone.InsertValues = make([][]byte, len(plan.InsertValues))
		clone.InsertValueNull = make([]bool, len(plan.InsertValues))
		return &clone
	}
	clone.QueryVector = append([]float32(nil), plan.QueryVector...)
	clone.GraphAnchorVector = append([]float32(nil), plan.GraphAnchorVector...)
	clone.GraphEdges = cloneCachedGraphEdges(plan.GraphEdges)
	clone.Predicates = append([]optimizer.RelationalPredicate(nil), plan.Predicates...)
	clone.PredicateAlternatives = make(optimizer.PredicateAlternatives, len(plan.PredicateAlternatives))
	for i := range plan.PredicateAlternatives {
		clone.PredicateAlternatives[i] = append([]optimizer.RelationalPredicate(nil), plan.PredicateAlternatives[i]...)
	}
	clone.Projections = append([]string(nil), plan.Projections...)
	// ProjectionRefs and OrderKeys are immutable after binding. Only
	// Projections can escape to callers as SearchResults.Columns.
	clone.GraphJoins = make([]optimizer.GraphJoinPlan, len(plan.GraphJoins))
	for i, join := range plan.GraphJoins {
		clone.GraphJoins[i] = join
		clone.GraphJoins[i].GraphEdges = cloneCachedGraphEdges(join.GraphEdges)
		clone.GraphJoins[i].TerminalPredicates = append([]optimizer.RelationalPredicate(nil), join.TerminalPredicates...)
		clone.GraphJoins[i].SourcePredicates = append([]optimizer.RelationalPredicate(nil), join.SourcePredicates...)
		clone.GraphJoins[i].SeedLabels = append([]string(nil), join.SeedLabels...)
		clone.GraphJoins[i].TerminalLabels = append([]string(nil), join.TerminalLabels...)
	}
	clone.SeedLabels = append([]string(nil), plan.SeedLabels...)
	clone.GraphPatternProjections = make([]optimizer.GraphPatternProjection, len(plan.GraphPatternProjections))
	for i, pattern := range plan.GraphPatternProjections {
		clone.GraphPatternProjections[i] = pattern
		clone.GraphPatternProjections[i].Edges = cloneCachedGraphEdges(pattern.Edges)
		clone.GraphPatternProjections[i].Predicates = append([]optimizer.RelationalPredicate(nil), pattern.Predicates...)
		clone.GraphPatternProjections[i].SeedLabels = append([]string(nil), pattern.SeedLabels...)
		clone.GraphPatternProjections[i].TerminalLabels = append([]string(nil), pattern.TerminalLabels...)
	}
	return &clone
}

func cloneCachedGraphEdges(edges []optimizer.GraphEdgePlan) []optimizer.GraphEdgePlan {
	if len(edges) == 0 {
		return nil
	}
	clone := append([]optimizer.GraphEdgePlan(nil), edges...)
	for i := range clone {
		clone[i].Predicate.Nodes = append([]graph.EdgePredicateNode(nil), edges[i].Predicate.Nodes...)
	}
	return clone
}

func normalizeSQLPlanKey(sql string) string {
	trimmed := strings.TrimSpace(sql)
	for strings.HasSuffix(trimmed, ";") {
		trimmed = strings.TrimSpace(strings.TrimSuffix(trimmed, ";"))
	}
	return trimmed
}

// sqlPlanCacheEligible is intentionally conservative. A physical plan stores
// resolved values and execution state; only the scalar predicate parameter
// slots recognized below are rebound on a cache hit. Other parameterized or
// virtual plans continue through the normal optimizer path.
func sqlPlanCacheEligible(src []byte, doc *parser.QueryDoc) (bool, []sqlPlanParameterSlot) {
	if doc == nil || len(doc.SelectStmts) != 1 || len(doc.InsertStmts) != 0 ||
		len(doc.UpdateStmts) != 0 || len(doc.DeleteStmts) != 0 ||
		len(doc.CreateTableStmts) != 0 || len(doc.CreateEdgeTypeStmts) != 0 ||
		len(doc.DropTableStmts) != 0 || len(doc.CreateIndexStmts) != 0 ||
		len(doc.DropIndexStmts) != 0 || len(doc.AlterTableStmts) != 0 ||
		len(doc.InsertGraphEdgeStmts) != 0 || len(doc.SubqueryExprs) != 0 {
		return false, nil
	}
	stmt := &doc.SelectStmts[0]
	if stmt.FromTable.Kind != parser.NodeKindTableExpr || len(stmt.Joins) != 0 ||
		stmt.CTEsCount != 0 ||
		stmt.HavingExpr.Kind != parser.NodeKindUnknown || stmt.UnionNext.Kind != parser.NodeKindUnknown ||
		stmt.SetOp != parser.SetOpNone {
		return false, nil
	}
	// These routes intentionally execute against virtual rows or post-process
	// expressions and therefore do not produce a reusable ordinary plan.
	if virtualSelectHasJSON(src, doc, stmt) || virtualSelectHasWindow(doc, stmt) ||
		virtualSelectHasCollectionAggregate(src, doc, stmt) ||
		virtualSelectHasOrderedSetAggregate(doc, stmt) ||
		virtualSelectHasParameterizedAggregate(src, doc, stmt) ||
		virtualSelectHasNestedAggregateProjection(doc, stmt) ||
		virtualSelectHasScalarExpressions(src, doc, stmt) || selectHasDerivedRelation(doc, stmt) {
		return false, nil
	}
	for i := int32(0); i < stmt.ProjectionsCount; i++ {
		projection := doc.Projections[int(stmt.ProjectionsStart+i)]
		if projection.Star {
			continue
		}
		if projection.Expr.Kind != parser.NodeKindIdentifier && projection.Expr.Kind != parser.NodeKindAggregateExpr {
			return false, nil
		}
	}
	parameterSlots, ok := sqlPlanParameterSlots(src, doc, stmt)
	if !ok {
		return false, nil
	}
	return true, parameterSlots
}

// sqlPlanParameterSlots recognizes the scalar predicate shape for which a
// physical plan can be rebound without rerunning the full optimizer. It is
// intentionally limited to AND-connected binary predicates with an ordinary
// column on the left and a scalar literal or parameter on the right.
func sqlPlanParameterSlots(src []byte, doc *parser.QueryDoc, stmt *parser.SelectStmt) ([]sqlPlanParameterSlot, bool) {
	slots := make([]sqlPlanParameterSlot, 0, 2)
	predicateIndex := 0
	var walk func(parser.NodeRef) bool
	walk = func(node parser.NodeRef) bool {
		switch node.Kind {
		case parser.NodeKindBinaryExpr:
			if node.ID < 0 || int(node.ID) >= len(doc.BinaryExprs) {
				return false
			}
			be := doc.BinaryExprs[node.ID]
			if be.Operator == uint8(lexer.KindAnd) {
				return walk(be.Left) && walk(be.Right)
			}
			if be.Left.Kind != parser.NodeKindIdentifier {
				return false
			}
			switch be.Right.Kind {
			case parser.NodeKindNumber, parser.NodeKindString:
				// Literal scalar; no rebind slot is needed.
			case parser.NodeKindIdentifier:
				if be.Right.ID < 0 || int(be.Right.ID) >= len(doc.Identifiers) {
					return false
				}
				id := doc.Identifiers[be.Right.ID]
				if id.Start >= uint32(len(src)) || id.End > uint32(len(src)) {
					return false
				}
				if src[id.Start] == '$' || src[id.Start] == '@' {
					slots = append(slots, sqlPlanParameterSlot{predicateIndex: predicateIndex, start: id.Start, end: id.End})
				} else if id.ResolvedKind != parser.ResolvedKindLiteral {
					// A column-to-column predicate needs a different physical
					// representation and is not this cache's scalar shape.
					return false
				}
			default:
				return false
			}
			predicateIndex++
			return true
		default:
			return false
		}
	}
	if stmt.WhereExpr.Kind != parser.NodeKindUnknown && !walk(stmt.WhereExpr) {
		return nil, false
	}
	if stmt.OrderBy.Kind == parser.NodeKindFunctionExpr {
		f := doc.FunctionExprs[stmt.OrderBy.ID]
		if f.ArgsCount == 1 {
			arg := doc.FunctionArgs[f.ArgsStart]
			if arg.Kind != parser.NodeKindNumber {
				slot, ok := sqlPlanParameterRef(src, doc, arg, sqlPlanParameterSeed)
				if !ok {
					return nil, false
				}
				slots = append(slots, slot)
			}
		}
	}
	if stmt.LimitExpr.Kind != parser.NodeKindUnknown {
		slot, ok := sqlPlanParameterRef(src, doc, stmt.LimitExpr, sqlPlanParameterLimit)
		if !ok {
			return nil, false
		}
		slots = append(slots, slot)
	}
	if stmt.OffsetExpr.Kind != parser.NodeKindUnknown {
		slot, ok := sqlPlanParameterRef(src, doc, stmt.OffsetExpr, sqlPlanParameterOffset)
		if !ok {
			return nil, false
		}
		slots = append(slots, slot)
	}
	if stmt.FromTable.Kind == parser.NodeKindTableExpr && stmt.FromTable.ID >= 0 && int(stmt.FromTable.ID) < len(doc.TableExprs) {
		table := doc.TableExprs[stmt.FromTable.ID]
		if table.TemporalLSN {
			// LSNStart/LSNEnd are source offsets, not identifier IDs.
			raw := strings.TrimSpace(string(src[table.LSNStart:table.LSNEnd]))
			if len(raw) > 1 && (raw[0] == '$' || raw[0] == '@') {
				slots = append(slots, sqlPlanParameterSlot{kind: sqlPlanParameterSnapshotLSN, start: table.LSNStart, end: table.LSNEnd})
			}
		}
	}
	return slots, true
}

func sqlPlanParameterRef(src []byte, doc *parser.QueryDoc, ref parser.NodeRef, kind uint8) (sqlPlanParameterSlot, bool) {
	if ref.Kind != parser.NodeKindIdentifier || ref.ID < 0 || int(ref.ID) >= len(doc.Identifiers) {
		return sqlPlanParameterSlot{}, false
	}
	id := doc.Identifiers[ref.ID]
	if id.Start >= uint32(len(src)) || id.End > uint32(len(src)) || id.End <= id.Start || (src[id.Start] != '$' && src[id.Start] != '@') {
		return sqlPlanParameterSlot{}, false
	}
	return sqlPlanParameterSlot{kind: kind, start: id.Start, end: id.End}, true
}

func sqlPlanIntegerValue(value optimizer.ScalarValue) (int, bool) {
	if value.IsNull() {
		return 0, false
	}
	if value.Kind == optimizer.ScalarInt {
		if value.Int < 0 || uint64(value.Int) > uint64(^uint(0)>>1) {
			return 0, false
		}
		return int(value.Int), true
	}
	return 0, false
}

// preparedInsertSlots is private to epoch handles. More complex DML uses
// normal lowering so expressions and conflict actions keep fresh bindings.
func preparedInsertSlots(src []byte, doc *parser.QueryDoc) (bool, []sqlPlanParameterSlot) {
	stmt := &doc.InsertStmts[0]
	if stmt.HasSelect || stmt.ConflictAction != 0 || stmt.ReturningStar || len(stmt.Returning) > 0 || len(stmt.Values) == 0 {
		return false, nil
	}
	slots := make([]sqlPlanParameterSlot, len(stmt.Values))
	for i, arg := range stmt.Values {
		slot, ok := sqlPlanParameterRef(src, doc, arg, sqlPlanParameterInsert)
		if !ok {
			return false, nil
		}
		slot.predicateIndex = i
		slots[i] = slot
	}
	return true, slots
}
