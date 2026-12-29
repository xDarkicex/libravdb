package libravdb

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"math"
	"slices"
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
var ErrCypherMultiPathWorkBudget = errors.New("multi-path MATCH work budget exceeded")

// ErrHistoricalGraphIdentity marks a retained record without its original node identity.
var ErrHistoricalGraphIdentity = errors.New("historical graph node identity is unavailable")

type cypherMatchPropertyScopeKey struct{}

type cypherMultiPathStage struct {
	call    *cypherCallStage
	paths   []cypherMultiPathPlan
	where   parser.NodeRef
	with    []cypherWithProjection
	barrier *parser.WithClause
	match   *cypherMatchOptions
	unwind  *cypherWithProjection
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
	cypherVertexListAlias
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
	dynamic    []graphPropertyValue
	alias      string
	labels     []string
	properties map[string]interface{}
}

// Graph storage identifies a relationship by its endpoints and kind.
type cypherRelationshipID struct {
	from, to uint64
	kind     uint8
}

type graphRecordOwner struct{ collection, id string }

type cypherMultiPathQuery struct {
	integerKeys             map[string][]string
	graphCollectionOverride string
	optionalSQLMatch        bool
	mixedRead               *mixedGraphRead
	outerScope              map[string]cypherMatchAlias
	nodesByOwner            map[graphRecordOwner]uint64
	nodeOwners              map[uint64]string
	tableLabels             map[string]bool
	graphOwners             []string
	db                      *Database
	ctx                     context.Context
	src                     []byte
	doc                     *parser.QueryDoc
	stmt                    *parser.SelectStmt
	params                  *optimizer.ParameterSet
	legacy                  QueryParams
	graph                   Graph
	txn                     *graph.Txn
	stages                  []cypherMultiPathStage
	nodes                   []uint64
	records                 map[uint64]Record
	lookup                  *anchoredGraphRead
	orderedWindow           int
	byRecordID              map[string]uint64
	duplicateIDs            map[string][]uint64
	wideVertices            map[uint64]int
	binding                 cypherMatchBinding
	rows                    []virtualSQLRow
	idStream                *cypherIDStream
	countStar               bool
	matchCount              int
	endpoints               []graph.EndpointDecision
	decisionLease           *graph.FrontierBuf
	adjacency               []fusedAdjacency
	vectorName              string
	collectionName          string
	work                    int
	pathColumns             []int
	boundaryRows            []virtualSQLRow
	onBinding               func(cypherMatchBinding) error
	edgeVisits              uint64
	rejected                uint64
	pathDetails             bool
	kindNames               map[uint8][]string
	pendingLabels           map[uint64]map[string]struct{}
	write                   *cypherWritePlan
	explain                 []SQLExplainStage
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
	pinnedLSN, pinnedSnapshot := querySnapshotLSN(ctx)
	if doc.Explain || len(doc.SelectStmts) != 1 {
		return nil, catalog.ErrMultiPathSourceUnsupported
	}
	stmt := &doc.SelectStmts[0]
	q := cypherMultiPathQuery{
		db: db, ctx: ctx, src: src, doc: doc, stmt: stmt, params: params, legacy: legacy,
		work:    db.config.cypherMultiPathWork,
		binding: cypherMatchBinding{nodes: make(map[string]uint64), vertices: make(map[string]Record), edges: make(map[string]cypherEdgeBinding)},
	}
	// Single-path table MATCH does not require the grouped MATCH option.
	if q.work == 0 && stmt.FromTable.Kind == parser.NodeKindGraphTable {
		q.work = math.MaxInt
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
	if explain, ok := ctx.Value(cypherExplainStagesKey{}).(*[]SQLExplainStage); ok {
		q.explain = q.explainStages()
		defer func() { *explain = q.explain }()
	}
	if pinnedSnapshot && q.write != nil {
		return nil, catalog.ErrMultiPathSourceUnsupported
	}
	var epoch *EpochTx
	var ownsEpoch bool
	if collection != nil {
		epoch = epochFromContext(ctx)
		if epoch == nil {
			if pinnedSnapshot {
				epoch, err = db.beginPinnedReadEpoch(ctx, pinnedLSN)
			} else {
				epoch, err = db.BeginEpochTx(ctx)
			}
			if err != nil {
				return nil, err
			}
			ownsEpoch = true
			q.ctx = epoch.Context(ctx)
			defer func() { _ = epoch.Rollback(q.ctx) }()
		} else if pinnedSnapshot && epoch.SnapshotLSN() != pinnedLSN {
			return nil, ErrEpochSnapshotMismatch
		}
		if ownsEpoch && !pinnedSnapshot && q.explain == nil {
			q.lookup, err = q.tableAnchorLookup(collection, epoch)
			if err != nil {
				return nil, err
			}
			if q.lookup == nil {
				q.lookup = q.anchorLookup(collection, epoch)
			}
		}
		if err := q.prepareGraph(collection, epoch); err != nil {
			return nil, err
		}
	}
	q.enableCypherValues()
	if q.write != nil {
		result, err := q.executeWrite(collection, epoch)
		if err != nil {
			return nil, err
		}
		if ownsEpoch {
			if err := epoch.Commit(ctx); err != nil {
				return nil, err
			}
		}
		return result, nil
	}

	q.prepareIDReturn()
	if stmt.ProjectionsCount == 1 && len(q.stages) == 1 && len(q.stages[0].paths) == 1 && q.canFuse(&q.stages[0].paths[0]) && groupedCypherQuery(q.ctx) != nil {
		ref := doc.Projections[stmt.ProjectionsStart].Expr
		if ref.Kind == parser.NodeKindAggregateExpr {
			a := doc.AggregateExprs[ref.ID]
			q.countStar = a.Func == parser.AggCount && !a.Distinct && a.Expr.Kind == parser.NodeKindUnknown
		}
	}
	q.prepareEndpointMask()
	if q.decisionLease != nil {
		defer q.txn.ReleaseDecisions(q.decisionLease)
	}
	if err := q.runPipeline(); err != nil && err != errChainLimit {
		if q.lookup != nil && (err == errRetryGraphScan || (err == ErrCypherMultiPathWorkBudget && q.lookup.estimated)) {
			// A commit invalidated the live index or a conservative charge
			// might have exceeded the exact cost of the unobserved suffix.
			// Reuse the pinned epoch. A borrowed epoch always takes the scan.
			q.edgeVisits, q.rejected = 0, 0
			return db.executeCypherMultiPath(epoch.Context(ctx), src, doc, params, legacy)
		}
		return nil, err
	}
	return q.finishReturn()
}

func (q *cypherMultiPathQuery) finishReturn() (*SearchResults, error) {
	db, src, doc, stmt, params, legacy := q.db, q.src, q.doc, q.stmt, q.params, q.legacy
	var rows []virtualSQLRow
	var columns []string
	var err error
	if q.countStar {
		// Charge the same final aggregation work as cypherGroupedAggregate.
		if err := q.chargeWork(q.matchCount); err != nil {
			return nil, err
		}
		ps := doc.Projections[stmt.ProjectionsStart : stmt.ProjectionsStart+1]
		name := cypherProjectionName(src, doc, ps[0])
		rows = []virtualSQLRow{{Values: map[string]any{name: int64(q.matchCount)}}}
		rows, columns, err = db.finishCypherProjection(q.ctx, src, doc, stmt, ps, []string{name}, rows, nil, params, legacy)
	} else if s := q.idStream; s != nil {
		if s.direct != nil {
			out := &SearchResults{Columns: s.columns, ColumnTypes: virtualProjectionTypes(db, doc, src, stmt, s.columns), Total: len(s.direct), Results: make([]*SearchResult, len(s.direct))}
			for i := range s.direct {
				out.Results[i] = &s.direct[i]
			}
			return out, nil
		}
		rows, columns = s.rows, s.columns
		if s.top != nil {
			rows, err = s.finishTop(q.ctx)
		} else if !s.windowed {
			rows, columns, err = db.finishCypherProjection(q.ctx, src, doc, stmt, s.projections, columns, rows, nil, params, legacy)
		}
	} else {
		rows, columns, err = db.projectCypherReturn(q.ctx, src, doc, stmt, q.rows, params, legacy)
	}
	if err != nil {
		return nil, err
	}
	// projectCypherReturn already applies ordering and pagination.
	resultStmt := *stmt
	resultStmt.OrderBy = parser.NodeRef{}
	resultStmt.Distinct = false
	resultStmt.Limit, resultStmt.Offset = -1, -1
	resultStmt.LimitExpr, resultStmt.OffsetExpr = parser.NodeRef{}, parser.NodeRef{}
	for _, row := range rows {
		for name, value := range row.Values {
			row.Values[name], _ = publicCypherValue(value)
		}
	}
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
	q.collectionName = collection.name
	txn, err := epoch.GraphTxn(collection.name)
	if err != nil {
		return err
	}
	q.txn = txn

	q.records = make(map[uint64]Record)
	if _, shared := q.graph.(*collectionGraph); shared {
		q.tableLabels = map[string]bool{collection.name: true}
	}
	if q.mixedRead != nil {
		q.nodesByOwner = make(map[graphRecordOwner]uint64)
		q.nodeOwners = make(map[uint64]string)
	} else if q.tableLabels != nil || q.write != nil || q.onBinding != nil || len(q.doc.VectorFuncs) != 0 {
		q.nodeOwners = make(map[uint64]string)
	}
	for _, stage := range q.stages {
		for _, path := range stage.paths {
			if _, keyed := path.vertices[0].properties["id"].(string); keyed || len(path.vertices[0].dynamic) > 0 {
				q.byRecordID = make(map[string]uint64)
				break
			}
		}
		if q.byRecordID != nil {
			break
		}
	}
	if q.lookup != nil {
		return q.loadAnchor()
	}
	if err := q.loadVertices(epoch, collection); err != nil {
		return err
	}
	if owner, shared := q.graph.(*collectionGraph); q.graphCollectionOverride == "" && shared {
		var peers []*Collection
		for _, name := range q.db.graphCollectionNames(collection.name) {
			if name == collection.name {
				continue
			}
			other, err := q.db.GetCollection(name)
			if err != nil {
				return err
			}
			if candidate, ok := other.GetGraph().(*collectionGraph); ok && candidate.Graph == owner.Graph {
				q.tableLabels[other.name] = true
				q.graphOwners = append(q.graphOwners, other.name)
				peers = append(peers, other)
			}
		}
		// Discover all owners before pruning. Table labels are exclusive,
		// but ordinary graph labels can match nodes in any table.
		required := q.singleHopTables()
		for _, other := range peers {
			if required != nil && !required[other.name] {
				continue
			}
			if err := q.loadVertices(epoch, other); err != nil {
				return err
			}
		}
	}
	q.txn, err = q.readGraphOverlay(epoch)
	if err != nil {
		return err
	}
	epoch.mu.Lock()
	labels := append([]epochGraphLabel(nil), epoch.graphLabels...)
	epoch.mu.Unlock()
	for _, label := range labels {
		node, err := epoch.LookupNodeID(q.ctx, label.collection, label.recordID)
		if err != nil {
			if errors.Is(err, ErrRecordNotFound) {
				continue
			}
			return err
		}
		if _, exists := q.records[node]; !exists {
			continue
		}
		if q.pendingLabels == nil {
			q.pendingLabels = make(map[uint64]map[string]struct{})
		}
		if q.pendingLabels[node] == nil {
			q.pendingLabels[node] = make(map[string]struct{})
		}
		q.pendingLabels[node][strings.ToLower(label.label)] = struct{}{}
	}
	return nil
}

type cypherMatchPlanBuilder struct {
	mixed       bool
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
		mixed: q.mixedRead != nil, db: q.db, ctx: q.ctx, src: q.src, doc: q.doc, stmt: q.stmt, params: q.params, legacy: q.legacy,
		opt: *optimizer.NewOptimizer(cat), scope: make(map[string]cypherMatchAlias), keys: make(map[string]struct{}),
	}
}

func (q *cypherMultiPathQuery) plan() (*Collection, error) {
	cacheKey, cacheable := q.cypherPlanCacheKey()
	generation := q.db.catalogGeneration.Load()
	var history graphHistoryPlans
	if q.mixedRead != nil && len(q.outerScope) == 0 && !q.optionalSQLMatch && q.graphCollectionOverride == "" {
		history = q.mixedRead.historyPlans
		if plan, ok := history[q.stmt]; ok && plan.generation == generation {
			q.stages = cloneCypherStages(plan.stages)
			q.pathColumns = plan.pathColumns
			return q.matchCollection(plan.vertices, plan.edges, plan.keys)
		}
	}
	if cacheable {
		if plan, ok := q.db.sqlPlanCache.findCypher(cacheKey, generation); ok {
			q.stages = cloneCypherStages(plan.stages)
			q.pathColumns = plan.pathColumns
			if tracker := sqlTrackerFromContext(q.ctx); tracker != nil {
				tracker.planCacheHits++
			}
			return q.matchCollection(plan.vertices, plan.edges, plan.keys)
		}
	}
	b := q.planBuilder()
	for name, kind := range q.outerScope {
		b.scope[name] = kind
	}
	if n := int(q.stmt.PipeWithCount); n > 0 {
		b.stages = make([]cypherMultiPathStage, 0, 1+2*min(n, 256))
	}
	if q.stmt.FromTable.Kind == parser.NodeKindGraphTable {
		table := q.doc.GraphTables[q.stmt.FromTable.ID]
		if err := b.addClause([]parser.NodeRef{table.MatchPath}, q.stmt.WhereExpr, false); err != nil {
			return nil, err
		}
	} else if q.stmt.FromTable.Kind == parser.NodeKindMatchPath && q.mixedRead != nil {
		if err := b.addClause([]parser.NodeRef{q.stmt.FromTable}, q.stmt.WhereExpr, q.optionalSQLMatch); err != nil {
			return nil, err
		}
	} else if source, ok := any(q.doc).(cypherMultiPathSource); ok {
		paths, _ := source.MultiPathMatchSource(q.stmt.FromTable)
		if len(paths) > 0 {
			if err := b.addGroup(q.stmt.FromTable, q.stmt.WhereExpr); err != nil {
				return nil, err
			}
		} else if q.stmt.PipeWithCount == 0 && len(cypherCreateRefs(q.doc, q.stmt)) == 0 {
			return nil, catalog.ErrMultiPathSourceUnsupported
		}
	} else {
		return nil, catalog.ErrMultiPathSourceUnsupported
	}

	source, _ := any(q.doc).(cypherMatchClauseSource)
	for i := int32(0); i < q.stmt.PipeWithCount; i++ {
		// Bound the pipeline stack even when several WITH clauses have no MATCH.
		if len(b.stages) >= 256 || source == nil {
			return nil, catalog.ErrMultiPathSourceUnsupported
		}
		clauseID := q.stmt.PipeWithStart + i
		clause := &q.doc.WithClauses[clauseID]
		if call := cypherCallRef(q.doc, clauseID); call.Kind != parser.NodeKindUnknown {
			if err := b.addCall(call); err != nil {
				return nil, err
			}
		} else if rich, ok := any(q.doc).(cypherExpressionSource); ok {
			expr, alias := rich.CypherUnwind(clauseID)
			if expr.Kind != parser.NodeKindUnknown {
				if err := b.addUnwind(expr, alias); err != nil {
					return nil, err
				}
			} else if err := b.addWith(clause); err != nil {
				return nil, err
			}
		} else if err := b.addWith(clause); err != nil {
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
	var err error
	q.write, err = b.planWrite()
	if err != nil {
		return nil, err
	}
	if err := b.validateReturn(); err != nil {
		return nil, err
	}
	q.stages = b.stages
	q.pathColumns = b.pathColumns
	if (cacheable || history != nil) && q.write == nil {
		plan := cypherCachedPlan{
			generation: generation, stages: cloneCypherStages(b.stages), pathColumns: b.pathColumns,
			vertices: b.vertices, edges: b.edges, keys: b.keys,
		}
		if history != nil {
			history[q.stmt] = plan
		} else {
			q.db.sqlPlanCache.storeCypher(cacheKey, plan)
		}
	}
	return q.matchCollection(b.vertices, b.edges, b.keys)
}

func (q *cypherMultiPathQuery) matchCollection(vertices, edges []parser.NodeRef, keys map[string]struct{}) (*Collection, error) {
	if q.graphCollectionOverride != "" {
		return q.db.GetCollection(q.graphCollectionOverride)
	}
	if len(vertices) == 0 {
		return nil, nil
	}
	if col := q.db.matchGraphTable(q.src, q.doc); col != nil {
		return col, nil
	}
	return q.db.cypherMatchCollectionForElements(q.doc, q.src, vertices, edges, keys)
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
	if len(refs) > 1 || b.mixed {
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
				if err := b.planVertexProperties(v.Predicate, &vertex, incoming); err != nil {
					return err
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
	b.applyCypherAnchorFilters(&stage)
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
		if name, _ := cypherFunction(b.src, b.doc, projection.Expr); name == "collect" {
			if err := b.validateProjection(projection.Expr, "WITH"); err != nil {
				return err
			}
			stage.barrier = clause
		} else if projection.Expr.Kind == parser.NodeKindAggregateExpr {
			aggregate := b.doc.AggregateExprs[projection.Expr.ID]
			if aggregate.HasWindow || aggregate.OrderedSet {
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
		projected := cypherWithProjection{name: name, expr: projection.Expr, kind: b.valueKind(projection.Expr)}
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
	for i := int32(0); i < b.stmt.ProjectionsCount; i++ {
		projection := b.doc.Projections[b.stmt.ProjectionsStart+i]
		if err := b.validateProjection(projection.Expr, "RETURN"); err != nil {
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
		op, _ := cypherExpressionParts(b.doc, projection.Expr)
		fn, _ := cypherFunction(b.src, b.doc, projection.Expr)
		if b.valueKind(projection.Expr) == cypherVertexAlias || b.valueKind(projection.Expr) == cypherVertexListAlias || op == "list" || op == "slice" || op == "map" || op == "comprehension" || fn == "nodes" || fn == "relationships" || fn == "collect" {
			b.pathColumns = append(b.pathColumns, int(i))
		}
	}
	if len(b.stmt.OrderTerms) > 0 {
		names, err := cypherOrderNames(b.src, b.doc, b.stmt, !b.mixed)
		if err != nil {
			return err
		}
		for i, name := range names {
			if name != "" {
				continue
			}
			for _, p := range b.doc.Projections[b.stmt.ProjectionsStart : b.stmt.ProjectionsStart+b.stmt.ProjectionsCount] {
				if cypherProjectionAggregate(b.src, b.doc, p.Expr) {
					return catalog.ErrMultiPathSourceUnsupported
				}
			}
			if err := b.validateScalar(b.stmt.OrderTerms[i].Expr, "ORDER BY"); err != nil {
				return err
			}
		}
	}
	return nil
}

// Both endpoints must be restricted to known tables. Variable-length
// paths may require intermediate nodes owned by unrelated collections.
func (q *cypherMultiPathQuery) singleHopTables() map[string]bool {
	if q.mixedRead != nil || q.write != nil || q.onBinding != nil || len(q.stages) != 1 || len(q.stages[0].paths) != 1 || len(q.doc.VectorFuncs) != 0 {
		return nil
	}
	path := q.stages[0].paths[0]
	if len(path.edges) != 1 || path.edges[0].quantified || path.named != nil || len(path.vertices) != 2 {
		return nil
	}
	required := make(map[string]bool, 2)
	for _, v := range path.vertices {
		if len(v.labels) != 1 || !q.tableLabels[v.labels[0]] {
			return nil
		}
		required[v.labels[0]] = true
	}
	return required
}

func (q *cypherMultiPathQuery) loadVertices(epoch *EpochTx, collection *Collection) error {
	records, err := epoch.listRecords(q.ctx, collection.name, q.charge)
	if err != nil {
		return err
	}
	repository, temporalIDs := q.db.storage.(interface {
		GraphNodeIDForRecordVersion(collection, id string, ordinal uint32, snapshot uint64) (uint64, error)
	})
	filter := graphTraversalFilter(q.ctx)
	for _, record := range records {
		if filter != nil && !filter(collection.name, &record) {
			continue
		}
		var node uint64
		var err error
		if temporalIDs && epoch.SnapshotLSN() != 0 && record.Version != 0 {
			physical := collection.name
			if collection.shards != nil {
				physical = collection.getShard(record.ID).name
			}
			node, err = repository.GraphNodeIDForRecordVersion(physical, record.ID, record.Ordinal, epoch.SnapshotLSN())
		} else {
			node, err = q.vertexNodeID(epoch, collection, record)
		}
		if err != nil {
			if _, historical := querySnapshotLSN(q.ctx); historical {
				return fmt.Errorf("%w for %s/%s: %w", ErrHistoricalGraphIdentity, collection.name, record.ID, err)
			}
			if errors.Is(err, ErrRecordNotFound) {
				continue
			}
			return err
		}
		q.nodes = append(q.nodes, node)
		q.records[node] = record
		if q.nodesByOwner != nil {
			q.nodesByOwner[graphRecordOwner{collection.name, record.ID}] = node
		}
		if q.nodeOwners != nil {
			q.nodeOwners[node] = collection.name
		}
		if q.byRecordID != nil {
			if first := q.byRecordID[record.ID]; first != 0 {
				if q.duplicateIDs == nil {
					q.duplicateIDs = make(map[string][]uint64)
				}
				if q.duplicateIDs[record.ID] == nil {
					q.duplicateIDs[record.ID] = []uint64{first}
				}
				q.duplicateIDs[record.ID] = append(q.duplicateIDs[record.ID], node)
			} else {
				q.byRecordID[record.ID] = node
			}
		}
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

func (q *cypherMultiPathQuery) vertexNodeID(epoch *EpochTx, collection *Collection, record Record) (uint64, error) {
	if record.Version == 0 {
		epoch.mu.Lock()
		provisional := epoch.provisionalNodes[collection.name+"\x00"+record.ID]
		epoch.mu.Unlock()
		if provisional != 0 {
			return provisional, nil
		}
	}
	return collection.LookupNodeID(q.ctx, record.ID)
}

func (q *cypherMultiPathQuery) readGraphOverlay(epoch *EpochTx) (*graph.Txn, error) {
	base, err := epoch.GraphTxn(q.collectionName)
	if err != nil || len(q.graphOwners) == 0 {
		return base, err
	}
	epoch.mu.Lock()
	defer epoch.mu.Unlock()
	var peers []*graph.Txn
	for _, name := range q.graphOwners {
		if peer := epoch.graphs[name]; peer != nil {
			peers = append(peers, peer)
		}
	}
	return base.ReadOverlay(peers)
}

func (q *cypherMultiPathQuery) graphOwnerName(node uint64) string {
	if owner := q.nodeOwners[node]; owner != "" {
		return owner
	}
	return q.collectionName
}

func (q *cypherMultiPathQuery) matchesLabels(node uint64, labels []string) bool {
	for _, label := range labels {
		if q.tableLabels[label] {
			if q.nodeOwners[node] != label {
				return false
			}
			continue
		}
		if len(q.pendingLabels) == 0 && !graphHasVertexLabels(q.graph) {
			continue
		}
		if _, ok := q.pendingLabels[node][strings.ToLower(label)]; ok {
			continue
		}
		if !slices.Contains(q.graph.GetLabelNodes(label), node) {
			return false
		}
	}
	return true
}

func (q *cypherMultiPathQuery) startingNodes(vertex cypherMultiPathVertex) ([]uint64, error) {
	id, keyed := vertex.properties["id"].(string)
	if !keyed {
		for _, property := range vertex.dynamic {
			if !strings.EqualFold(property.name, "id") {
				continue
			}
			value, err := q.graphPropertyValue(property)
			if err != nil || value == nil {
				return nil, err
			}
			id, keyed = value.(string)
			break
		}
	}
	if keyed {
		if duplicates := q.duplicateIDs[id]; duplicates != nil {
			return duplicates, nil
		}
		if node := q.byRecordID[id]; node != 0 {
			return []uint64{node}, nil
		}
		return nil, nil
	}
	return q.nodes, nil
}

func (q *cypherMultiPathQuery) charge() error {
	return q.chargeWork(1)
}

func (q *cypherMultiPathQuery) chargeWork(units int) error {
	if q.mixedRead != nil {
		return q.mixedRead.charge(q.ctx, units)
	}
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
		case cypherPathValue:
			bytes += len(v.Nodes)*20 + len(v.EdgeTypes)*16
			for _, vertex := range v.nodes {
				fields, _ := cypherObject(vertex)
				bytes += 48 + util.EstimateMetadataSize(fields)
			}
			for _, fields := range v.relationships {
				bytes += 48 + int(util.EstimateMetadataValueSize(fields))
			}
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
	if q.explain != nil {
		q.explain[i].InputRows++
	}
	stage := &q.stages[i]
	if stage.call != nil {
		return q.runCall(i, stage.call)
	}
	if stage.unwind != nil {
		return q.runUnwind(i, *stage.unwind)
	}
	if stage.barrier != nil {
		if err := q.reserveBinding(); err != nil {
			return err
		}
		q.boundaryRows = append(q.boundaryRows, q.bindingRow(q.binding))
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
			if projection.source == "" {
				if !rowBuilt {
					row = q.bindingRow(q.binding)
					rowBuilt = true
				}
				value, _, err := q.db.virtualExprValue(q.ctx, q.src, q.doc, projection.expr, row, q.params, q.legacy)
				if err != nil {
					return err
				}
				q.bindCypherVertex(&next, projection.name, value)
				continue
			}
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
		case cypherScalarAlias, cypherVertexListAlias:
			if !rowBuilt {
				row = q.bindingRow(q.binding)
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
		row := q.bindingRow(q.binding)
		matches, err := q.testPredicate(where, row)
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
			if q.countStar {
				q.matchCount++
			} else if q.idStream != nil {
				if err := q.streamIDRow(&row); err != nil {
					return err
				}
			} else {
				q.rows = append(q.rows, row)
			}
			if q.chainComplete() {
				return errChainLimit
			}
			if q.explain != nil {
				q.explain[i].OutputRows++
			}
			return nil
		}
	}
	if match := q.stages[i].match; match != nil {
		match.matched = true
	}
	return q.advanceStage(i)
}

func (q *cypherMultiPathQuery) advanceStage(i int) error {
	if q.explain != nil {
		q.explain[i].OutputRows++
	}
	if i+1 == len(q.stages) {
		if err := q.reserveBinding(); err != nil {
			return err
		}
		if q.onBinding != nil {
			return q.onBinding(q.binding)
		}
		if q.countStar {
			q.matchCount++
			return nil
		}
		if q.idStream != nil {
			if err := q.streamIDRow(nil); err != nil {
				return err
			}
		} else {
			q.rows = append(q.rows, q.bindingRow(q.binding))
		}
		if q.chainComplete() {
			return errChainLimit
		}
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
		row := q.bindingRow(q.binding)
		for _, filter := range stage.match.filters[pathIndex-1] {
			matches, err := q.testPredicate(filter, row)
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
	starts, err := q.startingNodes(path.vertices[0])
	if err != nil {
		return err
	}
	for _, node := range starts {
		if q.orderedWindow > 0 && len(q.rows) >= q.orderedWindow {
			break
		}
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
	record, exists, err := q.graphRecord(node)
	if err != nil {
		return err
	}
	if !exists || q.nullAlias(vertex.alias) {
		return nil
	}
	passes, err := q.matchesVertex(node, record, vertex)
	if err != nil || !passes {
		return err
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
	if position == 0 && q.canFuse(path) {
		if q.adjacency == nil && len(path.edges) >= 3 && q.graphReadSize() > 0 {
			q.adjacency = make([]fusedAdjacency, min(q.graphReadSize(), 256))
		}
		var ids [maxFusedHops]cypherRelationshipID
		return q.fusedHops(path, node, &ids, 0)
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
	ordered := false
	if q.orderedWindow > 0 && position == 0 && band.Dir != 0 && len(q.stmt.OrderTerms) > 1 {
		var err error
		views, ordered, err = q.orderFirstHop(views, band)
		if err != nil {
			return err
		}
	}
	for i, view := range views {
		if ordered && len(q.rows) >= q.orderedWindow && i > 0 && views[i-1].Edge.Target != view.Edge.Target {
			break
		}

		if err := q.charge(); err != nil {
			return err
		}
		q.recordCypherExpansion(stageIndex, pathIndex)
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
			hop := cypherQuantifiedHop{hop: cypherPathHop{target: target, kind: kind, weight: view.Edge.Weight}, id: id}
			if q.pathDetails {
				hop.properties = view.Properties
			}
			trail.hops = append(trail.hops, hop)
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
	return checkCypherScalar(src, doc, ref, hasAlias, 0)
}

func checkCypherScalar(src []byte, doc *parser.QueryDoc, ref parser.NodeRef, hasAlias func(string) bool, depth int) bool {
	if depth >= 256 {
		return false
	}
	check := func(child parser.NodeRef) bool {
		return checkCypherScalar(src, doc, child, hasAlias, depth+1)
	}
	if op, args := cypherExpressionParts(doc, ref); op != "" {
		switch op {
		case "comprehension":
			if !check(args[0]) {
				return false
			}
			local := cypherIdentifierName(src, doc, args[1])
			lookup := func(alias string) bool {
				return strings.EqualFold(alias, local) || hasAlias == nil || hasAlias(alias)
			}
			for _, part := range args[2:] {
				if part.Kind != parser.NodeKindUnknown && !checkCypherScalar(src, doc, part, lookup, depth+1) {
					return false
				}
			}
			return true
		case "property":
			return check(args[0])
		case "map":
			for i := 1; i < len(args); i += 2 {
				if !check(args[i]) {
					return false
				}
			}
			return true
		case "list", "index", "slice", "in", "not_in", "starts", "ends", "contains", "regex", "concat":
			for _, arg := range args {
				if arg.Kind != parser.NodeKindUnknown && !check(arg) {
					return false
				}
			}
			return true
		default:
			return false
		}
	}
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
		return (len(name) > 0 && (name[0] == '$' || name[0] == '@' || name[0] == '[')) || hasAlias(name)
	case parser.NodeKindNumber:
		return true
	case parser.NodeKindString:
		literal := doc.Strings[ref.ID]
		value := sourceSpan(src, literal.Start+1, literal.End-1)
		return !literal.Escape && !strings.ContainsRune(value, 92) && !strings.Contains(value, "''")
	case parser.NodeKindFunctionExpr:
		name, args := cypherFunction(src, doc, ref)
		if !cypherScalarArity(name, len(args)) {
			return false
		}
		for _, arg := range args {
			if !check(arg) {
				return false
			}
		}
		return true
	case parser.NodeKindInExpr:
		in := doc.InExprs[ref.ID]
		if in.HasSubquery || !check(in.Expr) {
			return false
		}
		if in.IsParam {
			return check(in.ParamRef)
		}
		for _, item := range doc.Nodes[in.ListStart : in.ListStart+in.ListCount] {
			if !check(item) {
				return false
			}
		}
		return true
	case parser.NodeKindCaseExpr:
		choice := doc.CaseExprs[ref.ID]
		operand := cypherCaseOperand(choice)
		if operand.Kind != parser.NodeKindUnknown && !check(operand) {
			return false
		}
		for _, branch := range doc.CaseWhens[choice.WhensStart : choice.WhensStart+choice.WhensCount] {
			if !check(branch.Condition) || !check(branch.Value) {
				return false
			}
		}
		return !choice.HasElse || check(choice.Else)
	case parser.NodeKindSubqueryExpr:
		mode, _ := graphSubquery(doc, ref)
		return mode != ""
	case parser.NodeKindVectorFunc:
		vf := doc.VectorFuncs[ref.ID]
		return check(vf.VectorA) && check(vf.VectorB)
	case parser.NodeKindUnaryExpr:
		un := doc.UnaryExprs[ref.ID]
		return lexer.Kind(un.Operator) == lexer.KindNot && check(un.Expr)
	case parser.NodeKindBinaryExpr:
		be := doc.BinaryExprs[ref.ID]
		if be.NullTest != parser.NullTestNone {
			return check(be.Left)
		}
		switch lexer.Kind(be.Operator) {
		case lexer.KindAnd, lexer.KindOr, lexer.KindEquals, lexer.KindNotEqual, lexer.KindLessThan,
			lexer.KindLessEqual, lexer.KindGreaterThan, lexer.KindGreaterEqual, lexer.KindPlus,
			lexer.KindDash, lexer.KindAsterisk, lexer.KindSlash, lexer.KindPercent, lexer.KindCosineDist, lexer.KindL2Dist, lexer.KindIPDist:
			return check(be.Left) && check(be.Right)
		}
	}
	return false
}

func isMultiPathFilter(src []byte, doc *parser.QueryDoc, ref parser.NodeRef, hasAlias func(string) bool, depth int) bool {
	return checkCypherScalar(src, doc, ref, hasAlias, depth)
}

// matchGraphTable selects the shared namespace from an explicit table label.
func (db *Database) matchGraphTable(src []byte, doc *parser.QueryDoc) *Collection {
	db.mu.RLock()
	defer db.mu.RUnlock()
	for _, label := range doc.VertexLabels {
		if col := db.collections[sourceSpan(src, label.Start, label.End)]; col != nil {
			if _, ok := col.GetGraph().(*collectionGraph); ok {
				return col
			}
		}
	}
	return nil
}
