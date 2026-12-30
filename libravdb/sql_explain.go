package libravdb

import (
	"context"
	"fmt"
	"time"

	"github.com/xDarkicex/lexer/parser"
	"github.com/xDarkicex/libravdb/internal/catalog"
	"github.com/xDarkicex/libravdb/internal/optimizer"
	"github.com/xDarkicex/libravdb/internal/sqlparse"
)

const sqlExplainColumn = "libravdb_explain"

// SQLExplainColumn is the stable output column name for EXPLAIN ANALYZE.
const SQLExplainColumn = sqlExplainColumn

// SQLExplainPlan is the stable JSON value returned by EXPLAIN ANALYZE.
// Estimated rows are intentionally absent: the graph planner does not yet
// have a cardinality estimator, so reporting an estimate would be misleading.
type SQLExplainPlan struct {
	IndexKeyColumns     int                `json:"index_key_columns,omitempty"`
	CoveringIndex       bool               `json:"covering_index,omitempty"`
	PartialIndex        bool               `json:"partial_index,omitempty"`
	Strategy            string             `json:"strategy"`
	Collection          string             `json:"collection,omitempty"`
	Index               string             `json:"index,omitempty"`
	IndexBuildRows      uint64             `json:"index_build_rows,omitempty"`
	Indexes             []string           `json:"indexes,omitempty"`
	RowsExamined        uint64             `json:"rows_examined"`
	RowsReturned        uint64             `json:"rows_returned"`
	Sort                string             `json:"sort,omitempty"`
	Ranking             *SQLExplainRanking `json:"ranking,omitempty"`
	Anchor              string             `json:"anchor,omitempty"`
	ActualRows          uint64             `json:"actual_rows"`
	GraphExpansions     uint64             `json:"graph_expansions"`
	PredicateRejections uint64             `json:"predicate_rejections"`
	IndexHits           uint64             `json:"index_hits"`
	ExecutionTimeNanos  uint64             `json:"execution_time_ns"`
	PlanReused          bool               `json:"plan_reused"`
	SnapshotLSN         uint64             `json:"snapshot_lsn,omitempty"`
	Stages              []SQLExplainStage  `json:"stages,omitempty"`
}

func (db *Database) executeSQLExplain(ctx context.Context, src []byte, doc *parser.QueryDoc, boundParams *optimizer.ParameterSet, legacyParams QueryParams, sessionConfig *SessionConfig, tracker *sqlQueryTracker) (*SearchResults, error) {
	if doc == nil || !doc.Explain {
		return nil, fmt.Errorf("invalid EXPLAIN query")
	}
	if err := sqlparse.ValidateExplainInput(src, doc); err != nil {
		return nil, err
	}
	strategy, anchor, graph := explainGraphShape(src, doc)
	var stages []SQLExplainStage
	var snapshot uint64
	if strategy == "mixed_graph_read" {
		if db.config.cypherMultiPathWork <= 0 {
			return nil, catalog.ErrMultiPathSourceUnsupported
		}
		if !doc.ExplainAnalyze {
			epoch, closeRead, err := db.mixedReadEpoch(ctx, src, doc, boundParams)
			if err != nil {
				return nil, err
			}
			defer closeRead()
			stages = []SQLExplainStage{{Strategy: "relational_scan"}, {Strategy: "graph_pipeline"}}
			return sqlExplainResult(SQLExplainPlan{Strategy: strategy, Stages: stages, SnapshotLSN: epoch.SnapshotLSN()}, 0), nil
		}
		ctx = context.WithValue(ctx, cypherExplainStagesKey{}, &stages)
		ctx = context.WithValue(ctx, mixedExplainSnapshotKey{}, &snapshot)
	}
	if strategy == "graph_grouped_match" || strategy == "graph_grouped_merge" {
		if db.config.cypherMultiPathWork <= 0 {
			return nil, catalog.ErrMultiPathSourceUnsupported
		}
		query := cypherMultiPathQuery{db: db, ctx: ctx, src: src, doc: doc, params: boundParams, legacy: legacyParams}
		var err error
		if strategy == "graph_grouped_merge" {
			_, err = query.planMerge(&doc.MergeStmts[0])
		} else if len(doc.SelectStmts) == 1 {
			query.stmt = &doc.SelectStmts[0]
			_, err = query.plan()
		} else {
			err = catalog.ErrMultiPathSourceUnsupported
		}
		if err != nil {
			return nil, err
		}
		if !doc.ExplainAnalyze {
			stages = query.explainStages()
			if strategy == "graph_grouped_merge" {
				stages = append(stages, SQLExplainStage{Strategy: "merge"})
			}
			return sqlExplainResult(SQLExplainPlan{Strategy: strategy, Stages: stages}, 0), nil
		}
		if strategy == "graph_grouped_merge" || query.write != nil {
			return nil, fmt.Errorf("EXPLAIN ANALYZE requires a read-only grouped query")
		}
		ctx = context.WithValue(ctx, cypherExplainStagesKey{}, &stages)
	}
	if !doc.ExplainAnalyze {
		return nil, fmt.Errorf("EXPLAIN without ANALYZE is not supported; use EXPLAIN ANALYZE")
	}
	details := &SQLExplainPlan{}
	if !graph {
		if len(doc.SelectStmts) == 0 {
			return nil, fmt.Errorf("EXPLAIN ANALYZE requires a read-only SELECT")
		}
		details.Strategy = virtualExplainStrategy(doc)
		if i := rootSelectIndex(doc); i >= 0 && i < len(doc.SelectStmts) {
			stmt := &doc.SelectStmts[i]
			if stmt.FromTable.Kind == parser.NodeKindTableExpr {
				table := doc.TableExprs[stmt.FromTable.ID]
				if !table.IsDerived && len(doc.CTEs) == 0 {
					details.Collection = sourceSpan(src, table.Start, table.End)
				}
			}
		}
		tracker.executor.explain = details
	}

	before := sqlTrackerSnapshot(tracker)
	started := time.Now()
	innerSQL := string(src[doc.ExplainQueryStart:doc.ExplainQueryEnd])
	results, err := db.queryWithBoundParamsAndConfigInternal(ctx, innerSQL, boundParams, legacyParams, sessionConfig, tracker, nil)
	elapsed := time.Since(started)
	if err != nil {
		return nil, err
	}
	after := sqlTrackerSnapshot(tracker)
	actualRows := uint64(0)
	if results != nil {
		actualRows = uint64(results.Total)
		if actualRows < uint64(len(results.Results)) {
			actualRows = uint64(len(results.Results))
		}
	}
	if !graph {
		strategy = details.Strategy
		snapshot = details.SnapshotLSN
	}
	*details = SQLExplainPlan{
		Strategy:            strategy,
		Collection:          details.Collection,
		Index:               details.Index,
		IndexKeyColumns:     details.IndexKeyColumns,
		CoveringIndex:       details.CoveringIndex,
		PartialIndex:        details.PartialIndex,
		Indexes:             details.Indexes,
		IndexBuildRows:      details.IndexBuildRows,
		Sort:                details.Sort,
		Ranking:             details.Ranking,
		RowsExamined:        after.rowsExamined - before.rowsExamined,
		RowsReturned:        actualRows,
		Stages:              stages,
		SnapshotLSN:         snapshot,
		Anchor:              anchor,
		ActualRows:          actualRows,
		GraphExpansions:     after.graphExpansions - before.graphExpansions,
		PredicateRejections: after.predicateRejections - before.predicateRejections,
		IndexHits:           after.indexHits - before.indexHits,
		ExecutionTimeNanos:  uint64(maxDurationNanos(elapsed)),
		PlanReused:          after.planCacheHits > before.planCacheHits,
	}
	tracker.executor.explain = details
	return sqlExplainResult(*details, elapsed), nil
}

func sqlExplainResult(plan SQLExplainPlan, elapsed time.Duration) *SearchResults {
	return &SearchResults{
		Results:     []*SearchResult{{ID: "1", Score: 1, Metadata: map[string]interface{}{sqlExplainColumn: plan}}},
		Took:        elapsed,
		Total:       1,
		Columns:     []string{sqlExplainColumn},
		ColumnTypes: []uint16{catalog.TypeJSONB},
	}
}

type sqlTrackerSnapshotValue struct {
	rowsExamined        uint64
	planCacheHits       uint64
	graphExpansions     uint64
	predicateRejections uint64
	indexHits           uint64
}

func sqlTrackerSnapshot(tracker *sqlQueryTracker) sqlTrackerSnapshotValue {
	if tracker == nil {
		return sqlTrackerSnapshotValue{}
	}
	return sqlTrackerSnapshotValue{
		rowsExamined:        tracker.rowsExamined,
		planCacheHits:       tracker.planCacheHits,
		graphExpansions:     tracker.graphExpansions,
		predicateRejections: tracker.predicateRejections,
		indexHits:           tracker.indexHits,
	}
}

func maxDurationNanos(duration time.Duration) int64 {
	if duration < 0 {
		return 0
	}
	return duration.Nanoseconds()
}

func explainGraphShape(src []byte, doc *parser.QueryDoc) (strategy, anchor string, graph bool) {
	if doc == nil {
		return "", "", false
	}
	if root := rootSelectIndex(doc); root >= 0 && root < len(doc.SelectStmts) && isMixedGraphRead(doc, &doc.SelectStmts[root]) {
		return "mixed_graph_read", "", true
	}
	if grouped, ok := any(doc).(interface{ HasGroupedMergeMatchPrefix() bool }); ok && grouped.HasGroupedMergeMatchPrefix() && len(doc.MergeStmts) == 1 {
		return "graph_grouped_merge", "", true
	}
	if source, ok := any(doc).(interface{ HasMultiPathMatchSource() bool }); ok && source.HasMultiPathMatchSource() {
		return "graph_grouped_match", "", true
	}
	for i := range doc.SelectStmts {
		stmt := &doc.SelectStmts[i]
		for j := range stmt.Joins {
			join := &stmt.Joins[j]
			if join.MatchPath.Kind != parser.NodeKindMatchPath || join.MatchPath.ID < 0 || int(join.MatchPath.ID) >= len(doc.MatchPaths) {
				continue
			}
			path := &doc.MatchPaths[join.MatchPath.ID]
			return "graph_join_match", virtualMatchAnchor(src, doc, path), true
		}
		if stmt.FromTable.Kind == parser.NodeKindGraphTable {
			return "graph_table_match", "", true
		}
	}
	return "", "", false
}

// SQLExplainRanking describes measured scoring work. BufferBytes counts the
// backing arrays of the optimized fusion windows, excluding maps and row data.
type SQLExplainRanking struct {
	CandidateLimit   int    `json:"candidate_limit,omitempty"`
	IndexHits        int    `json:"vector_index_hits,omitempty"`
	UnionSize        int    `json:"candidate_union,omitempty"`
	Mode             string `json:"mode"`
	PostingsExamined uint64 `json:"postings_examined"`
	BM25Candidates   uint64 `json:"bm25_candidates"`
	VectorDistances  uint64 `json:"vector_distances"`
	VectorCandidates uint64 `json:"vector_candidates"`
	TimeNanos        uint64 `json:"time_ns"`
	BufferBytes      uint64 `json:"window_buffer_bytes,omitempty"`
}

func explainDetails(ctx context.Context) *SQLExplainPlan {
	if tracker := sqlTrackerFromContext(ctx); tracker != nil {
		return tracker.executor.explain
	}
	return nil
}

// Virtual SELECTs bypass the physical optimizer. Classify their outer
// operation separately so a nested query cannot replace its parent's plan.
func virtualExplainStrategy(doc *parser.QueryDoc) string {
	if len(doc.CTEs) > 0 {
		return "cte"
	}
	if i := rootSelectIndex(doc); i >= 0 && i < len(doc.SelectStmts) {
		s := &doc.SelectStmts[i]
		switch {
		case s.SetOp != parser.SetOpNone:
			return "set_operation"
		case virtualSelectHasWindow(doc, s):
			return "window"
		case virtualSelectHasAggregate(doc, s) || len(s.GroupBy) > 0:
			return "aggregate"
		case len(s.Joins) > 0:
			return "join"
		case selectHasDerivedRelation(doc, s) || len(doc.SubqueryExprs) > 0:
			return "subquery"
		}
	}
	return "scalar_select"
}

func (p *SQLExplainPlan) physical(plan *optimizer.PhysicalPlan) {
	if p.Strategy == "cte" || p.Strategy == "set_operation" || p.Strategy == "subquery" {
		return
	}
	p.Collection, p.SnapshotLSN = plan.CollectionName, plan.SnapshotLSN
	switch {
	case catalog.IsSystemTableOID(plan.CollectionOID) || isSystemTableName(plan.CollectionName):
		p.Strategy = "system_table"
	case plan.HasRRF:
		p.Strategy = "reciprocal_rank_fusion"
		p.Ranking = &SQLExplainRanking{Mode: "exact", CandidateLimit: plan.HybridCandidates}
	case plan.BM25 != nil:
		p.Strategy = "bm25"
		p.Index = plan.BM25.Index
		p.Ranking = &SQLExplainRanking{Mode: "exact"}
	case plan.HasVectorOperator:
		p.Strategy = "vector_scan"
	case plan.Kind == optimizer.QueryKindJoin:
		p.Strategy = "join"
	case plan.Kind == optimizer.QueryKindAggregate:
		p.Strategy = "aggregate"
	case plan.Kind == optimizer.QueryKindMultiModal:
		p.Strategy = "multimodal"
	case isHybridQuery(plan):
		p.Strategy = "filtered_vector"
	case plan.Kind == optimizer.QueryKindKNN:
		p.Strategy = "vector_search"
	case plan.Kind == optimizer.QueryKindVectorProjection:
		p.Strategy = "vector_scan"
	case plan.HasLimit && plan.Limit == 0:
		p.Strategy = "empty_page"
	case plan.RandomOrder:
		p.Strategy = "random_sample"
		if plan.SeededSample {
			p.Strategy = "repeatable_sample"
		}
	default:
		p.Strategy = "table_scan"
		if plan.OrderBy != "" {
			p.Sort = "full"
		}
	}
}

func (p *SQLExplainPlan) primaryLookup() {
	if p != nil && p.Strategy == "table_scan" {
		p.Strategy, p.Index = "primary_key_lookup", "PRIMARY"
	}
}

func explainRanking(ctx context.Context) *SQLExplainRanking {
	if p := explainDetails(ctx); p != nil {
		return p.Ranking
	}
	return nil
}

func (r *SQLExplainRanking) finish(start time.Time) {
	r.TimeNanos = uint64(time.Since(start))
}
