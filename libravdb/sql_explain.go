package libravdb

import (
	"context"
	"fmt"
	"time"

	"github.com/xDarkicex/lexer/parser"
	"github.com/xDarkicex/libravdb/internal/catalog"
	"github.com/xDarkicex/libravdb/internal/optimizer"
)

const sqlExplainColumn = "libravdb_explain"

// SQLExplainColumn is the stable output column name for EXPLAIN ANALYZE.
const SQLExplainColumn = sqlExplainColumn

// SQLExplainPlan is the stable JSON value returned by EXPLAIN ANALYZE.
// Estimated rows are intentionally absent: the graph planner does not yet
// have a cardinality estimator, so reporting an estimate would be misleading.
type SQLExplainPlan struct {
	Strategy            string            `json:"strategy"`
	Anchor              string            `json:"anchor,omitempty"`
	ActualRows          uint64            `json:"actual_rows"`
	GraphExpansions     uint64            `json:"graph_expansions"`
	PredicateRejections uint64            `json:"predicate_rejections"`
	IndexHits           uint64            `json:"index_hits"`
	ExecutionTimeNanos  uint64            `json:"execution_time_ns"`
	PlanReused          bool              `json:"plan_reused"`
	SnapshotLSN         uint64            `json:"snapshot_lsn,omitempty"`
	Stages              []SQLExplainStage `json:"stages,omitempty"`
}

func (db *Database) executeSQLExplain(ctx context.Context, src []byte, doc *parser.QueryDoc, boundParams *optimizer.ParameterSet, legacyParams QueryParams, sessionConfig *SessionConfig, tracker *sqlQueryTracker) (*SearchResults, error) {
	if doc == nil || !doc.Explain {
		return nil, fmt.Errorf("invalid EXPLAIN query")
	}
	if doc.ExplainQueryStart >= uint32(len(src)) || doc.ExplainQueryEnd <= doc.ExplainQueryStart || doc.ExplainQueryEnd > uint32(len(src)) {
		return nil, fmt.Errorf("invalid EXPLAIN query span")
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
	if !graph {
		return nil, fmt.Errorf("EXPLAIN ANALYZE currently supports graph queries only")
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
	if tracker != nil {
		tracker.rowsReturned = actualRows
		tracker.rowsReturnedOverride = true
	}
	plan := SQLExplainPlan{
		Strategy:            strategy,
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
	return sqlExplainResult(plan, elapsed), nil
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
