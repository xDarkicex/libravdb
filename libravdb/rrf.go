package libravdb

import (
	"cmp"
	"context"
	"fmt"
	"math"
	"slices"
	"sort"
	"strings"
	"time"

	"github.com/xDarkicex/lexer/parser"
	"github.com/xDarkicex/libravdb/internal/optimizer"
)

const defaultRRFK = 60.0

type rrfCandidate struct {
	record   *Record
	metadata map[string]interface{}
	values   []float64
	valid    []bool
	score    float64
}

// executeRRF evaluates true reciprocal-rank fusion over the candidate set
// produced by relational and graph predicates. Each signal receives its own
// deterministic ranking (distance ascending; lexical/centrality descending),
// and the fused score is the sum of weight/(k+rank).
func (e *Executor) executeRRF(ctx context.Context, plan *optimizer.PhysicalPlan, snapshotLSN uint64) (*SearchResults, error) {
	if plan == nil || !plan.HasRRF || len(plan.RRFComponents) < 2 {
		return nil, fmt.Errorf("invalid RRF plan")
	}
	col, err := e.db.GetCollection(plan.CollectionName)
	if err != nil {
		return nil, err
	}

	stats := explainRanking(ctx)
	if stats != nil {
		defer stats.finish(time.Now())
		for _, c := range plan.RRFComponents {
			if c.Kind == optimizer.RRFComponentBM25 {
				explainDetails(ctx).Index = c.TextColumn
				break
			}
		}
	}
	// An omitted LIMIT is -1. A zero-sized page needs no candidate scan.
	if plan.Limit == 0 {
		return &SearchResults{Columns: plan.Projections}, nil
	}
	if snapshotLSN == 0 && len(plan.RRFComponents) == 2 {
		if out, used, err := executeHybridRRF(ctx, col, plan); used {
			return out, err
		}
	}
	records, err := e.rrfRecords(ctx, col, plan, snapshotLSN)
	if err != nil {
		return nil, err
	}
	if len(records) == 0 {
		return &SearchResults{Columns: plan.Projections}, nil
	}
	joinedMetadata, err := e.rrfJoinedMetadata(ctx, col, plan, records, snapshotLSN)
	if err != nil {
		return nil, err
	}

	// All candidates see the same bound full-text query for each signal.
	width := len(plan.RRFComponents)
	lexical := make([]preparedFTSPredicate, width)
	var bmSignals []map[string]float64
	for i, c := range plan.RRFComponents {
		switch c.Kind {
		case optimizer.RRFComponentFTSRank:
			lexical[i] = preparePlainRank(c.TextQuery)
		case optimizer.RRFComponentBM25:
			if bmSignals == nil {
				bmSignals = make([]map[string]float64, width)
			}
			bmSignals[i], err = bm25Signal(ctx, col, plan, c)
			if err != nil {
				return nil, err
			}
		}
	}
	candidates := make([]rrfCandidate, 0, len(records))
	allValues := make([]float64, len(records)*width)
	allValid := make([]bool, len(records)*width)
	for j := range records {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		rec := &records[j]
		start, end := j*width, (j+1)*width
		values := allValues[start:end:end]
		valid := allValid[start:end:end]
		for i := range plan.RRFComponents {
			if bmSignals != nil && bmSignals[i] != nil {
				values[i], valid[i] = bmSignals[i][rec.ID]
				continue
			}
			value, ok, valueErr := e.rrfComponentValue(ctx, col, rec, plan.RRFComponents[i], snapshotLSN, &lexical[i])
			if valueErr != nil {
				return nil, valueErr
			}
			values[i], valid[i] = value, ok
		}
		metadata := rec.Metadata
		if joined, ok := joinedMetadata[rec.ID]; ok {
			metadata = joined
		}
		candidates = append(candidates, rrfCandidate{record: rec, metadata: metadata, values: values, valid: valid})
	}

	if len(candidates) == 0 {
		return &SearchResults{Columns: plan.Projections}, nil
	}
	if stats != nil {
		for _, candidate := range candidates {
			for i, valid := range candidate.valid {
				if !valid {
					continue
				}
				switch plan.RRFComponents[i].Kind {
				case optimizer.RRFComponentBM25:
					stats.BM25Candidates++
				case optimizer.RRFComponentVectorDistance:
					stats.VectorCandidates++
					stats.VectorDistances++
				}
			}
		}
	}
	k := rrfConstant(plan.RRFK)
	for componentIndex, component := range plan.RRFComponents {
		addRankSignal(candidates, componentIndex, component.Ascending, k, component.Weight, func(i int) string { return candidates[i].record.ID })
	}

	// Every signal must rank the entire candidate set. Only the final
	// fused order can be truncated. Sort indices to avoid moving wide rows.
	order := rrfWindow(candidates, plan.Offset, plan.Limit)
	out := &SearchResults{Columns: plan.Projections, Results: make([]*SearchResult, 0, len(order))}
	for _, i := range order {
		candidate := &candidates[i]
		out.Results = append(out.Results, projectRRF(plan, candidate.record.ID, candidate.score, candidate.metadata))
	}
	out.Total = len(out.Results)
	return out, nil
}

func rrfConstant(k float64) float64 {
	if k <= 0 || math.IsNaN(k) || math.IsInf(k, 0) {
		return defaultRRFK
	}
	return k
}

func projectRRF(plan *optimizer.PhysicalPlan, id string, score float64, source map[string]any) *SearchResult {
	metadata := make(map[string]interface{}, len(plan.Projections)+1)
	if len(plan.Projections) == 0 {
		metadata = cloneMetadata(source)
		if metadata == nil {
			metadata = make(map[string]interface{})
		}
	}
	for _, ref := range plan.ProjectionRefs {
		if value, ok := recordMetadataValue(source, ref.SourceName); ok {
			metadata[ref.OutputName] = value
		}
	}
	for _, column := range plan.Projections {
		if strings.EqualFold(column, "id") {
			metadata[column] = id
			continue
		}
		if strings.EqualFold(column, plan.RRFAlias) {
			metadata[column] = score
			continue
		}
		if value, ok := recordMetadataValue(source, column); ok {
			metadata[column] = value
		}
	}
	if len(plan.Passages) > 0 {
		projectPassages(plan, id, source, metadata)
	}
	if plan.RRFAlias != "" {
		metadata[plan.RRFAlias] = score
	}
	return &SearchResult{ID: id, Score: float32(score), Metadata: metadata}
}

func rrfWindow(candidates []rrfCandidate, offset, limit int) []int {
	offset = max(0, offset)
	if offset >= len(candidates) {
		return nil
	}
	end := len(candidates)
	if limit > 0 && limit < end-offset {
		end = offset + limit
	}
	compare := func(i, j int) int {
		a, b := &candidates[i], &candidates[j]
		if c := cmp.Compare(b.score, a.score); c != 0 {
			return c
		}
		if c := strings.Compare(a.record.ID, b.record.ID); c != 0 {
			return c
		}
		return cmp.Compare(i, j)
	}
	if end <= len(candidates)/4 {
		h := bestK[int]{k: end, items: make([]int, 0, end), compare: compare}
		for i := range candidates {
			h.offer(i)
		}
		return h.sorted()[offset:]
	}
	order := make([]int, len(candidates))
	for i := range order {
		order[i] = i
	}
	slices.SortFunc(order, compare)
	return order[offset:end]
}

// rrfJoinedMetadata preserves the relational side of a multimodal query. RRF
// ranks the base/graph candidate once, but a SELECT may also project columns
// from ordinary JOIN relations (for example author.name). Reuse the existing
// join row semantics so ON predicates and SQL NULL padding stay consistent.
func (e *Executor) rrfJoinedMetadata(ctx context.Context, left *Collection, plan *optimizer.PhysicalPlan, leftRecords []Record, snapshotLSN uint64) (map[string]map[string]interface{}, error) {
	if len(plan.Joins) == 0 {
		return nil, nil
	}
	leftAlias := plan.CollectionName
	if plan.Joins[0].LeftAlias != "" {
		leftAlias = plan.Joins[0].LeftAlias
	}
	rows := make([]sqlJoinRow, 0, len(leftRecords))
	leftColumns := collectionColumns(left)
	for i := range leftRecords {
		record := &leftRecords[i]
		rows = append(rows, sqlJoinRow{Sources: map[string]*Record{leftAlias: record}, Schemas: map[string][]string{leftAlias: leftColumns}, BaseAlias: leftAlias})
	}
	for _, join := range plan.Joins {
		right, err := e.db.GetCollection(join.CollectionName)
		if err != nil {
			return nil, err
		}
		var rightRecords []Record
		if snapshotLSN != 0 {
			err = right.ListVisibleAtLSN(ctx, snapshotLSN, func(rec *Record) bool {
				rightRecords = append(rightRecords, *rec)
				return true
			})
		} else {
			rightRecords, err = recordsVisibleInContext(ctx, right)
		}
		if err != nil {
			return nil, err
		}
		rows = applyRelationalJoin(rows, rightRecords, collectionColumns(right), join)
	}

	out := make(map[string]map[string]interface{}, len(rows))
	for _, row := range rows {
		result := row.searchResult()
		if result.ID == "" {
			continue
		}
		metadata := cloneMetadata(result.Metadata)
		if metadata == nil {
			metadata = make(map[string]interface{})
		}
		// The base record identity remains the result identity even when the
		// joined relation also has an id column.
		metadata["id"] = result.ID
		out[result.ID] = metadata
	}
	return out, nil
}

// rrfRecords resolves visibility once. Filtering, join projection and every
// ranking signal must read the same record version, including staged writes.
func (e *Executor) rrfRecords(ctx context.Context, col *Collection, plan *optimizer.PhysicalPlan, snapshotLSN uint64) ([]Record, error) {
	var records []Record
	var err error
	if snapshotLSN == 0 {
		records, err = recordsVisibleInContext(ctx, col)
		if err != nil {
			return nil, err
		}
	}
	joined := len(plan.Joins) > 0 || len(plan.GraphJoins) > 0
	var ids map[string]struct{}
	if joined {
		var anchors []string
		switch {
		case snapshotLSN != 0:
			anchors, err = e.multiModalAnchorsAtLSN(ctx, col, plan.Joins, snapshotLSN)
		case len(plan.Joins) > 0:
			anchors, err = e.multiModalAnchorsFromRecords(ctx, records, plan.Joins)
		default:
			anchors = make([]string, len(records))
			for i := range records {
				anchors[i] = records[i].ID
			}
		}
		if err != nil {
			return nil, err
		}
		switch {
		case len(plan.GraphJoins) == 0:
			ids = make(map[string]struct{}, len(anchors))
			for _, id := range anchors {
				ids[id] = struct{}{}
			}
		case snapshotLSN != 0:
			ids, err = e.multiModalGraphCandidatesAtLSN(ctx, col, plan, anchors, snapshotLSN)
		default:
			ids, err = e.multiModalGraphCandidates(ctx, col, plan.GraphJoins, anchors)
		}
		if err != nil || len(ids) == 0 {
			return nil, err
		}
	}
	if snapshotLSN != 0 {
		if joined {
			records = make([]Record, 0, len(ids))
			for id := range ids {
				if err := ctx.Err(); err != nil {
					return nil, err
				}
				if rec, err := col.GetAtLSN(ctx, id, snapshotLSN); err == nil && rec != nil {
					records = append(records, *rec)
				}
			}
		} else {
			err = col.ListVisibleAtLSN(ctx, snapshotLSN, func(rec *Record) bool { records = append(records, *rec); return true })
			if err != nil {
				return nil, err
			}
		}
	}
	// Terminal predicates have already been handled by graph traversal.
	predicates := plan.Predicates
	if len(plan.GraphJoins) > 0 {
		alias := plan.GraphJoins[0].LeftAlias
		predicates = nil
		for _, p := range plan.Predicates {
			if p.Alias == "" || strings.EqualFold(p.Alias, alias) {
				predicates = append(predicates, p)
			}
		}
	}
	// Unjoined ranks must also apply disjunctions and text predicates
	// before assigning positions in any signal.
	if !joined && !planHasPredicates(plan) && len(plan.FTSPredicates) == 0 || joined && snapshotLSN != 0 && len(predicates) == 0 {
		return records, nil
	}
	filtered := make([]Record, 0, len(records))
	for i := range records {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		rec := &records[i]
		if joined && snapshotLSN == 0 {
			if _, ok := ids[rec.ID]; !ok {
				continue
			}
		}
		if !joined {
			if !planMatchesRecord(plan, *rec) || !recordMatchesFTSPredicates(*rec, plan.FTSPredicates) {
				continue
			}
		} else if !recordMatchesPredicates(*rec, predicates) {
			continue
		}
		filtered = append(filtered, *rec)
	}
	return filtered, nil
}

func preparePlainRank(query string) preparedFTSPredicate {
	root := parseFTSQueryConfig(query, "plain", "simple")
	return preparedFTSPredicate{root: root, terms: simpleFTSConjunction(root)}
}

func (p *preparedFTSPredicate) rankPlain(text string) float64 {
	if len(p.terms) == 0 {
		return 0
	}
	// Bound repeated scans of long documents for large conjunctions.
	if len(p.terms) > 8 {
		return rankFTSQuery(text, "simple", 0, p.root, len(p.terms))
	}
	return p.rankConjunction(text)
}

func (e *Executor) rrfComponentValue(ctx context.Context, col *Collection, rec *Record, component optimizer.RRFComponent, snapshotLSN uint64, lexical *preparedFTSPredicate) (float64, bool, error) {
	switch component.Kind {
	case optimizer.RRFComponentVectorDistance:
		if len(rec.Vector) == 0 || len(rec.Vector) != len(component.Vector) {
			return 0, false, nil
		}
		return float64(computeVectorScore(col, optimizer.VectorFuncProjection{
			IsDistance:  component.Ascending,
			QueryVector: component.Vector,
		}, rec.Vector)), true, nil
	case optimizer.RRFComponentFTSRank:
		text, ok := recordMetadataValue(rec.Metadata, component.TextColumn)
		if !ok || text == nil {
			return 0, false, nil
		}
		rank := lexical.rankPlain(recordMetaToString(text))
		// A zero lexical score is not a member of the lexical result list and
		// therefore contributes no reciprocal-rank term.
		return rank, rank > 0, nil
	case optimizer.RRFComponentGraphCentrality:
		if col.graph == nil {
			return 0, false, fmt.Errorf("GRAPH_CENTRALITY requires a graph-backed collection")
		}
		nodeID, err := e.lookupNodeIDInContext(ctx, col.name, rec.ID)
		if err != nil {
			return 0, false, nil
		}
		if snapshotLSN != 0 {
			return col.graph.CentralityAtLSN(nodeID, snapshotLSN), true, nil
		}
		return col.graph.GraphCentrality(nodeID), true, nil
	default:
		return 0, false, fmt.Errorf("unknown RRF component kind %d", component.Kind)
	}
}

func recordMetadataValue(metadata map[string]interface{}, name string) (interface{}, bool) {
	if value, ok := metadata[name]; ok {
		return value, true
	}
	for key, value := range metadata {
		if strings.EqualFold(key, name) {
			return value, true
		}
	}
	return nil, false
}

func addRankSignal(candidates []rrfCandidate, componentIndex int, ascending bool, k, weight float64, tieKey func(int) string) {
	indices := make([]int, 0, len(candidates))
	for i := range candidates {
		if candidates[i].valid[componentIndex] {
			indices = append(indices, i)
		}
	}
	sort.SliceStable(indices, func(i, j int) bool {
		left, right := candidates[indices[i]], candidates[indices[j]]
		lv, rv := left.values[componentIndex], right.values[componentIndex]
		if lv != rv {
			if ascending {
				return lv < rv
			}
			return lv > rv
		}
		return tieKey(indices[i]) < tieKey(indices[j])
	})
	for rank, candidateIndex := range indices {
		candidates[candidateIndex].score += weight / (k + float64(rank+1))
	}
}

// rankMixedRows keeps a candidate per binding, including repeated destinations.
// Numeric graph signals (e.g. a projected path count) rank highest first.
func (db *Database) rankMixedRows(ctx context.Context, src []byte, doc *parser.QueryDoc, ref parser.NodeRef, rows []virtualSQLRow, params *optimizer.ParameterSet, legacy QueryParams) ([]float64, error) {
	fn := doc.FunctionExprs[ref.ID]
	if fn.HasWindow || fn.ArgsCount < 2 {
		return nil, fmt.Errorf("mixed RRF requires at least two signals and no OVER clause")
	}
	args := doc.FunctionArgs[fn.ArgsStart : fn.ArgsStart+fn.ArgsCount]
	candidates := make([]rrfCandidate, len(rows))
	values, valid := make([]float64, len(rows)), make([]bool, len(rows))
	for i := range rows {
		if err := mixedGraphReadFrom(ctx).charge(ctx, len(args)); err != nil {
			return nil, err
		}
		candidates[i] = rrfCandidate{values: values[i : i+1], valid: valid[i : i+1]}
	}
	for _, raw := range args {
		arg, weight, err := optimizer.WeightedSignal(doc, src, raw, params)
		if err != nil {
			return nil, err
		}
		asc := arg.Kind == parser.NodeKindVectorFunc || nodeHasVectorDistanceExpression(doc, arg)
		vector := arg.Kind == parser.NodeKindVectorFunc
		if vector {
			asc = !doc.VectorFuncs[arg.ID].IsMaxSim
		}
		var lexical []parser.NodeRef
		if arg.Kind == parser.NodeKindFunctionExpr {
			f := doc.FunctionExprs[arg.ID]
			if !strings.EqualFold(sourceSpan(src, f.NameStart, f.NameEnd), "FTS_RANK") || f.ArgsCount != 2 {
				return nil, fmt.Errorf("expected FTS_RANK(text, query) in mixed RRF")
			}
			lexical = doc.FunctionArgs[f.ArgsStart : f.ArgsStart+2]
		} else if !vector && !asc && arg.Kind != parser.NodeKindIdentifier {
			return nil, fmt.Errorf("unsupported mixed RRF signal")
		}
		// Mixed queries can bind the search text from the current row.
		var lastQuery string
		var prepared preparedFTSPredicate
		for i, row := range rows {
			c := &candidates[i]
			c.valid[0] = false
			value := func(r parser.NodeRef) (any, error) {
				v, ok, err := db.virtualExprValue(ctx, src, doc, r, row, params, legacy)
				if err != nil {
					return nil, err
				}
				if !ok {
					return nil, fmt.Errorf("unresolved mixed RRF operand")
				}
				return v, nil
			}
			if lexical != nil {
				text, err := value(lexical[0])
				if err != nil {
					return nil, err
				}
				query, err := value(lexical[1])
				if err != nil {
					return nil, err
				}
				if text != nil && query != nil {
					if s := recordMetaToString(query); s != lastQuery {
						lastQuery = s
						prepared = preparePlainRank(s)
					}
					rank := prepared.rankPlain(recordMetaToString(text))
					c.values[0], c.valid[0] = rank, rank > 0
				}
			} else {
				v, err := value(arg)
				if err != nil {
					return nil, err
				}
				if v == nil {
					continue
				}
				score, ok := cypherNumber(v)
				if !ok {
					return nil, fmt.Errorf("mixed RRF expected numeric signal")
				}
				c.values[0], c.valid[0] = score, true
			}
		}
		addRankSignal(candidates, 0, asc, defaultRRFK, weight, func(i int) string { return rows[i].ID })
	}
	scores := make([]float64, len(rows))
	for i := range candidates {
		scores[i] = candidates[i].score
	}
	return scores, nil
}
