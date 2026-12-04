package libravdb

import (
	"context"
	"fmt"

	"github.com/xDarkicex/libravdb/internal/graph"
	"github.com/xDarkicex/libravdb/internal/optimizer"
)

type graphTraversalFilterKey struct{}

func graphTraversalFilter(ctx context.Context) func(collection string, record *Record) bool {
	if ctx == nil {
		return nil
	}
	fn, _ := ctx.Value(graphTraversalFilterKey{}).(func(collection string, record *Record) bool)
	return fn
}

type scopedTemporalGraphNeighbor struct {
	base  temporalGraphNeighbor
	allow func(uint64) bool
}

func (s *scopedTemporalGraphNeighbor) NeighborsAtLSNWithProperties(nodeID uint64, snapshotLSN uint64) ([]graph.EdgeView, error) {
	if s.allow != nil && !s.allow(nodeID) {
		return nil, nil
	}
	views, err := s.base.NeighborsAtLSNWithProperties(nodeID, snapshotLSN)
	if err != nil || s.allow == nil {
		return views, err
	}
	return filterEdgeViewsByTarget(views, s.allow), nil
}

func (s *scopedTemporalGraphNeighbor) InboundNeighborsAtLSNWithProperties(nodeID uint64, snapshotLSN uint64) ([]graph.EdgeView, error) {
	if s.allow != nil && !s.allow(nodeID) {
		return nil, nil
	}
	views, err := s.base.InboundNeighborsAtLSNWithProperties(nodeID, snapshotLSN)
	if err != nil || s.allow == nil {
		return views, err
	}
	return filterEdgeViewsByTarget(views, s.allow), nil
}

type scopedTemporalBFSGraph struct {
	base interface {
		NeighborsAtLSN(uint64, uint64) ([]Edge, error)
		NeighborsAtLSNWithProperties(uint64, uint64) ([]graph.EdgeView, error)
	}
	allow func(uint64) bool
}

func (s *scopedTemporalBFSGraph) NeighborsAtLSN(nodeID uint64, snapshotLSN uint64) ([]Edge, error) {
	if s.allow != nil && !s.allow(nodeID) {
		return nil, nil
	}
	edges, err := s.base.NeighborsAtLSN(nodeID, snapshotLSN)
	if err != nil || s.allow == nil {
		return edges, err
	}
	filtered := make([]Edge, 0, len(edges))
	for _, edge := range edges {
		if s.allow(edge.Target) {
			filtered = append(filtered, edge)
		}
	}
	return filtered, nil
}

func (s *scopedTemporalBFSGraph) NeighborsAtLSNWithProperties(nodeID uint64, snapshotLSN uint64) ([]graph.EdgeView, error) {
	if s.allow != nil && !s.allow(nodeID) {
		return nil, nil
	}
	views, err := s.base.NeighborsAtLSNWithProperties(nodeID, snapshotLSN)
	if err != nil || s.allow == nil {
		return views, err
	}
	return filterEdgeViewsByTarget(views, s.allow), nil
}

func filterEdgeViewsByTarget(views []graph.EdgeView, allow func(uint64) bool) []graph.EdgeView {
	filtered := make([]graph.EdgeView, 0, len(views))
	for _, view := range views {
		if allow(view.Edge.Target) {
			filtered = append(filtered, view)
		}
	}
	return filtered
}

// graphNodeScopePredicate builds a fail-closed, snapshot-backed per-query vertex
// predicate from SessionConfig.GraphTraversalFilter. It evaluates only against
// recordsByID already loaded for snapshotLSN (zero extra DB lookups per hop) and
// returns nil when no filter was configured.
func (e *Executor) graphNodeScopePredicate(ctx context.Context, collectionName string, recordsByID map[string]Record) func(uint64) bool {
	filter := graphTraversalFilter(ctx)
	if filter == nil {
		return nil
	}
	cache := make(map[uint64]bool, len(recordsByID))
	return func(nodeID uint64) bool {
		if allowed, cached := cache[nodeID]; cached {
			return allowed
		}
		allowed := e.evalGraphNodeScope(ctx, collectionName, recordsByID, filter, nodeID)
		cache[nodeID] = allowed
		return allowed
	}
}

func (e *Executor) evalGraphNodeScope(ctx context.Context, collectionName string, recordsByID map[string]Record, filter func(string, *Record) bool, nodeID uint64) bool {
	colName, recordID, err := e.db.ResolveNodeID(ctx, nodeID)
	if err != nil || colName != collectionName {
		return false
	}
	record, ok := recordsByID[recordID]
	if !ok {
		return false
	}
	return filter(colName, &record)
}

func scopeTemporalGraphNeighbor(base temporalGraphNeighbor, allow func(uint64) bool) temporalGraphNeighbor {
	if allow == nil {
		return base
	}
	return &scopedTemporalGraphNeighbor{base: base, allow: allow}
}

func temporalGraphNeighborsAtLSN(g temporalGraphNeighbor, nodeID uint64, direction int8, snapshotLSN uint64) ([]graph.EdgeView, error) {
	if direction > 0 {
		return g.NeighborsAtLSNWithProperties(nodeID, snapshotLSN)
	}
	if direction < 0 {
		return g.InboundNeighborsAtLSNWithProperties(nodeID, snapshotLSN)
	}
	outbound, err := g.NeighborsAtLSNWithProperties(nodeID, snapshotLSN)
	if err != nil {
		return nil, err
	}
	inbound, err := g.InboundNeighborsAtLSNWithProperties(nodeID, snapshotLSN)
	if err != nil {
		return nil, err
	}
	return append(outbound, inbound...), nil
}

func (e *Executor) resolveImplicitGraphJoinCollection(plan *optimizer.PhysicalPlan) error {
	if plan.CollectionName != "" {
		return nil
	}
	col := e.implicitGraphCollection(plan)
	if col == nil {
		return fmt.Errorf("no graph-enabled collection found for implicit MATCH source")
	}
	plan.CollectionName = col.name
	for i := range plan.GraphJoins {
		plan.GraphJoins[i].LeftCollection = col.name
	}
	return nil
}

func (e *Executor) loadSnapshotRecords(ctx context.Context, col *Collection, snapshotLSN uint64) ([]Record, map[string]Record, error) {
	records := make([]Record, 0)
	if err := col.ListVisibleAtLSN(ctx, snapshotLSN, func(record *Record) bool {
		if record != nil {
			records = append(records, *record)
		}
		return ctx.Err() == nil
	}); err != nil {
		return nil, nil, err
	}
	trackSQLRowsExamined(ctx, len(records))
	recordsByID := make(map[string]Record, len(records))
	for _, record := range records {
		recordsByID[record.ID] = record
	}
	return records, recordsByID, nil
}

// executePathGraphJoinAtLSN executes temporal path-projected and shortestPath
// graph joins against SnapshotLSN, preserving full GraphPath projection metadata
// and optional per-node traversal scoping.
func (e *Executor) executePathGraphJoinAtLSN(ctx context.Context, plan *optimizer.PhysicalPlan) (*SearchResults, error) {
	if len(plan.GraphJoins) != 1 {
		return nil, fmt.Errorf("temporal path projections require one JOIN MATCH path")
	}
	if err := e.resolveImplicitGraphJoinCollection(plan); err != nil {
		return nil, err
	}
	leftCol, g, temporalGraph, err := e.openTemporalGraph(plan.CollectionName)
	if err != nil {
		return nil, err
	}
	records, recordsByID, err := e.loadSnapshotRecords(ctx, leftCol, plan.SnapshotLSN)
	if err != nil {
		return nil, err
	}
	allowNode := e.graphNodeScopePredicate(ctx, plan.CollectionName, recordsByID)
	scopedGraph := scopeTemporalGraphNeighbor(temporalGraph, allowNode)
	results, err := e.collectPathGraphJoinRowsAtLSN(ctx, plan, g, scopedGraph, records, recordsByID, allowNode)
	if err != nil {
		return nil, err
	}
	return e.finalizeGraphJoinResults(plan, results), nil
}

func (e *Executor) openTemporalGraph(collectionName string) (*Collection, Graph, temporalGraphNeighbor, error) {
	leftCol, err := e.db.GetCollection(collectionName)
	if err != nil {
		return nil, nil, nil, err
	}
	g := leftCol.GetGraph()
	if g == nil {
		return nil, nil, nil, fmt.Errorf("JOIN MATCH left collection %q has no graph", collectionName)
	}
	temporalGraph, ok := g.(temporalGraphNeighbor)
	if !ok {
		return nil, nil, nil, fmt.Errorf("collection %q graph does not support temporal traversal", collectionName)
	}
	return leftCol, g, temporalGraph, nil
}

func (e *Executor) collectPathGraphJoinRowsAtLSN(
	ctx context.Context,
	plan *optimizer.PhysicalPlan,
	g Graph,
	temporalGraph temporalGraphNeighbor,
	records []Record,
	recordsByID map[string]Record,
	allowNode func(uint64) bool,
) ([]*SearchResult, error) {
	join := plan.GraphJoins[0]
	edges := buildGraphEdgePlans(join.GraphEdges)
	allowedLabels := graphJoinTerminalLabelSet(g, join)
	sourcePredicates := graphJoinSourcePredicates(plan.Predicates, join, plan.CollectionName)
	terminalPredicates := graphJoinTerminalPredicates(plan.Predicates, join)
	hasPathProj := graphPlanHasPathProjection(plan)
	results := make([]*SearchResult, 0)
	for _, source := range records {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if len(sourcePredicates) > 0 && !recordMatchesPredicatesTracked(ctx, source, sourcePredicates) {
			continue
		}
		rows, err := e.expandPathSourceAtLSN(ctx, plan, join, g, temporalGraph, source, edges, allowedLabels, terminalPredicates, recordsByID, allowNode, hasPathProj)
		if err != nil {
			return nil, err
		}
		results = append(results, rows...)
	}
	return results, nil
}

func buildGraphEdgePlans(graphEdges []optimizer.GraphEdgePlan) []EdgePlan {
	edges := make([]EdgePlan, len(graphEdges))
	for i, edge := range graphEdges {
		edges[i] = graphEdgePlanForTraversal(edge)
	}
	return edges
}

func (e *Executor) expandPathSourceAtLSN(
	ctx context.Context,
	plan *optimizer.PhysicalPlan,
	join optimizer.GraphJoinPlan,
	g Graph,
	temporalGraph temporalGraphNeighbor,
	source Record,
	edges []EdgePlan,
	allowedLabels map[uint64]struct{},
	terminalPredicates []optimizer.RelationalPredicate,
	recordsByID map[string]Record,
	allowNode func(uint64) bool,
	hasPathProj bool,
) ([]*SearchResult, error) {
	sourceNode, lookupErr := e.db.GetNodeID(ctx, plan.CollectionName, source.ID)
	if lookupErr != nil {
		return leftJoinPathFallback(plan, join, source), nil
	}
	if allowNode != nil && !allowNode(sourceNode) {
		return nil, nil
	}
	if len(join.SeedLabels) > 0 && !graphLabelsMatch(g, sourceNode, join.SeedLabels) {
		return nil, nil
	}
	states, err := collectGraphJoinPaths(sourceNode, edges, join.MaxHops, func(nodeID uint64, direction int8) ([]graph.EdgeView, error) {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		trackSQLGraphExpansion(ctx, 1)
		return temporalGraphNeighborsAtLSN(temporalGraph, nodeID, direction, plan.SnapshotLSN)
	})
	if err != nil {
		return nil, err
	}
	return e.projectPathStatesAtLSN(ctx, plan, join, source, states, allowedLabels, terminalPredicates, recordsByID, hasPathProj)
}

func leftJoinPathFallback(plan *optimizer.PhysicalPlan, join optimizer.GraphJoinPlan, source Record) []*SearchResult {
	if join.JoinType != 1 {
		return nil
	}
	resultID := source.ID + "|"
	metadata := graphJoinProjectionMetadata(source, nil, resultID, join, plan)
	applyGraphPathProjectionMetadata(metadata, plan.GraphProjections, nil)
	return []*SearchResult{{ID: resultID, Score: 1, Metadata: metadata}}
}

func (e *Executor) projectPathStatesAtLSN(
	ctx context.Context,
	plan *optimizer.PhysicalPlan,
	join optimizer.GraphJoinPlan,
	source Record,
	states map[uint64]graphPathTraversalState,
	allowedLabels map[uint64]struct{},
	terminalPredicates []optimizer.RelationalPredicate,
	recordsByID map[string]Record,
	hasPathProj bool,
) ([]*SearchResult, error) {
	results := make([]*SearchResult, 0, len(states))
	for terminalNode, state := range states {
		row, ok, err := e.buildPathRowAtLSN(ctx, plan, join, source, terminalNode, state, allowedLabels, terminalPredicates, recordsByID, hasPathProj)
		if err != nil {
			return nil, err
		}
		if ok {
			results = append(results, row)
		}
	}
	if len(results) == 0 {
		return leftJoinPathFallback(plan, join, source), nil
	}
	return results, nil
}

func (e *Executor) buildPathRowAtLSN(
	ctx context.Context,
	plan *optimizer.PhysicalPlan,
	join optimizer.GraphJoinPlan,
	source Record,
	terminalNode uint64,
	state graphPathTraversalState,
	allowedLabels map[uint64]struct{},
	terminalPredicates []optimizer.RelationalPredicate,
	recordsByID map[string]Record,
	hasPathProj bool,
) (*SearchResult, bool, error) {
	terminal, ok := e.resolvePathTerminalAtLSN(ctx, plan, join, source, terminalNode, allowedLabels, terminalPredicates, recordsByID)
	if !ok {
		return nil, false, nil
	}
	return e.materializePathRowAtLSN(ctx, plan, join, source, terminal, state, hasPathProj)
}

func (e *Executor) resolvePathTerminalAtLSN(
	ctx context.Context,
	plan *optimizer.PhysicalPlan,
	join optimizer.GraphJoinPlan,
	source Record,
	terminalNode uint64,
	allowedLabels map[uint64]struct{},
	terminalPredicates []optimizer.RelationalPredicate,
	recordsByID map[string]Record,
) (Record, bool) {
	collection, terminalID, resolveErr := e.db.ResolveNodeID(ctx, terminalNode)
	if resolveErr != nil || collection != plan.CollectionName {
		return Record{}, false
	}
	terminal, ok := recordsByID[terminalID]
	if !ok || !hasGraphLabel(allowedLabels, terminalNode) {
		return Record{}, false
	}
	if len(terminalPredicates) > 0 && !recordMatchesPredicatesTracked(ctx, terminal, terminalPredicates) {
		return Record{}, false
	}
	aliases := map[string]Record{join.LeftAlias: source, join.TerminalAlias: terminal}
	if len(plan.PredicateAlternatives) > 0 && !graphJoinMatchesAlternativesTracked(ctx, plan, aliases, join.LeftAlias) {
		return Record{}, false
	}
	return terminal, true
}

func (e *Executor) materializePathRowAtLSN(
	ctx context.Context,
	plan *optimizer.PhysicalPlan,
	join optimizer.GraphJoinPlan,
	source Record,
	terminal Record,
	state graphPathTraversalState,
	hasPathProj bool,
) (*SearchResult, bool, error) {
	resultID := source.ID + "|" + terminal.ID
	metadata := graphJoinProjectionMetadata(source, &terminal, resultID, join, plan)
	var lastEdge *graph.Edge
	if len(state.edges) > 0 {
		last := state.edges[len(state.edges)-1].Edge
		lastEdge = &last
	}
	applyGraphProjectionMetadata(metadata, plan.GraphProjections, &source, &terminal, lastEdge, "")
	if hasPathProj {
		publicPath, err := graphPathToPublic(ctx, e.db, state)
		if err != nil {
			return nil, false, err
		}
		applyGraphPathProjectionMetadata(metadata, plan.GraphProjections, &publicPath)
	}
	return &SearchResult{ID: resultID, Score: 1, Metadata: metadata}, true, nil
}

func (e *Executor) finalizeGraphJoinResults(plan *optimizer.PhysicalPlan, results []*SearchResult) *SearchResults {
	out := &SearchResults{Results: results, Total: len(results), Columns: plan.Projections, ColumnTypes: graphProjectionColumnTypes(plan)}
	if plan.Distinct {
		out.Results = distinctSearchResults(out.Results, plan.Projections)
	}
	if plan.OrderBy != "" {
		e.applyOrderBy(out, plan)
	}
	if plan.Offset > 0 {
		if plan.Offset >= len(out.Results) {
			out.Results = nil
		} else {
			out.Results = out.Results[plan.Offset:]
		}
	}
	if plan.Limit > 0 && len(out.Results) > plan.Limit {
		out.Results = out.Results[:plan.Limit]
	}
	out.Total = len(out.Results)
	return out
}
