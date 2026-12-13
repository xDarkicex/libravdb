package libravdb

import (
	"context"
	"errors"
	"fmt"
	"strings"

	apexjson "github.com/xDarkicex/apexJSON/v2"
	"github.com/xDarkicex/lexer"
	"github.com/xDarkicex/lexer/parser"
	"github.com/xDarkicex/libravdb/internal/catalog"
	"github.com/xDarkicex/libravdb/internal/graph"
	"github.com/xDarkicex/libravdb/internal/optimizer"
	"github.com/xDarkicex/libravdb/internal/util"
)

// mergeVertexState is the query-local identity and mutation image for one
// vertex in a MERGE pattern. The record transaction receives the final image;
// graph endpoints are resolved through EpochTx so new vertices and edges share
// one atomic record/graph commit.
type mergeVertexState struct {
	alias      string
	label      string
	collection string
	id         string
	metadata   map[string]interface{}
	// vector is the collection's physical vector value. SQL VECTOR columns
	// have a logical catalog name, but are persisted through the same vector
	// argument used by INSERT/UPDATE rather than as generic metadata.
	vector    []float32
	vectorSet bool
	mustExist bool
	created   bool
	version   uint64
	changed   bool
	delta     map[string]interface{}
}

type mergePrefixBinding struct {
	collection *Collection
	record     Record
}

type mergeEdgeState struct {
	alias      string
	collection string
	from       uint64
	target     uint64
	kind       uint8
	weight     float32
	properties map[string]interface{}
	existed    bool
	changed    bool
}

func (db *Database) executeSQLMerge(ctx context.Context, src []byte, doc *parser.QueryDoc, params *optimizer.ParameterSet, legacy QueryParams) (*SearchResults, error) {
	if len(doc.MergeStmts) != 1 {
		return nil, fmt.Errorf("MERGE currently requires exactly one graph pattern")
	}
	if ctx == nil {
		ctx = context.Background()
	}
	run := db.executeMergeInEpoch
	if grouped, ok := any(doc).(interface{ HasGroupedMergeMatchPrefix() bool }); ok && grouped.HasGroupedMergeMatchPrefix() {
		if db.config.cypherMultiPathWork <= 0 {
			return nil, catalog.ErrMultiPathSourceUnsupported
		}
		run = db.executeGroupedMergeInEpoch
	}
	if epoch := epochFromContext(ctx); epoch != nil {
		return run(ctx, src, doc, &doc.MergeStmts[0], epoch, params, legacy)
	}
	epoch, err := db.BeginEpochTx(ctx)
	if err != nil {
		return nil, fmt.Errorf("MERGE begin transaction: %w", err)
	}
	mergeCtx := epoch.Context(ctx)
	result, err := run(mergeCtx, src, doc, &doc.MergeStmts[0], epoch, params, legacy)
	if err != nil {
		_ = epoch.Rollback(ctx)
		return nil, err
	}
	if err := epoch.Commit(ctx); err != nil {
		return nil, fmt.Errorf("MERGE commit: %w", err)
	}
	return result, nil
}

func (db *Database) executeGroupedMergeInEpoch(ctx context.Context, src []byte, doc *parser.QueryDoc, stmt *parser.MergeStmt, epoch *EpochTx, params *optimizer.ParameterSet, legacy QueryParams) (_ *SearchResults, err error) {
	if _, pinned := querySnapshotLSN(ctx); pinned {
		return nil, catalog.ErrMultiPathSourceUnsupported
	}
	q := cypherMultiPathQuery{
		db: db, ctx: ctx, src: src, doc: doc, params: params, legacy: legacy, work: db.config.cypherMultiPathWork,
		binding: cypherMatchBinding{nodes: make(map[string]uint64), vertices: make(map[string]Record), edges: make(map[string]cypherEdgeBinding)},
	}
	collection, err := q.planMerge(stmt)
	if err != nil {
		return nil, err
	}
	var prefixes []cypherMatchBinding
	q.onBinding = func(binding cypherMatchBinding) error {
		prefixes = append(prefixes, cloneCypherBinding(binding))
		return nil
	}
	if collection != nil {
		if err := q.prepareGraph(collection, epoch); err != nil {
			return nil, err
		}
	}
	q.enableCypherValues()
	if err := q.runPipeline(); err != nil {
		return nil, err
	}
	if len(prefixes) == 0 {
		return &SearchResults{}, nil
	}

	// All prefix matches are buffered before the savepoint and any writes.
	return withCypherWriteSavepoint(epoch, func() (*SearchResults, error) {
		result := &SearchResults{}
		for _, binding := range prefixes {
			if err := q.charge(); err != nil {
				return nil, err
			}
			prefix := make(map[string]mergePrefixBinding, len(binding.vertices))
			for alias, record := range binding.vertices {
				owner, err := db.GetCollection(q.graphOwnerName(binding.nodes[alias]))
				if err != nil {
					return nil, err
				}
				prefix[alias] = mergePrefixBinding{collection: owner, record: record}
			}
			out, err := db.mergeWithPrefixBindings(q.ctx, src, doc, stmt, epoch, params, legacy, prefix, &binding)
			if err != nil {
				return nil, err
			}
			result.Columns, result.ColumnTypes = out.Columns, out.ColumnTypes
			result.Results = append(result.Results, out.Results...)
		}
		result.Total = len(result.Results)
		return result, nil
	})
}

func (q *cypherMultiPathQuery) planMerge(stmt *parser.MergeStmt) (*Collection, error) {
	db, doc, src := q.db, q.doc, q.src
	var optional []bool
	if source, ok := any(doc).(interface {
		CypherMergePrefix(int32) (parser.NodeRef, []bool)
	}); ok {
		pipeline, flags := source.CypherMergePrefix(stmt.ID)
		optional = flags
		if pipeline.Kind == parser.NodeKindSelectStmt {
			q.stmt = &doc.SelectStmts[pipeline.ID]
			return q.plan()
		}
	}
	builder := q.planBuilder()
	var wheres []parser.NodeRef
	if source, ok := any(doc).(interface{ MultiPathMergeMatchWheres(int32) []parser.NodeRef }); ok {
		wheres = source.MultiPathMergeMatchWheres(stmt.ID)
	}
	if wheres == nil {
		wheres = make([]parser.NodeRef, len(stmt.PrefixClauseEnds))
	}
	if err := builder.addClauses(stmt.PrefixMatchPaths, stmt.PrefixClauseEnds, wheres, optional); err != nil {
		return nil, err
	}
	collection, err := db.cypherMatchCollectionForElements(doc, src, builder.vertices, builder.edges, builder.keys)
	if err != nil {
		return nil, err
	}
	q.stages = builder.stages
	return collection, nil
}

// resolveMergePrefixBindings resolves disconnected MATCH clauses that
// precede a MERGE. These bindings are intentionally read-only: a missing
// endpoint produces an empty result and never causes MERGE to create it.
func (db *Database) resolveMergePrefixBindings(ctx context.Context, src []byte, doc *parser.QueryDoc, paths []parser.NodeRef, epoch *EpochTx, params *optimizer.ParameterSet, legacy QueryParams) (map[string]mergePrefixBinding, bool, error) {
	bindings := make(map[string]mergePrefixBinding, len(paths))
	for _, pathRef := range paths {
		if pathRef.Kind != parser.NodeKindMatchPath || pathRef.ID < 0 || int(pathRef.ID) >= len(doc.MatchPaths) {
			return nil, false, fmt.Errorf("MATCH before MERGE requires a valid graph pattern")
		}
		path := &doc.MatchPaths[pathRef.ID]
		vertices, edges := mergePathElements(doc, path)
		if len(vertices) != 1 || len(edges) != 0 {
			return nil, false, fmt.Errorf("MATCH before MERGE currently supports one vertex per disconnected pattern")
		}
		vertex := &doc.Vertexes[vertices[0].ID]
		alias := sourceSpan(src, vertex.Alias, vertex.AliasEnd)
		if alias == "" {
			return nil, false, fmt.Errorf("MATCH before MERGE vertices must have aliases")
		}
		properties, err := db.mergePropertyMap(ctx, src, doc, vertex.Predicate, params, legacy)
		if err != nil {
			return nil, false, fmt.Errorf("MATCH before MERGE vertex %s: %w", alias, err)
		}
		label := sourceSpan(src, vertex.LabelStart, vertex.LabelEnd)
		collection, err := db.mergeCollectionForVertex(label, mergePropertyKeys(properties))
		if err != nil {
			return nil, false, err
		}
		records, err := epoch.ListRecords(ctx, collection.name)
		if err != nil {
			return nil, false, fmt.Errorf("MATCH before MERGE read %s: %w", collection.name, err)
		}
		var found *Record
		for i := range records {
			if mergeRecordMatches(&records[i], properties) {
				found = &records[i]
				break
			}
		}
		if found == nil {
			return nil, false, nil
		}
		key := strings.ToLower(alias)
		if existing, ok := bindings[key]; ok && (existing.collection.name != collection.name || existing.record.ID != found.ID) {
			return nil, false, fmt.Errorf("MATCH before MERGE alias %q has conflicting bindings", alias)
		}
		bindings[key] = mergePrefixBinding{collection: collection, record: *found}
	}
	return bindings, true, nil
}

func (db *Database) executeMergeInEpoch(ctx context.Context, src []byte, doc *parser.QueryDoc, stmt *parser.MergeStmt, epoch *EpochTx, params *optimizer.ParameterSet, legacy QueryParams) (*SearchResults, error) {
	if stmt == nil {
		return nil, fmt.Errorf("MERGE requires a valid graph pattern")
	}
	prefixBindings, matched, err := db.resolveMergePrefixBindings(ctx, src, doc, stmt.PrefixMatchPaths, epoch, params, legacy)
	if err != nil {
		return nil, err
	}
	if !matched {
		return &SearchResults{}, nil
	}
	return db.mergeWithPrefixBindings(ctx, src, doc, stmt, epoch, params, legacy, prefixBindings, nil)
}

func (db *Database) mergeWithPrefixBindings(ctx context.Context, src []byte, doc *parser.QueryDoc, stmt *parser.MergeStmt, epoch *EpochTx, params *optimizer.ParameterSet, legacy QueryParams, prefixBindings map[string]mergePrefixBinding, grouped *cypherMatchBinding) (*SearchResults, error) {
	if stmt == nil || stmt.MatchPath.Kind != parser.NodeKindMatchPath || stmt.MatchPath.ID < 0 || int(stmt.MatchPath.ID) >= len(doc.MatchPaths) {
		return nil, fmt.Errorf("MERGE requires a valid graph pattern")
	}
	path := &doc.MatchPaths[stmt.MatchPath.ID]
	vertices, edges := mergePathElements(doc, path)
	if len(vertices) == 0 || len(edges) != len(vertices)-1 {
		return nil, fmt.Errorf("MERGE requires a connected graph pattern")
	}

	var prefixRow virtualSQLRow
	if grouped != nil {
		prefixRow = db.cypherBindingRow(*grouped, "")
	}

	var err error
	recordsByCollection := make(map[string][]Record)
	loadRecords := func(collection *Collection) ([]Record, error) {
		if records, ok := recordsByCollection[collection.name]; ok {
			return records, nil
		}
		var charge func() error
		if query := groupedCypherQuery(ctx); query != nil {
			charge = query.charge
		}
		records, loadErr := epoch.listRecords(ctx, collection.name, charge)
		if loadErr != nil {
			return nil, fmt.Errorf("MERGE read %s: %w", collection.name, loadErr)
		}
		recordsByCollection[collection.name] = records
		return records, nil
	}
	states := make([]*mergeVertexState, len(vertices))
	byID := make(map[string]*mergeVertexState, len(vertices))
	byAlias := make(map[string]*mergeVertexState, len(vertices))
	for i, ref := range vertices {
		vertex := &doc.Vertexes[ref.ID]
		alias := sourceSpan(src, vertex.Alias, vertex.AliasEnd)
		if alias == "" {
			return nil, fmt.Errorf("MERGE vertices must have aliases")
		}
		properties, err := db.mergePropertyMapInRow(ctx, src, doc, vertex.Predicate, prefixRow, params, legacy)
		if err != nil {
			return nil, fmt.Errorf("MERGE vertex %s: %w", alias, err)
		}
		aliasKey := strings.ToLower(alias)
		if grouped != nil {
			if value, found := lookupVirtualMapValue(grouped.base.Values, aliasKey); found && value == nil {
				return nil, fmt.Errorf("MERGE cannot use null binding %q as a node", alias)
			}
		}
		prefix, prefixBound := prefixBindings[aliasKey]
		var collection *Collection
		var found *Record
		mustExist := false
		identity, hasIdentity := mergeIdentity(properties)
		if prefixBound {
			collection = prefix.collection
			foundRecord := prefix.record
			if grouped != nil {
				recordTx, readErr := epoch.RecordTx()
				if readErr != nil {
					return nil, readErr
				}
				foundRecord, readErr = recordTx.(*transaction).currentRecord(ctx, collection.name, prefix.record.ID)
				if readErr != nil {
					return nil, readErr
				}
			}
			found = &foundRecord
			identity = found.ID
			hasIdentity = true
			mustExist = true
			if len(properties) > 0 && !mergeRecordMatches(found, properties) {
				return nil, fmt.Errorf("MERGE vertex %s does not match its preceding MATCH binding", alias)
			}
		} else {
			label := sourceSpan(src, vertex.LabelStart, vertex.LabelEnd)
			collection, err = db.mergeCollectionForVertex(label, mergePropertyKeys(properties))
			if err != nil {
				return nil, fmt.Errorf("MERGE vertex %s: %w", alias, err)
			}
		}
		if !hasIdentity {
			return nil, fmt.Errorf("MERGE vertex %s requires an id or uuid property, or a preceding MATCH binding", alias)
		}
		stateKey := strings.ToLower(collection.name) + "\x00" + identity

		if existing := byID[stateKey]; existing != nil {
			states[i] = existing
			byAlias[aliasKey] = existing
			continue
		}
		if found == nil && grouped != nil && properties["id"] != nil {
			readTx, readErr := epoch.RecordTx()
			if readErr != nil {
				return nil, readErr
			}
			record, readErr := readTx.(*transaction).currentRecord(ctx, collection.name, identity)
			switch {
			case readErr == nil:
				found = &record
			case !errors.Is(readErr, ErrRecordNotFound):
				return nil, readErr
			}
		}
		if found == nil && (grouped == nil || properties["id"] == nil) {
			records, loadErr := loadRecords(collection)
			if loadErr != nil {
				return nil, loadErr
			}
			for j := range records {
				if mergeRecordMatches(&records[j], properties) {
					found = &records[j]
					break
				}
			}
		}
		state := &mergeVertexState{
			alias:      alias,
			label:      sourceSpan(src, vertex.LabelStart, vertex.LabelEnd),
			collection: collection.name,
			id:         identity,
			metadata:   make(map[string]interface{}, len(properties)),
			mustExist:  mustExist,
			delta:      make(map[string]interface{}),
		}
		if found != nil {
			state.id = found.ID
			state.version = found.Version
			state.metadata = cloneMetadata(found.Metadata)
			state.vector = cloneVector(found.Vector)
			if state.metadata == nil {
				state.metadata = make(map[string]interface{})
			}
			for key, value := range properties {
				if key != "id" && !sqlValueEqual(state.metadata[key], value) {
					return nil, fmt.Errorf("MERGE identity mismatch for existing record %q", found.ID)
				}
			}
		} else {
			state.created = true
			for key, value := range properties {
				if key != "id" {
					state.metadata[key] = value
				}
			}
		}
		states[i] = state
		byID[stateKey] = state
		byAlias[aliasKey] = state
	}

	patternCreated := false
	if grouped != nil {
		patternCreated, err = db.groupedMergeCreatesPattern(ctx, src, doc, epoch, states, edges)
		if err != nil {
			return nil, err
		}
	}
	onCreateStart, onCreateCount := stmt.OnCreateStart, stmt.OnCreateCount
	onMatchStart, onMatchCount := stmt.OnMatchStart, stmt.OnMatchCount
	if grouped != nil {
		// Cypher conditions apply to the whole MERGE pattern, including
		// already bound vertices when a relationship is newly created.
		if patternCreated {
			onMatchCount = 0
		} else {
			onCreateCount = 0
		}
		for alias, prefix := range prefixBindings {
			if byAlias[alias] != nil {
				continue
			}
			key := strings.ToLower(prefix.collection.name) + "\x00" + prefix.record.ID
			if byID[key] == nil {
				recordTx, readErr := epoch.RecordTx()
				if readErr != nil {
					return nil, readErr
				}
				record, readErr := recordTx.(*transaction).currentRecord(ctx, prefix.collection.name, prefix.record.ID)
				if readErr != nil {
					return nil, readErr
				}
				byID[key] = &mergeVertexState{alias: alias, id: record.ID, collection: prefix.collection.name, metadata: cloneMetadata(record.Metadata), version: record.Version, delta: make(map[string]interface{})}
				if byID[key].metadata == nil {
					byID[key].metadata = make(map[string]interface{})
				}
			}
			byAlias[alias] = byID[key]
		}
	}
	groupedRow := func(edges map[string]*mergeEdgeState) virtualSQLRow {
		row := prefixRow
		row.Scopes = make([]virtualSQLScope, 0, len(byAlias)+len(edges)+len(prefixRow.Scopes))
		for alias, state := range byAlias {
			scope := mergeStateRow(state).Scopes[0]
			scope.Alias = alias
			row.Scopes = append(row.Scopes, scope)
		}
		for alias, edge := range edges {
			scope := mergeEdgeStateRow(edge).Scopes[0]
			scope.Alias = alias
			row.Scopes = append(row.Scopes, scope)
		}
		row.Scopes = append(row.Scopes, prefixRow.Scopes...)
		return row
	}

	edgeAliases := make(map[string]struct{}, len(edges))
	for _, edgeRef := range edges {
		alias := sourceSpan(src, doc.Edges[edgeRef.ID].Alias, doc.Edges[edgeRef.ID].AliasEnd)
		if alias != "" {
			edgeAliases[strings.ToLower(alias)] = struct{}{}
		}
	}
	if grouped != nil {
		for alias := range grouped.edges {
			edgeAliases[alias] = struct{}{}
		}
	}
	applyVertexAssignments := func(start, count int32, createdOnly, matchedOnly bool) error {
		for i := int32(0); i < count; i++ {
			assignment := doc.MergeAssignments[start+i]
			if assignment.Column.Kind != parser.NodeKindIdentifier || assignment.Column.ID < 0 || int(assignment.Column.ID) >= len(doc.Identifiers) {
				return fmt.Errorf("MERGE assignment target is not an identifier")
			}
			column := &doc.Identifiers[assignment.Column.ID]
			field := sourceSpan(src, column.Start, column.End)
			alias := sourceSpan(src, column.QualStart, column.QualEnd)
			if _, isEdge := edgeAliases[strings.ToLower(alias)]; isEdge {
				continue
			}
			target := byAlias[strings.ToLower(alias)]
			if target == nil {
				return fmt.Errorf("MERGE assignment references unknown vertex alias %q", alias)
			}
			if (createdOnly && !target.created) || (matchedOnly && target.created) {
				continue
			}
			if strings.EqualFold(field, "id") {
				return fmt.Errorf("MERGE cannot update the graph record id")
			}
			row := mergeStateRow(target)
			if grouped != nil {
				row = groupedRow(nil)
			}
			value, ok, err := db.virtualExprValue(ctx, src, doc, assignment.Value, row, params, legacy)
			if err != nil {
				return fmt.Errorf("MERGE assignment %s.%s: %w", alias, field, err)
			}
			if !ok {
				return fmt.Errorf("MERGE assignment %s.%s could not be evaluated", alias, field)
			}
			value = materializeSQLJSONValue(value)
			targetCollection, collectionErr := db.GetCollection(target.collection)
			if collectionErr != nil {
				return fmt.Errorf("MERGE assignment %s.%s: %w", alias, field, collectionErr)
			}
			if db.mergeUsesVectorColumn(targetCollection, field) {
				vector, vectorErr := mergeVectorAssignment(value, targetCollection.Dimension())
				if vectorErr != nil {
					return fmt.Errorf("MERGE commit: column %s is VECTOR(%d): %w", field, targetCollection.Dimension(), vectorErr)
				}
				target.vector = vector
				target.vectorSet = true
				target.changed = true
				continue
			}
			target.metadata[field] = value
			target.delta[field] = value
			target.changed = true
		}
		return nil
	}
	if grouped == nil {
		if err := applyVertexAssignments(stmt.UniversalSetStart, stmt.UniversalSetCount, false, false); err != nil {
			return nil, err
		}
	}
	if err := applyVertexAssignments(onCreateStart, onCreateCount, grouped == nil, false); err != nil {
		return nil, err
	}
	if err := applyVertexAssignments(onMatchStart, onMatchCount, false, grouped == nil); err != nil {
		return nil, err
	}
	if grouped != nil {
		if err := applyVertexAssignments(stmt.UniversalSetStart, stmt.UniversalSetCount, false, false); err != nil {
			return nil, err
		}
	}

	persist := states
	if grouped != nil {
		persist = append([]*mergeVertexState(nil), states...)
		for _, state := range byAlias {
			persist = append(persist, state)
		}
	}
	for _, state := range uniqueMergeStates(persist) {
		stateCollection, collectionErr := db.GetCollection(state.collection)
		if collectionErr != nil {
			return nil, fmt.Errorf("MERGE resolve collection %s: %w", state.collection, collectionErr)
		}
		if state.created {
			vector := mergeZeroVector(stateCollection.Dimension())
			if state.vectorSet {
				vector = state.vector
			}
			if err := epoch.Insert(ctx, state.collection, state.id, vector, state.metadata); err != nil {
				return nil, fmt.Errorf("MERGE create vertex %s: %w", state.id, err)
			}
		} else if state.changed {
			var vector []float32
			if state.vectorSet {
				vector = state.vector
			}
			var err error
			if grouped != nil && state.version != 0 {
				err = epoch.UpdateIfVersion(ctx, state.collection, state.id, vector, state.delta, state.version)
			} else {
				err = epoch.Update(ctx, state.collection, state.id, vector, state.delta)
			}
			if err != nil {
				return nil, fmt.Errorf("MERGE update vertex %s: %w", state.id, err)
			}
		}
		if state.label != "" {
			if err := epoch.RegisterVertexLabel(state.collection, state.id, state.label); err != nil {
				return nil, err
			}
		}
	}

	edgeStates := make([]*mergeEdgeState, 0, len(edges))
	for i, edgeRef := range edges {
		edge := &doc.Edges[edgeRef.ID]
		if grouped != nil {
			alias := sourceSpan(src, edge.Alias, edge.AliasEnd)
			if value, found := lookupVirtualMapValue(grouped.base.Values, alias); found && value == nil {
				return nil, fmt.Errorf("MERGE cannot use null binding %q as a relationship", alias)
			}
		}
		kind := uint8(0)
		if edge.TypeStart < edge.TypeEnd {
			kind = ResolveEdgeKind(sourceSpan(src, edge.TypeStart, edge.TypeEnd))
		}
		if kind == 0 {
			return nil, fmt.Errorf("MERGE edge requires a registered edge type")
		}
		sourceState, targetState := states[i], states[i+1]
		if edge.Direction < 0 {
			sourceState, targetState = targetState, sourceState
		}
		from, err := epoch.LookupNodeID(ctx, sourceState.collection, sourceState.id)
		if err != nil {
			return nil, err
		}
		to, err := epoch.LookupNodeID(ctx, targetState.collection, targetState.id)
		if err != nil {
			return nil, err
		}
		if grouped != nil {
			if err := epoch.expectCypherRelationship(sourceState.collection, from, to, kind); err != nil {
				return nil, err
			}
		}
		row := virtualSQLRow{}
		if grouped != nil {
			row = groupedRow(nil)
		}
		properties, weight, err := db.mergeEdgePropertiesInRow(ctx, src, doc, edge.Predicate, row, params, legacy)
		if err != nil {
			return nil, fmt.Errorf("MERGE edge: %w", err)
		}
		gtx, err := epoch.GraphTxn(sourceState.collection)
		if err != nil {
			return nil, fmt.Errorf("MERGE graph transaction: %w", err)
		}
		existing, err := gtx.NeighborsOverlayWithProperties(from)
		if err != nil {
			return nil, fmt.Errorf("MERGE inspect edge: %w", err)
		}
		state := &mergeEdgeState{
			alias: sourceSpan(src, edge.Alias, edge.AliasEnd), collection: sourceState.collection,
			from: from, target: to, kind: kind, weight: weight, properties: properties,
		}
		for _, candidate := range existing {
			if candidate.Edge.Target == to && candidate.Edge.GetKind() == kind {
				state.existed = true
				state.weight = candidate.Edge.Weight
				if raw, jsonErr := graph.EdgePropertyJSON(candidate.Properties); jsonErr == nil && len(raw) > 0 {
					var current map[string]interface{}
					if decodeErr := apexjson.Unmarshal(raw, &current); decodeErr == nil && current != nil {
						state.properties = current
					}
				}
				if grouped != nil {
					for field, value := range properties {
						if !sqlValueEqual(state.properties[field], value) {
							return nil, fmt.Errorf("MERGE relationship properties conflict for %s", state.alias)
						}
					}
				}
				break
			}
		}
		edgeStates = append(edgeStates, state)
	}
	edgesByAlias := make(map[string]*mergeEdgeState, len(edgeStates))
	for _, state := range edgeStates {
		if state.alias != "" {
			edgesByAlias[strings.ToLower(state.alias)] = state
		}
	}
	if grouped != nil {
		for alias, edge := range grouped.edges {
			owner := groupedCypherQuery(ctx).graphOwnerName(edge.from)
			if state := edgesByAlias[alias]; state != nil {
				if state.from != edge.from || state.target != edge.target || state.kind != edge.kind {
					return nil, fmt.Errorf("MERGE relationship %q does not match its preceding MATCH binding", alias)
				}
				continue
			}
			state := &mergeEdgeState{alias: alias, collection: owner, from: edge.from, target: edge.target,
				kind: edge.kind, weight: edge.weight, properties: cloneMetadata(edge.properties), existed: true}
			edgesByAlias[alias] = state
			edgeStates = append(edgeStates, state)
		}
	}
	applyEdgeAssignments := func(start, count int32, createdOnly, matchedOnly bool) error {
		for i := int32(0); i < count; i++ {
			assignment := doc.MergeAssignments[start+i]
			if assignment.Column.Kind != parser.NodeKindIdentifier || assignment.Column.ID < 0 || int(assignment.Column.ID) >= len(doc.Identifiers) {
				return fmt.Errorf("MERGE edge assignment target is not an identifier")
			}
			column := &doc.Identifiers[assignment.Column.ID]
			alias := sourceSpan(src, column.QualStart, column.QualEnd)
			state := edgesByAlias[strings.ToLower(alias)]
			if state == nil {
				continue
			}
			if (createdOnly && state.existed) || (matchedOnly && !state.existed) {
				continue
			}
			field := sourceSpan(src, column.Start, column.End)
			row := mergeEdgeStateRow(state)
			if grouped != nil {
				row = groupedRow(edgesByAlias)
			}
			value, ok, err := db.virtualExprValue(ctx, src, doc, assignment.Value, row, params, legacy)
			if err != nil || !ok {
				if err != nil {
					return fmt.Errorf("MERGE edge assignment %s.%s: %w", alias, field, err)
				}
				return fmt.Errorf("MERGE edge assignment %s.%s could not be evaluated", alias, field)
			}
			value = materializeSQLJSONValue(value)
			if strings.EqualFold(field, "weight") {
				switch number := value.(type) {
				case float64:
					state.weight = float32(number)
				case float32:
					state.weight = number
				case int:
					state.weight = float32(number)
				case int64:
					state.weight = float32(number)
				default:
					return fmt.Errorf("MERGE edge weight must be numeric")
				}
			}
			if state.properties == nil {
				state.properties = make(map[string]interface{})
			}
			state.properties[field] = value
			state.changed = true
		}
		return nil
	}
	if grouped == nil {
		if err := applyEdgeAssignments(stmt.UniversalSetStart, stmt.UniversalSetCount, false, false); err != nil {
			return nil, err
		}
	}
	if err := applyEdgeAssignments(onCreateStart, onCreateCount, grouped == nil, false); err != nil {
		return nil, err
	}
	if err := applyEdgeAssignments(onMatchStart, onMatchCount, false, grouped == nil); err != nil {
		return nil, err
	}
	if grouped != nil {
		if err := applyEdgeAssignments(stmt.UniversalSetStart, stmt.UniversalSetCount, false, false); err != nil {
			return nil, err
		}
	}
	for _, state := range edgeStates {
		var encoded []byte
		var enc *util.JSONEncoder
		if len(state.properties) > 0 {
			enc = util.AcquireJSONEncoder(util.EstimateJSONCapacity(state.properties))
			enc.Buf, err = apexjson.AppendMarshal(enc.Buf, state.properties)
			if err != nil {
				util.ReleaseJSONEncoder(enc)
				return nil, fmt.Errorf("MERGE edge properties: %w", err)
			}
			encoded = enc.Buf
		}
		if state.existed {
			if !state.changed {
				util.ReleaseJSONEncoder(enc)
				continue
			}
			if grouped != nil {
				if err := epoch.expectCypherRelationship(state.collection, state.from, state.target, state.kind); err != nil {
					util.ReleaseJSONEncoder(enc)
					return nil, err
				}
			}
			if err := epoch.RemoveGraphEdge(state.collection, state.from, state.target, state.kind); err != nil {
				util.ReleaseJSONEncoder(enc)
				return nil, err
			}
		}
		err = epoch.AddGraphEdgeWithPropertiesJSON(state.collection, state.from, state.target, state.weight, state.kind, encoded)
		util.ReleaseJSONEncoder(enc)
		if err != nil {
			return nil, fmt.Errorf("MERGE edge: %w", err)
		}
	}

	if grouped != nil && len(stmt.ReturningProjections) != 0 {
		row, err := db.projectCypherRow(ctx, src, doc, stmt.ReturningProjections, groupedRow(edgesByAlias), params, legacy)
		if err != nil {
			return nil, err
		}
		columns := make([]string, 0, len(stmt.ReturningProjections))
		for key, value := range row.Values {
			row.Values[key], _ = publicCypherValue(value)
		}
		for _, p := range stmt.ReturningProjections {
			columns = append(columns, cypherProjectionName(src, doc, p))
		}
		return &SearchResults{Results: []*SearchResult{{ID: states[0].id, Score: 1, Metadata: row.Values}}, Total: 1, Columns: columns}, nil
	}
	return mergeResults(states, stmt, doc, src), nil
}

// mergeUsesVectorColumn resolves the logical SQL vector column name to the
// collection's physical vector slot. CREATE GRAPH/TABLE records the declared
// name in the catalog; native collections retain the historical vector/vec/
// embedding aliases.
func (db *Database) mergeUsesVectorColumn(collection *Collection, field string) bool {
	if db == nil || collection == nil || collection.Dimension() <= 0 {
		return false
	}
	if declared := db.vectorColumnName(collection.name); declared != "" {
		return strings.EqualFold(declared, field)
	}
	return strings.EqualFold(field, "vector") ||
		strings.EqualFold(field, "vec") ||
		strings.EqualFold(field, "embedding")
}

func mergeVectorAssignment(value interface{}, dimension int) ([]float32, error) {
	vector := vectorValue(value)
	if vector == nil {
		// JSON parameters from SDKs may arrive as a materialized JSON array.
		// Accept only numeric array members; strings and objects remain type
		// errors instead of being silently parsed as vector text.
		if values, ok := value.([]interface{}); ok {
			vector = make([]float32, len(values))
			for i, item := range values {
				switch number := item.(type) {
				case float32:
					vector[i] = number
				case float64:
					vector[i] = float32(number)
				case int:
					vector[i] = float32(number)
				case int64:
					vector[i] = float32(number)
				default:
					return nil, fmt.Errorf("value is not []float")
				}
			}
		} else {
			return nil, fmt.Errorf("value is not []float")
		}
	}
	if len(vector) != dimension {
		return nil, fmt.Errorf("VECTOR(%d) column received float slice of length %d", dimension, len(vector))
	}
	return cloneVector(vector), nil
}

// mergePropertyKeys returns the case-insensitive field names from a Cypher
// vertex property map. It is used only for collection disambiguation; values
// are evaluated separately by mergePropertyMap.
func mergePropertyKeys(properties map[string]interface{}) map[string]struct{} {
	keys := make(map[string]struct{}, len(properties))
	for key := range properties {
		keys[strings.ToLower(key)] = struct{}{}
	}
	return keys
}

// mergeCollectionForVertex resolves the owner of one Cypher vertex. A label
// that names a SQL GRAPH TABLE is authoritative, which is what allows a
// single MERGE path to span Entity, RelatesToNode_, Episodic, and other graph
// tables sharing the database graph namespace. The schema fallback preserves
// older native Go graphs whose Cypher labels are registered independently of
// the collection name.
func (db *Database) mergeCollectionForVertex(label string, keys map[string]struct{}) (*Collection, error) {
	if db == nil {
		return nil, fmt.Errorf("MERGE requires a graph-backed collection")
	}
	names := db.graphCollectionNames("")
	for _, name := range names {
		if !strings.EqualFold(name, label) {
			continue
		}
		collection, err := db.GetCollection(name)
		if err != nil {
			return nil, err
		}
		return collection, nil
	}

	candidates := make([]*Collection, 0, len(names))
	for _, name := range names {
		collection, err := db.GetCollection(name)
		if err != nil || collection.GetGraph() == nil {
			continue
		}
		if len(keys) == 0 || mergeSchemaContainsKeys(collection.Config().MetadataSchema, keys) {
			candidates = append(candidates, collection)
		}
	}
	if len(candidates) == 1 {
		return candidates[0], nil
	}
	if len(candidates) == 0 && len(names) == 1 {
		return db.GetCollection(names[0])
	}
	if len(candidates) == 0 {
		if label == "" {
			return nil, fmt.Errorf("MERGE requires a graph-backed collection")
		}
		return nil, fmt.Errorf("MERGE vertex label %q does not identify a graph-backed collection", label)
	}
	return nil, fmt.Errorf("MERGE vertex label %q is ambiguous across %d graph collections", label, len(candidates))
}

func mergePathPropertyKeys(doc *parser.QueryDoc, src []byte, path *parser.MatchPath) map[string]struct{} {
	keys := make(map[string]struct{})
	if path == nil {
		return keys
	}
	for i := int32(0); i < path.PathNodesCount; i++ {
		ref := doc.Nodes[path.PathNodesStart+i]
		if ref.Kind != parser.NodeKindVertex || ref.ID < 0 || int(ref.ID) >= len(doc.Vertexes) {
			continue
		}
		var walk func(parser.NodeRef)
		walk = func(node parser.NodeRef) {
			if node.Kind != parser.NodeKindBinaryExpr || node.ID < 0 || int(node.ID) >= len(doc.BinaryExprs) {
				return
			}
			be := &doc.BinaryExprs[node.ID]
			if be.Operator == uint8(lexer.KindAnd) {
				walk(be.Left)
				walk(be.Right)
				return
			}
			if be.Left.Kind == parser.NodeKindIdentifier && be.Left.ID >= 0 && int(be.Left.ID) < len(doc.Identifiers) {
				identifier := &doc.Identifiers[be.Left.ID]
				keys[strings.ToLower(sourceSpan(src, identifier.Start, identifier.End))] = struct{}{}
			}
		}
		walk(doc.Vertexes[ref.ID].Predicate)
	}
	return keys
}

func mergeSchemaContainsKeys(schema MetadataSchema, keys map[string]struct{}) bool {
	for key := range keys {
		if key == "id" {
			continue
		}
		found := false
		for declared := range schema {
			if strings.EqualFold(declared, key) {
				found = true
				break
			}
		}
		if !found {
			return false
		}
	}
	return true
}

func mergePathElements(doc *parser.QueryDoc, path *parser.MatchPath) ([]parser.NodeRef, []parser.NodeRef) {
	vertices := make([]parser.NodeRef, 0, path.PathNodesCount/2+1)
	edges := make([]parser.NodeRef, 0, path.PathNodesCount/2)
	for i := int32(0); i < path.PathNodesCount; i++ {
		ref := doc.Nodes[path.PathNodesStart+i]
		switch ref.Kind {
		case parser.NodeKindVertex:
			vertices = append(vertices, ref)
		case parser.NodeKindEdge:
			edges = append(edges, ref)
		}
	}
	return vertices, edges
}

func (db *Database) mergePropertyMap(ctx context.Context, src []byte, doc *parser.QueryDoc, ref parser.NodeRef, params *optimizer.ParameterSet, legacy QueryParams) (map[string]interface{}, error) {
	return db.mergePropertyMapInRow(ctx, src, doc, ref, virtualSQLRow{}, params, legacy)
}

func (db *Database) mergePropertyMapInRow(ctx context.Context, src []byte, doc *parser.QueryDoc, ref parser.NodeRef, row virtualSQLRow, params *optimizer.ParameterSet, legacy QueryParams) (map[string]interface{}, error) {
	properties := make(map[string]interface{})
	var walk func(parser.NodeRef) error
	walk = func(node parser.NodeRef) error {
		if node.Kind != parser.NodeKindBinaryExpr || node.ID < 0 || int(node.ID) >= len(doc.BinaryExprs) {
			return fmt.Errorf("property map must contain comparisons")
		}
		be := &doc.BinaryExprs[node.ID]
		if be.Operator == uint8(lexer.KindAnd) {
			if err := walk(be.Left); err != nil {
				return err
			}
			return walk(be.Right)
		}
		if be.Operator != uint8(lexer.KindEquals) || be.Left.Kind != parser.NodeKindIdentifier {
			return fmt.Errorf("identity/property maps support equality comparisons only")
		}
		id := &doc.Identifiers[be.Left.ID]
		field := sourceSpan(src, id.Start, id.End)
		value, ok, err := db.virtualExprValue(ctx, src, doc, be.Right, row, params, legacy)
		if err != nil {
			return err
		}
		if !ok {
			return fmt.Errorf("property %s could not be evaluated", field)
		}
		properties[field] = materializeSQLJSONValue(value)
		return nil
	}
	if ref.Kind == parser.NodeKindUnknown {
		return properties, nil
	}
	if err := walk(ref); err != nil {
		return nil, err
	}
	return properties, nil
}

func (db *Database) mergeEdgeProperties(ctx context.Context, src []byte, doc *parser.QueryDoc, ref parser.NodeRef, params *optimizer.ParameterSet, legacy QueryParams) (map[string]interface{}, float32, error) {
	return db.mergeEdgePropertiesInRow(ctx, src, doc, ref, virtualSQLRow{}, params, legacy)
}

func (db *Database) mergeEdgePropertiesInRow(ctx context.Context, src []byte, doc *parser.QueryDoc, ref parser.NodeRef, row virtualSQLRow, params *optimizer.ParameterSet, legacy QueryParams) (map[string]interface{}, float32, error) {

	properties, err := db.mergePropertyMapInRow(ctx, src, doc, ref, row, params, legacy)
	if err != nil {
		return nil, 1, err
	}
	weight := float32(1)
	if value, ok := properties["weight"]; ok {
		switch number := value.(type) {
		case float64:
			weight = float32(number)
		case float32:
			weight = number
		case int:
			weight = float32(number)
		case int64:
			weight = float32(number)
		default:
			return nil, 0, fmt.Errorf("edge weight must be numeric")
		}
	}
	return properties, weight, nil
}

func mergeIdentity(properties map[string]interface{}) (string, bool) {
	for _, key := range []string{"id", "uuid"} {
		if value, ok := properties[key]; ok && value != nil {
			id := recordMetaToString(value)
			if id != "" && id != "null" {
				return id, true
			}
		}
	}
	return "", false
}

func mergeRecordMatches(record *Record, properties map[string]interface{}) bool {
	if record == nil {
		return false
	}
	for key, expected := range properties {
		actual, _ := logicalRecordColumnValue(record, key)
		if !sqlValueEqual(actual, expected) {
			return false
		}
	}
	return true
}

// logicalRecordColumnValue exposes the record identity through the logical
// key names used by graph/Cypher schemas. A graph table commonly declares
// uuid as its PRIMARY KEY while the storage layer keeps that value in the
// physical record ID rather than duplicating it in metadata.
func logicalRecordColumnValue(record *Record, column string) (interface{}, bool) {
	if record == nil {
		return nil, false
	}
	if strings.EqualFold(column, "id") {
		return record.ID, true
	}
	if record.Metadata != nil {
		for name, value := range record.Metadata {
			if strings.EqualFold(name, column) {
				return value, true
			}
		}
	}
	if strings.EqualFold(column, "uuid") {
		return record.ID, true
	}
	return nil, false
}

func mergeStateRow(state *mergeVertexState) virtualSQLRow {
	values := cloneMetadata(state.metadata)
	if values == nil {
		values = make(map[string]interface{})
	}
	values["id"] = state.id
	return virtualSQLRow{ID: state.id, Values: values, Scopes: []virtualSQLScope{{Alias: state.alias, Values: values}}}
}

func mergeCombinedStateRow(states []*mergeVertexState) virtualSQLRow {
	row := virtualSQLRow{}
	if len(states) > 0 && states[0] != nil {
		row.ID = states[0].id
	}
	row.Scopes = make([]virtualSQLScope, 0, len(states))
	for _, state := range states {
		if state == nil {
			continue
		}
		values := cloneMetadata(state.metadata)
		if values == nil {
			values = make(map[string]interface{})
		}
		values["id"] = state.id
		row.Scopes = append(row.Scopes, virtualSQLScope{Alias: state.alias, Values: values})
	}
	return row
}

func mergeProjectionState(states []*mergeVertexState, projection parser.Projection, doc *parser.QueryDoc, src []byte) *mergeVertexState {
	if projection.Expr.Kind == parser.NodeKindIdentifier && projection.Expr.ID >= 0 && int(projection.Expr.ID) < len(doc.Identifiers) {
		identifier := &doc.Identifiers[projection.Expr.ID]
		alias := sourceSpan(src, identifier.QualStart, identifier.QualEnd)
		if alias != "" {
			for _, state := range states {
				if state != nil && strings.EqualFold(state.alias, alias) {
					return state
				}
			}
		}
	}
	for _, state := range states {
		if state != nil {
			return state
		}
	}
	return nil
}

func mergeEdgeStateRow(state *mergeEdgeState) virtualSQLRow {
	values := cloneMetadata(state.properties)
	if values == nil {
		values = make(map[string]interface{})
	}
	values["weight"] = state.weight
	values["source_id"] = state.from
	values["target_id"] = state.target
	values["edge_type"] = graph.EdgeKindName(state.kind)
	return virtualSQLRow{Values: values, Scopes: []virtualSQLScope{{Alias: state.alias, Values: values}}}
}

func uniqueMergeStates(states []*mergeVertexState) []*mergeVertexState {
	seen := make(map[*mergeVertexState]struct{}, len(states))
	result := make([]*mergeVertexState, 0, len(states))
	for _, state := range states {
		if state == nil {
			continue
		}
		if _, ok := seen[state]; ok {
			continue
		}
		seen[state] = struct{}{}
		result = append(result, state)
	}
	return result
}

func mergeZeroVector(dimension int) []float32 {
	if dimension <= 0 {
		return nil
	}
	return make([]float32, dimension)
}

func mergeResults(states []*mergeVertexState, stmt *parser.MergeStmt, doc *parser.QueryDoc, src []byte) *SearchResults {
	unique := uniqueMergeStates(states)
	resultStates := unique
	projectionRow := mergeCombinedStateRow(unique)
	if len(stmt.ReturningProjections) > 0 {
		if state := mergeProjectionState(unique, stmt.ReturningProjections[0], doc, src); state != nil {
			resultStates = []*mergeVertexState{state}
		}
	}
	result := &SearchResults{Results: make([]*SearchResult, 0, len(unique))}
	if len(stmt.ReturningProjections) > 0 {
		result.Columns = make([]string, 0, len(stmt.ReturningProjections))
		for _, projection := range stmt.ReturningProjections {
			name := "expr"
			if projection.Expr.Kind == parser.NodeKindIdentifier && projection.Expr.ID >= 0 && int(projection.Expr.ID) < len(doc.Identifiers) {
				identifier := &doc.Identifiers[projection.Expr.ID]
				name = sourceSpan(src, identifier.Start, identifier.End)
			}
			if projection.AliasEnd > projection.Alias {
				name = sourceSpan(src, projection.Alias, projection.AliasEnd)
			}
			result.Columns = append(result.Columns, name)
		}
	} else if stmt.ReturningStar || len(stmt.Returning) == 0 {
		result.Columns = []string{"id"}
	} else {
		result.Columns = make([]string, 0, len(stmt.Returning))
		for _, ref := range stmt.Returning {
			if ref.Kind != parser.NodeKindIdentifier || ref.ID < 0 || int(ref.ID) >= len(doc.Identifiers) {
				continue
			}
			identifier := &doc.Identifiers[ref.ID]
			result.Columns = append(result.Columns, sourceSpan(src, identifier.Start, identifier.End))
		}
	}
	for _, state := range resultStates {
		metadata := make(map[string]interface{})
		if stmt.ReturningStar || len(stmt.Returning) == 0 {
			metadata["id"] = state.id
		} else if len(stmt.ReturningProjections) > 0 {
			row := projectionRow
			for _, projection := range stmt.ReturningProjections {
				if projection.Expr.Kind == parser.NodeKindIdentifier && projection.Expr.ID >= 0 && int(projection.Expr.ID) < len(doc.Identifiers) {
					id := &doc.Identifiers[projection.Expr.ID]
					name := sourceSpan(src, id.Start, id.End)
					if projection.AliasEnd > projection.Alias {
						name = sourceSpan(src, projection.Alias, projection.AliasEnd)
					}
					value, ok := virtualIdentifierValue(src, id, row)
					if ok {
						metadata[name] = value
					}
				}
			}
		} else {
			for _, ref := range stmt.Returning {
				if ref.Kind != parser.NodeKindIdentifier || ref.ID < 0 || int(ref.ID) >= len(doc.Identifiers) {
					continue
				}
				identifier := &doc.Identifiers[ref.ID]
				field := sourceSpan(src, identifier.Start, identifier.End)
				if field == "" {
					continue
				}
				if strings.EqualFold(field, "id") {
					metadata[field] = state.id
				} else {
					metadata[field] = state.metadata[field]
				}
			}
		}
		result.Results = append(result.Results, &SearchResult{ID: state.id, Score: 1, Metadata: metadata})
	}
	result.Total = len(result.Results)
	return result
}

// groupedMergeCreatesPattern classifies the complete pattern against the
// current epoch before any assignment or write for this prefix row.
func (db *Database) groupedMergeCreatesPattern(ctx context.Context, src []byte, doc *parser.QueryDoc, epoch *EpochTx, states []*mergeVertexState, edges []parser.NodeRef) (bool, error) {
	for _, state := range states {
		if state.created {
			return true, nil
		}
	}
	for i, ref := range edges {
		edge := &doc.Edges[ref.ID]
		kind := ResolveEdgeKind(sourceSpan(src, edge.TypeStart, edge.TypeEnd))
		if kind == 0 {
			return false, fmt.Errorf("MERGE edge requires a registered edge type")
		}
		source, target := states[i], states[i+1]
		if edge.Direction < 0 {
			source, target = target, source
		}
		from, err := epoch.LookupNodeID(ctx, source.collection, source.id)
		if err != nil {
			return false, err
		}
		to, err := epoch.LookupNodeID(ctx, target.collection, target.id)
		if err != nil {
			return false, err
		}
		tx, err := epoch.GraphTxn(source.collection)
		if err != nil {
			return false, err
		}
		neighbors, err := tx.NeighborsOverlay(from)
		if err != nil {
			return false, err
		}
		exists := false
		for _, neighbor := range neighbors {
			if neighbor.Target == to && neighbor.GetKind() == kind {
				exists = true
				break
			}
		}
		if !exists {
			return true, nil
		}
	}
	return false, nil
}
