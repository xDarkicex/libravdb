package libravdb

import (
	"errors"
	"fmt"
	"maps"
	"sort"
	"strings"
	"sync/atomic"

	apexjson "github.com/xDarkicex/apexJSON/v2"
	"github.com/xDarkicex/lexer/parser"
	"github.com/xDarkicex/libravdb/internal/catalog"
)

type cypherWritePlan struct {
	creates     []cypherCreatePath
	assignments []cypherSetPlan
	deletes     []string
	detach      bool
}

type cypherSetPlan struct {
	alias, field, mode string
	value              parser.NodeRef
}

func (b *cypherMatchPlanBuilder) planWrite() (*cypherWritePlan, error) {
	source, ok := any(b.doc).(interface {
		CypherPipelineWrite(int32) (int32, int32, []parser.NodeRef, bool)
	})
	if !ok {
		return nil, nil
	}
	start, count, targets, detach := source.CypherPipelineWrite(b.stmt.ID)
	creates := cypherCreateRefs(b.doc, b.stmt)
	if count == 0 && len(targets) == 0 && len(creates) == 0 {
		return nil, nil
	}
	plan := &cypherWritePlan{detach: detach}
	if err := b.planCreates(creates, plan); err != nil {
		return nil, err
	}
	for _, assignment := range b.doc.MergeAssignments[start : start+count] {
		column := b.doc.Identifiers[assignment.Column.ID]
		item := cypherSetPlan{
			alias: strings.ToLower(sourceSpan(b.src, column.QualStart, column.QualEnd)),
			field: sourceSpan(b.src, column.Start, column.End),
			value: assignment.Value,
		}
		if mode, ok := any(assignment).(interface{ CypherAssignmentMode() string }); ok {
			item.mode = mode.CypherAssignmentMode()
		}
		if item.alias == "" && (item.mode == "merge_map" || item.mode == "replace_map") {
			item.alias, item.field = strings.ToLower(item.field), ""
		}
		if kind := b.scope[item.alias]; kind != cypherVertexAlias && kind != cypherEdgeAlias {
			return nil, fmt.Errorf("SET target %q is not a graph alias in scope", item.alias)
		}
		if item.mode != "remove" {
			if err := b.validateScalar(item.value, "SET"); err != nil {
				return nil, err
			}
		}
		plan.assignments = append(plan.assignments, item)
	}
	for _, ref := range targets {
		name := strings.ToLower(cypherIdentifierName(b.src, b.doc, ref))
		if kind := b.scope[name]; kind != cypherVertexAlias && kind != cypherEdgeAlias {
			return nil, fmt.Errorf("DELETE target %q is not a graph alias in scope", name)
		}
		plan.deletes = append(plan.deletes, name)
	}
	return plan, nil
}

var cypherSavepointID atomic.Uint64

func withCypherWriteSavepoint(epoch *EpochTx, write func() (*SearchResults, error)) (_ *SearchResults, err error) {
	savepoint := fmt.Sprintf("_libravdb_cypher_write_%d", cypherSavepointID.Add(1))
	if err := epoch.Savepoint(savepoint); err != nil {
		return nil, err
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, epoch.RollbackTo(savepoint), epoch.ReleaseSavepoint(savepoint))
		} else if releaseErr := epoch.ReleaseSavepoint(savepoint); releaseErr != nil {
			err = errors.Join(releaseErr, epoch.RollbackTo(savepoint), epoch.ReleaseSavepoint(savepoint))
		}
	}()
	return write()
}

func cloneCypherBinding(binding cypherMatchBinding) cypherMatchBinding {
	binding.nodes = maps.Clone(binding.nodes)
	binding.vertices = maps.Clone(binding.vertices)
	binding.edges = maps.Clone(binding.edges)
	binding.base.Values = maps.Clone(binding.base.Values)
	return binding
}

func (q *cypherMultiPathQuery) executeWrite(collection *Collection, epoch *EpochTx) (result *SearchResults, err error) {
	if collection == nil {
		return nil, catalog.ErrMultiPathSourceUnsupported
	}
	var bindings []cypherMatchBinding
	q.onBinding = func(binding cypherMatchBinding) error {
		bindings = append(bindings, cloneCypherBinding(binding))
		return nil
	}
	if len(q.stages) == 0 {
		if err := q.onBinding(q.binding); err != nil {
			return nil, err
		}
	} else if err := q.runPipeline(); err != nil {
		return nil, err
	}
	return withCypherWriteSavepoint(epoch, func() (*SearchResults, error) {
		if err := q.writeBindings(epoch, bindings); err != nil {
			return nil, err
		}
		if q.stmt.ProjectionsCount == 0 {
			return &SearchResults{}, nil
		}
		return q.finishReturn()
	})
}

func (q *cypherMultiPathQuery) writeBindings(epoch *EpochTx, bindings []cypherMatchBinding) error {
	var vertices map[uint64]Record
	var edges map[cypherRelationshipID]struct{}
	if len(q.write.deletes) != 0 {
		vertices = make(map[uint64]Record)
		edges = make(map[cypherRelationshipID]struct{})
	}
	changedNodes := make(map[uint64]Record)
	changedEdges := make(map[cypherRelationshipID]cypherEdgeBinding)
	for _, binding := range bindings {
		for _, path := range q.write.creates {
			if err := q.stageCreate(epoch, path, binding); err != nil {
				return err
			}
		}
		for _, assignment := range q.write.assignments {
			if err := q.charge(); err != nil {
				return err
			}
			refreshCypherWriteBinding(binding, changedNodes, changedEdges)
			if err := q.applyCypherSet(epoch, binding, assignment, changedNodes, changedEdges); err != nil {
				return err
			}
		}
		refreshCypherWriteBinding(binding, changedNodes, changedEdges)
		for _, alias := range q.write.deletes {
			if err := q.charge(); err != nil {
				return err
			}
			if node, exists := binding.nodes[alias]; exists {
				vertices[node] = binding.vertices[alias]
			}
			if edge, exists := binding.edges[alias]; exists {
				edges[edge.identity()] = struct{}{}
			}
		}
	}
	// Remove explicitly selected relationships before testing the remaining
	// incidence of DELETE targets. A failure rolls back all staged mutations.
	edgeIDs := make([]cypherRelationshipID, 0, len(edges))
	for edge := range edges {
		edgeIDs = append(edgeIDs, edge)
	}
	sort.Slice(edgeIDs, func(i, j int) bool {
		left, right := edgeIDs[i], edgeIDs[j]
		if left.from != right.from {
			return left.from < right.from
		}
		if left.to != right.to {
			return left.to < right.to
		}
		return left.kind < right.kind
	})
	for _, edge := range edgeIDs {
		owner := q.graphOwnerName(edge.from)
		if err := epoch.expectCypherRelationship(owner, edge.from, edge.to, edge.kind); err != nil {
			return err
		}
		if err := epoch.RemoveGraphEdge(owner, edge.from, edge.to, edge.kind); err != nil {
			return err
		}
	}
	nodeIDs := make([]uint64, 0, len(vertices))
	for node := range vertices {
		nodeIDs = append(nodeIDs, node)
	}
	sort.Slice(nodeIDs, func(i, j int) bool { return nodeIDs[i] < nodeIDs[j] })
	for _, node := range nodeIDs {
		if err := q.deleteCypherVertex(epoch, node, vertices[node]); err != nil {
			return err
		}
	}
	if q.stmt.ProjectionsCount != 0 {
		for _, binding := range bindings {
			refreshCypherWriteBinding(binding, changedNodes, changedEdges)
			q.rows = append(q.rows, q.bindingRow(binding))
		}
	}
	return nil
}

func (edge cypherEdgeBinding) identity() cypherRelationshipID {
	return cypherRelationshipID{from: edge.from, to: edge.target, kind: edge.kind}
}

func refreshCypherWriteBinding(binding cypherMatchBinding, nodes map[uint64]Record, edges map[cypherRelationshipID]cypherEdgeBinding) {
	for alias, node := range binding.nodes {
		if record, ok := nodes[node]; ok {
			binding.vertices[alias] = record
		}
	}
	for alias, edge := range binding.edges {
		if current, ok := edges[edge.identity()]; ok {
			binding.edges[alias] = current
		}
	}
}

func (q *cypherMultiPathQuery) deleteCypherVertex(epoch *EpochTx, node uint64, record Record) error {
	owner := q.graphOwnerName(node)
	if q.write.detach {
		if err := epoch.DropGraphNodeEdges(owner, node); err != nil {
			return err
		}
	} else {
		current, err := q.readGraphOverlay(epoch)
		if err != nil {
			return err
		}
		out, err := current.NeighborsOverlay(node)
		if err != nil {
			return err
		}
		in, err := current.InboundNeighborsOverlay(node)
		if err != nil {
			return err
		}
		if len(out) > 0 || len(in) > 0 {
			return fmt.Errorf("cannot delete graph vertex %q with incident edges; use DETACH DELETE", record.ID)
		}
	}
	return epoch.delete(q.ctx, owner, record.ID, record.Version)
}

func (q *cypherMultiPathQuery) applyCypherSet(epoch *EpochTx, binding cypherMatchBinding, assignment cypherSetPlan, nodes map[uint64]Record, edges map[cypherRelationshipID]cypherEdgeBinding) error {
	alias := assignment.alias
	vertex, nodeBound := binding.vertices[alias]
	edge, edgeBound := binding.edges[alias]
	if !nodeBound && !edgeBound {
		return nil // SET on an optional null binding is a no-op.
	}
	var value interface{}
	if assignment.mode != "remove" {
		var err error
		value, _, err = q.db.virtualExprValue(q.ctx, q.src, q.doc, assignment.value, q.bindingRow(binding), q.params, q.legacy)
		if err != nil {
			return err
		}
		value, _ = publicCypherValue(value)
		value, err = q.materializeCypherValue(value)
		if err != nil {
			return err
		}
	}
	changes := map[string]interface{}{assignment.field: value}
	if assignment.mode == "merge_map" || assignment.mode == "replace_map" {
		object, ok := value.(map[string]interface{})
		if !ok {
			return fmt.Errorf("SET %s expects a property map", alias)
		}
		if err := q.chargeWork(len(object)); err != nil {
			return err
		}
		changes = object
	}
	if nodeBound {
		node := binding.nodes[alias]
		collection, err := q.db.GetCollection(q.graphOwnerName(node))
		if err != nil {
			return err
		}
		fields := make(map[string]interface{}, len(vertex.Metadata)+len(changes))
		if assignment.mode != "replace_map" {
			maps.Copy(fields, vertex.Metadata)
		}
		var vector []float32
		for field, value := range changes {
			if strings.EqualFold(field, "id") {
				return fmt.Errorf("SET cannot update the graph record id")
			}
			if q.db.mergeUsesVectorColumn(collection, field) {
				vector, err = mergeVectorAssignment(value, collection.Dimension())
				if err != nil {
					return err
				}
				continue
			}
			if value == nil {
				delete(fields, field)
			} else {
				fields[field] = value
			}
		}
		if err := epoch.replaceProperties(q.ctx, collection.name, vertex.ID, vector, fields, vertex.Version); err != nil {
			return err
		}
		if vector != nil {
			vertex.Vector = vector
		}
		vertex.Metadata = fields
		nodes[node] = vertex
		return nil
	}
	fields := make(map[string]interface{}, len(edge.properties)+len(changes))
	if assignment.mode != "replace_map" {
		maps.Copy(fields, edge.properties)
	}
	for field, value := range changes {
		switch strings.ToLower(field) {
		case "source_id", "target_id", "edge_type", "edge_weight":
			return fmt.Errorf("SET cannot update relationship identity or synthetic fields")
		case "weight":
			weight, ok := toFloat(value)
			if !ok {
				return fmt.Errorf("relationship weight must be numeric")
			}
			edge.weight = float32(weight)
		}
		if value == nil {
			delete(fields, field)
		} else {
			fields[field] = value
		}
	}
	encoded, err := apexjson.Marshal(fields)
	if err != nil {
		return err
	}
	owner := q.graphOwnerName(edge.from)
	if err := epoch.expectCypherRelationship(owner, edge.from, edge.target, edge.kind); err != nil {
		return err
	}
	if err := epoch.RemoveGraphEdge(owner, edge.from, edge.target, edge.kind); err != nil {
		return err
	}
	if err := epoch.AddGraphEdgeWithPropertiesJSON(owner, edge.from, edge.target, edge.weight, edge.kind, encoded); err != nil {
		return err
	}
	edge.properties = fields
	edges[edge.identity()] = edge
	return nil
}
