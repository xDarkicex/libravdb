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
	assignments []parser.MergeAssignment
	deletes     []string
	detach      bool
}

func (b *cypherMatchPlanBuilder) planWrite() (*cypherWritePlan, error) {
	source, ok := any(b.doc).(interface {
		CypherPipelineWrite(int32) (int32, int32, []parser.NodeRef, bool)
	})
	if !ok {
		return nil, nil
	}
	start, count, targets, detach := source.CypherPipelineWrite(b.stmt.ID)
	if count == 0 && len(targets) == 0 {
		return nil, nil
	}
	plan := &cypherWritePlan{assignments: b.doc.MergeAssignments[start : start+count], detach: detach}
	for _, assignment := range plan.assignments {
		column := b.doc.Identifiers[assignment.Column.ID]
		alias := strings.ToLower(sourceSpan(b.src, column.QualStart, column.QualEnd))
		if kind := b.scope[alias]; kind != cypherVertexAlias && kind != cypherEdgeAlias {
			return nil, fmt.Errorf("SET target %q is not a graph alias in scope", alias)
		}
		if err := b.validateScalar(assignment.Value, "SET"); err != nil {
			return nil, err
		}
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
	if err := q.runPipeline(); err != nil {
		return nil, err
	}
	return withCypherWriteSavepoint(epoch, func() (*SearchResults, error) {
		if err := q.writeBindings(collection, epoch, bindings); err != nil {
			return nil, err
		}
		if q.stmt.ProjectionsCount == 0 {
			return &SearchResults{}, nil
		}
		return q.finishReturn()
	})
}

func (q *cypherMultiPathQuery) writeBindings(collection *Collection, epoch *EpochTx, bindings []cypherMatchBinding) error {
	var vertices map[uint64]Record
	var edges map[cypherRelationshipID]struct{}
	if len(q.write.deletes) != 0 {
		vertices = make(map[uint64]Record)
		edges = make(map[cypherRelationshipID]struct{})
	}
	changedNodes := make(map[uint64]Record)
	changedEdges := make(map[cypherRelationshipID]cypherEdgeBinding)
	for _, binding := range bindings {
		for _, assignment := range q.write.assignments {
			if err := q.charge(); err != nil {
				return err
			}
			refreshCypherWriteBinding(binding, changedNodes, changedEdges)
			if err := q.applyCypherSet(collection, epoch, binding, assignment, changedNodes, changedEdges); err != nil {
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
		if err := epoch.expectCypherRelationship(collection.name, edge.from, edge.to, edge.kind); err != nil {
			return err
		}
		if err := epoch.RemoveGraphEdge(collection.name, edge.from, edge.to, edge.kind); err != nil {
			return err
		}
	}
	nodeIDs := make([]uint64, 0, len(vertices))
	for node := range vertices {
		nodeIDs = append(nodeIDs, node)
	}
	sort.Slice(nodeIDs, func(i, j int) bool { return nodeIDs[i] < nodeIDs[j] })
	for _, node := range nodeIDs {
		if err := q.deleteCypherVertex(epoch, collection, node, vertices[node]); err != nil {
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

func (q *cypherMultiPathQuery) deleteCypherVertex(epoch *EpochTx, collection *Collection, node uint64, record Record) error {
	if q.write.detach {
		if err := epoch.DropGraphNodeEdges(collection.name, node); err != nil {
			return err
		}
	} else {
		out, err := q.txn.NeighborsOverlay(node)
		if err != nil {
			return err
		}
		in, err := q.txn.InboundNeighborsOverlay(node)
		if err != nil {
			return err
		}
		if len(out) > 0 || len(in) > 0 {
			return fmt.Errorf("cannot delete graph vertex %q with incident edges; use DETACH DELETE", record.ID)
		}
	}
	return epoch.delete(q.ctx, collection.name, record.ID, record.Version)
}

func (q *cypherMultiPathQuery) applyCypherSet(collection *Collection, epoch *EpochTx, binding cypherMatchBinding, assignment parser.MergeAssignment, nodes map[uint64]Record, edges map[cypherRelationshipID]cypherEdgeBinding) error {
	column := q.doc.Identifiers[assignment.Column.ID]
	alias := strings.ToLower(sourceSpan(q.src, column.QualStart, column.QualEnd))
	field := sourceSpan(q.src, column.Start, column.End)
	vertex, nodeBound := binding.vertices[alias]
	edge, edgeBound := binding.edges[alias]
	if !nodeBound && !edgeBound {
		return nil // SET on an optional null binding is a no-op.
	}
	value, _, err := q.db.virtualExprValue(q.ctx, q.src, q.doc, assignment.Value, q.bindingRow(binding), q.params, q.legacy)
	if err != nil {
		return err
	}
	value, _ = publicCypherValue(value)
	value = materializeSQLJSONValue(value)
	if nodeBound {
		if strings.EqualFold(field, "id") {
			return fmt.Errorf("SET cannot update the graph record id")
		}
		var vector []float32
		var delta map[string]interface{}
		if q.db.mergeUsesVectorColumn(collection, field) {
			vector, err = mergeVectorAssignment(value, collection.Dimension())
			if err != nil {
				return err
			}
			vertex.Vector = vector
		} else {
			delta = map[string]interface{}{field: value}
			fields := make(map[string]interface{}, len(vertex.Metadata)+1)
			maps.Copy(fields, vertex.Metadata)
			fields[field] = value
			vertex.Metadata = fields
		}
		if vertex.Version == 0 {
			err = epoch.Update(q.ctx, collection.name, vertex.ID, vector, delta)
		} else {
			err = epoch.UpdateIfVersion(q.ctx, collection.name, vertex.ID, vector, delta, vertex.Version)
		}
		if err == nil {
			nodes[binding.nodes[alias]] = vertex
		}
		return err
	}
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
	fields := make(map[string]interface{}, len(edge.properties)+1)
	maps.Copy(fields, edge.properties)
	fields[field] = value
	encoded, err := apexjson.Marshal(fields)
	if err != nil {
		return err
	}
	if err := epoch.expectCypherRelationship(collection.name, edge.from, edge.target, edge.kind); err != nil {
		return err
	}
	if err := epoch.RemoveGraphEdge(collection.name, edge.from, edge.target, edge.kind); err != nil {
		return err
	}
	if err := epoch.AddGraphEdgeWithPropertiesJSON(collection.name, edge.from, edge.target, edge.weight, edge.kind, encoded); err != nil {
		return err
	}
	edge.properties = fields
	edges[edge.identity()] = edge
	return nil
}
