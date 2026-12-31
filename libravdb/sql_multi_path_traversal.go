package libravdb

import (
	"fmt"
	"maps"

	apexjson "github.com/xDarkicex/apexJSON/v2"
	"github.com/xDarkicex/libravdb/internal/catalog"
	"github.com/xDarkicex/libravdb/internal/graph"
)

type cypherPathHop struct {
	target uint64
	kind   uint8
	weight float32
}

type cypherPathTrace struct {
	start uint64
	hops  []cypherQuantifiedHop
}

func (q *cypherMultiPathQuery) emitNamedPath(stageIndex, pathIndex int, used map[cypherRelationshipID]struct{}, trace *cypherPathTrace) error {
	path := &q.stages[stageIndex].paths[pathIndex]
	value := GraphPath{
		Nodes:       make([]string, 1, len(trace.hops)+1),
		EdgeTypes:   make([]string, 0, len(trace.hops)),
		EdgeWeights: make([]float32, 0, len(trace.hops)),
	}
	value.Nodes[0] = q.records[trace.start].ID
	for _, hop := range trace.hops {
		value.Nodes = append(value.Nodes, q.records[hop.hop.target].ID)
		value.EdgeTypes = append(value.EdgeTypes, q.kindName(hop.hop.kind))
		value.EdgeWeights = append(value.EdgeWeights, hop.hop.weight)
	}
	var bound interface{} = value
	if q.pathDetails {
		if err := q.chargeWork(len(trace.hops) + 1); err != nil {
			return err
		}
		details := cypherPathValue{GraphPath: value, nodes: make([]interface{}, 0, len(value.Nodes)), relationships: make([]interface{}, 0, len(trace.hops))}
		appendNode := func(node uint64) {
			record := q.records[node]
			fields := make(map[string]interface{}, len(record.Metadata)+1)
			maps.Copy(fields, record.Metadata)
			fields["id"] = record.ID
			details.nodes = append(details.nodes, cypherVertexValue{node: node, fields: fields})
		}
		appendNode(trace.start)
		for _, hop := range trace.hops {
			appendNode(hop.hop.target)
			fields, err := q.relationshipFields(hop)
			if err != nil {
				return err
			}
			details.relationships = append(details.relationships, fields)
		}
		bound = details
	}
	return q.withCypherValue(path.named.alias, bound, func() error {
		return q.matchPath(stageIndex, pathIndex+1, used)
	})
}

func (q *cypherMultiPathQuery) withCypherValue(alias string, value interface{}, next func() error) error {
	previous := q.binding.base.Values
	q.binding.base.Values = maps.Clone(previous)
	q.binding.setCypherValue(alias, value)
	defer func() { q.binding.base.Values = previous }()
	return next()
}

func (q *cypherMultiPathQuery) forEachCypherHop(stage, path int, node uint64, edge EdgePlan, visit func(cypherPathHop, cypherRelationshipID, []byte) error) error {
	visitNeighbors := func(views []graph.EdgeView, inbound bool) error {
		for _, view := range views {
			if err := q.charge(); err != nil {
				return err
			}
			q.recordCypherExpansion(stage, path)
			if !edge.MatchesWithProperties(view.Edge, view.Properties) {
				continue
			}
			target, kind := view.Edge.Target, view.Edge.GetKind()
			_, visible, err := q.graphRecord(target)
			if err != nil {
				return err
			}
			if !visible {
				continue
			}
			undirected := q.graph.IsEdgeKindUndirected(kind)
			if inbound && edge.Dir == 0 && (undirected || target == node) {
				continue
			}
			from, to := node, target
			if inbound {
				from, to = target, node
			}
			if undirected && from > to {
				from, to = to, from
			}
			hop := cypherPathHop{target: target, kind: kind, weight: view.Edge.Weight}
			if err := visit(hop, cypherRelationshipID{from: from, to: to, kind: kind}, view.Properties); err != nil {
				return err
			}
		}
		return nil
	}
	if edge.Dir >= 0 {
		views, err := q.txn.NeighborsOverlayWithProperties(node)
		if err != nil {
			return err
		}
		if err := visitNeighbors(views, false); err != nil {
			return err
		}
	}
	if edge.Dir <= 0 {
		views, err := q.txn.InboundNeighborsOverlayWithProperties(node)
		if err != nil {
			return err
		}
		return visitNeighbors(views, true)
	}
	return nil
}

func (q *cypherMultiPathQuery) matchShortestPath(stageIndex, pathIndex int, used map[cypherRelationshipID]struct{}) error {
	path := &q.stages[stageIndex].paths[pathIndex]
	if q.nullAlias(path.vertices[0].alias) || q.nullAlias(path.vertices[1].alias) || q.nullAlias(path.edges[0].alias) {
		return nil
	}
	if start, bound := q.binding.nodes[path.vertices[0].alias]; bound {
		return q.searchShortestFrom(stageIndex, pathIndex, start, used)
	}
	starts, err := q.startingNodes(path.vertices[0])
	if err != nil {
		return err
	}
	for _, start := range starts {
		if err := q.searchShortestFrom(stageIndex, pathIndex, start, used); err != nil {
			return err
		}
	}
	return nil
}

type cypherQuantifiedHop struct {
	hop        cypherPathHop
	id         cypherRelationshipID
	properties []byte
}

type cypherQuantifiedFrame struct {
	node       uint64
	incoming   cypherQuantifiedHop
	candidates []cypherQuantifiedHop
	next       int
	entered    bool
}

// visitQuantifiedEdge keeps a stack of traversal choices. The clause's
// relationship set tracks the active trail, including earlier bands and paths.
func (q *cypherMultiPathQuery) visitQuantifiedEdge(stage, path, position int, start uint64, used map[cypherRelationshipID]struct{}, trail *cypherPathTrace) error {
	edge := q.stages[stage].paths[path].edges[position]
	frames := []cypherQuantifiedFrame{{node: start}}
	for len(frames) != 0 {
		depth := len(frames) - 1
		frame := &frames[depth]
		if !frame.entered {
			frame.entered = true
			if depth >= edge.traversal.Min {
				next := func() error { return q.visitVertex(stage, path, position+1, frame.node, used, trail) }
				if edge.alias == "" {
					if err := next(); err != nil {
						return err
					}
				} else {
					relationships, err := q.quantifiedRelationships(frames[1:])
					if err != nil {
						return err
					}
					if err := q.withCypherValue(edge.alias, relationships, next); err != nil {
						return err
					}
				}
			}
			if depth < edge.traversal.Max {
				if err := q.forEachCypherHop(stage, path, frame.node, edge.traversal, func(hop cypherPathHop, id cypherRelationshipID, properties []byte) error {
					if _, repeated := used[id]; !repeated {
						if edge.alias == "" && (trail == nil || !q.pathDetails) {
							properties = nil
						}
						frame.candidates = append(frame.candidates, cypherQuantifiedHop{hop: hop, id: id, properties: properties})
					}
					return nil
				}); err != nil {
					return err
				}
			}
		}
		if frame.next < len(frame.candidates) {
			candidate := frame.candidates[frame.next]
			frame.next++
			used[candidate.id] = struct{}{}
			if trail != nil {
				trail.hops = append(trail.hops, candidate)
			}
			frames = append(frames, cypherQuantifiedFrame{node: candidate.hop.target, incoming: candidate})
			continue
		}
		if depth > 0 {
			delete(used, frame.incoming.id)
			if trail != nil {
				trail.hops = trail.hops[:len(trail.hops)-1]
			}
		}
		*frame = cypherQuantifiedFrame{}
		frames = frames[:depth]
	}
	return nil
}

func (q *cypherMultiPathQuery) quantifiedRelationships(frames []cypherQuantifiedFrame) ([]map[string]interface{}, error) {
	relationships := make([]map[string]interface{}, 0, len(frames))
	for _, frame := range frames {
		properties, err := q.relationshipFields(frame.incoming)
		if err != nil {
			return nil, err
		}
		relationships = append(relationships, properties)
	}
	return relationships, nil
}

func (q *cypherMultiPathQuery) relationshipFields(hop cypherQuantifiedHop) (map[string]interface{}, error) {
	properties := make(map[string]interface{})
	raw, err := graph.EdgePropertyJSON(hop.properties)
	if err != nil {
		return nil, err
	}
	if len(raw) != 0 {
		if err := apexjson.Unmarshal(raw, &properties); err != nil {
			return nil, err
		}
	}
	properties["source_id"] = hop.id.from
	properties["target_id"] = hop.id.to
	properties["edge_type"] = q.kindName(hop.id.kind)
	properties["edge_weight"] = hop.hop.weight
	return properties, nil
}

type cypherShortestStep struct {
	node     uint64
	parent   int
	depth    int
	incoming cypherQuantifiedHop
}

func (q *cypherMultiPathQuery) searchShortestFrom(stageIndex, pathIndex int, start uint64, used map[cypherRelationshipID]struct{}) error {
	if err := q.charge(); err != nil {
		return err
	}
	path := &q.stages[stageIndex].paths[pathIndex]
	startVertex, endVertex := path.vertices[0], path.vertices[1]
	startRecord := q.records[start]
	if passes, err := q.matchesVertex(start, startRecord, startVertex); err != nil || !passes {
		return err
	}
	if startVertex.alias != "" {
		if _, bound := q.binding.nodes[startVertex.alias]; !bound {
			q.binding.nodes[startVertex.alias], q.binding.vertices[startVertex.alias] = start, startRecord
			defer delete(q.binding.nodes, startVertex.alias)
			defer delete(q.binding.vertices, startVertex.alias)
		}
	}

	edge := path.edges[0]
	band := edge.traversal
	relationship, relationshipBound := q.binding.edges[edge.alias]
	end, endBound := q.binding.nodes[endVertex.alias]
	if endBound && end == start || !endBound && band.Min != 0 {
		passes, err := q.matchesVertex(start, startRecord, endVertex)
		if err != nil {
			return err
		}
		if passes {
			return fmt.Errorf("%w: shortestPath cannot use the same node as both endpoints", catalog.ErrMultiPathSourceUnsupported)
		}
	}

	// Legacy shortestPath selects one route per endpoint pair. The visited
	// nodes and predecessor links store one minimum-depth route per endpoint.
	// Its relationships are independent of the other paths in this clause.
	seen := map[uint64]struct{}{start: {}}
	steps := []cypherShortestStep{{node: start, parent: -1}}
	for i := 0; i < len(steps); i++ {
		step := steps[i]
		if step.depth >= band.Min && (!endBound || end == step.node) {
			record := q.records[step.node]
			passes, err := q.matchesVertex(step.node, record, endVertex)
			if err != nil {
				return err
			}
			if passes {
				// A point-anchored shortest path has one unique destination.
				if err := q.emitShortestPath(stageIndex, pathIndex, endVertex.alias, endBound, steps, i, used); err != nil || endBound || q.lookup != nil {
					return err
				}
			} else if endBound {
				return nil
			}
		}
		if step.depth == band.Max {
			continue
		}
		if err := q.forEachCypherHop(stageIndex, pathIndex, step.node, band, func(hop cypherPathHop, id cypherRelationshipID, properties []byte) error {
			if relationshipBound && (relationship.from != id.from || relationship.target != id.to || relationship.kind != id.kind) {
				return nil
			}
			if _, visited := seen[hop.target]; !visited {
				seen[hop.target] = struct{}{}
				if edge.alias == "" && !q.pathDetails {
					properties = nil
				}
				steps = append(steps, cypherShortestStep{node: hop.target, parent: i, depth: step.depth + 1,
					incoming: cypherQuantifiedHop{hop: hop, id: id, properties: properties},
				})
			}
			return nil
		}); err != nil {
			return err
		}
	}
	return nil
}

func (q *cypherMultiPathQuery) emitShortestPath(stageIndex, pathIndex int, endAlias string, endBound bool, steps []cypherShortestStep, i int, used map[cypherRelationshipID]struct{}) error {
	if endAlias != "" && !endBound {
		node := steps[i].node
		q.binding.nodes[endAlias], q.binding.vertices[endAlias] = node, q.records[node]
		defer delete(q.binding.nodes, endAlias)
		defer delete(q.binding.vertices, endAlias)
	}
	path := &q.stages[stageIndex].paths[pathIndex]
	next := func() error {
		if path.named.alias == "" {
			return q.matchPath(stageIndex, pathIndex+1, used)
		}
		trace := cypherPathTrace{start: steps[0].node, hops: make([]cypherQuantifiedHop, steps[i].depth)}
		step := i
		for j := len(trace.hops) - 1; j >= 0; j-- {
			trace.hops[j] = steps[step].incoming
			step = steps[step].parent
		}
		return q.emitNamedPath(stageIndex, pathIndex, used, &trace)
	}
	edge := path.edges[0]
	if edge.alias == "" {
		return next()
	}
	if edge.quantified {
		relationships := make([]map[string]interface{}, steps[i].depth)
		step := i
		for j := len(relationships) - 1; j >= 0; j-- {
			fields, err := q.relationshipFields(steps[step].incoming)
			if err != nil {
				return err
			}
			relationships[j] = fields
			step = steps[step].parent
		}
		return q.withCypherValue(edge.alias, relationships, next)
	}
	if _, bound := q.binding.edges[edge.alias]; !bound {
		hop := steps[i].incoming
		fields, err := q.relationshipFields(hop)
		if err != nil {
			return err
		}
		q.binding.edges[edge.alias] = cypherEdgeBinding{from: hop.id.from, target: hop.id.to, kind: hop.id.kind, weight: hop.hop.weight, properties: fields}
		defer delete(q.binding.edges, edge.alias)
	}
	return next()
}
