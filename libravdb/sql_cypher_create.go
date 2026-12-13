package libravdb

import (
	"fmt"
	"strings"

	apexjson "github.com/xDarkicex/apexJSON/v2"
	"github.com/xDarkicex/lexer"
	"github.com/xDarkicex/lexer/parser"
	"github.com/xDarkicex/libravdb/internal/catalog"
)

type cypherCreatePath struct {
	vertices, edges []parser.NodeRef
}

func cypherCreateRefs(doc *parser.QueryDoc, stmt *parser.SelectStmt) []parser.NodeRef {
	if source, ok := any(doc).(interface{ CypherPipelineCreates(int32) []parser.NodeRef }); ok {
		return source.CypherPipelineCreates(stmt.ID)
	}
	return nil
}

func (b *cypherMatchPlanBuilder) planCreates(refs []parser.NodeRef, plan *cypherWritePlan) error {
	for _, ref := range refs {
		path := &b.doc.MatchPaths[ref.ID]
		if path.PathAliasEnd > path.PathAlias || path.Shortest {
			return fmt.Errorf("unsupported named or shortest CREATE pattern")
		}
		vs, es := mergePathElements(b.doc, path)
		if len(vs) == 0 || len(vs) != len(es)+1 {
			return catalog.ErrMultiPathSourceUnsupported
		}
		for _, ref := range vs {
			vertex := b.doc.Vertexes[ref.ID]
			alias := strings.ToLower(sourceSpan(b.src, vertex.Alias, vertex.AliasEnd))
			if alias != "" && b.scope[alias] != 0 {
				if b.scope[alias] != cypherVertexAlias || vertex.LabelEnd > vertex.LabelStart || vertex.Predicate.Kind != parser.NodeKindUnknown {
					return fmt.Errorf("unsupported redeclaration of CREATE node %q", alias)
				}
				continue
			}
			if err := b.validateCreateProperties(vertex.Predicate); err != nil {
				return err
			}
			if alias != "" {
				b.scope[alias] = cypherVertexAlias
			}
		}
		for _, ref := range es {
			edge := &b.doc.Edges[ref.ID]
			quantifier, _ := any(edge).(interface{ HasQuantifier() bool })
			if edge.Direction == 0 || edge.TypeEnd <= edge.TypeStart || len(edge.ExtraTypes) != 0 || quantifier != nil && quantifier.HasQuantifier() {
				return fmt.Errorf("unsupported CREATE relationship: expected a directed, typed, single edge")
			}
			if err := b.validateCreateProperties(edge.Predicate); err != nil {
				return err
			}
			if alias := strings.ToLower(sourceSpan(b.src, edge.Alias, edge.AliasEnd)); alias != "" {
				if b.scope[alias] != 0 {
					return fmt.Errorf("unsupported redeclaration of CREATE relationship %q", alias)
				}
				b.scope[alias] = cypherEdgeAlias
			}
		}
		plan.creates = append(plan.creates, cypherCreatePath{vs, es})
		b.vertices = append(b.vertices, vs...)
		b.edges = append(b.edges, es...)
	}
	return nil
}

func (b *cypherMatchPlanBuilder) validateCreateProperties(ref parser.NodeRef) error {
	if ref.Kind == parser.NodeKindUnknown {
		return nil
	}
	for _, term := range b.matchConjuncts(ref, nil) {
		if term.Kind != parser.NodeKindBinaryExpr {
			return catalog.ErrMultiPathSourceUnsupported
		}
		property := b.doc.BinaryExprs[term.ID]
		if lexer.Kind(property.Operator) != lexer.KindEquals || property.Left.Kind != parser.NodeKindIdentifier {
			return catalog.ErrMultiPathSourceUnsupported
		}
		if err := b.validateScalar(property.Right, "CREATE property"); err != nil {
			return err
		}
	}
	return nil
}

func (q *cypherMultiPathQuery) stageCreate(epoch *EpochTx, path cypherCreatePath, binding cypherMatchBinding) error {
	nodes := make([]uint64, len(path.vertices))
	for i, ref := range path.vertices {
		if err := q.charge(); err != nil {
			return err
		}
		vertex := q.doc.Vertexes[ref.ID]
		alias := strings.ToLower(sourceSpan(q.src, vertex.Alias, vertex.AliasEnd))
		if existing, ok := binding.nodes[alias]; ok && alias != "" {
			nodes[i] = existing
			continue
		}
		if value, named := binding.base.Values[alias]; named && value == nil {
			return fmt.Errorf("CREATE cannot use null binding %q as a node", alias)
		}
		properties, err := q.db.mergePropertyMapInRow(q.ctx, q.src, q.doc, vertex.Predicate, q.bindingRow(binding), q.params, q.legacy)
		if err != nil {
			return err
		}
		label := sourceSpan(q.src, vertex.LabelStart, vertex.LabelEnd)
		collection, err := q.db.mergeCollectionForVertex(label, mergePropertyKeys(properties))
		if err != nil {
			return err
		}
		id, hasID := mergeIdentity(properties)
		cfg := collection.Config()
		if len(cfg.PrimaryKeyColumns) > 0 {
			values := make(map[string]string, len(cfg.PrimaryKeyColumns))
			for _, column := range cfg.PrimaryKeyColumns {
				if value, ok := lookupVirtualMapValue(properties, column); ok && value != nil {
					values[strings.ToLower(column)] = recordMetaToString(value)
				}
			}
			id, err = encodeCompositePrimaryKey(cfg.PrimaryKeyColumns, values)
			if err != nil {
				return err
			}
			hasID = true
		}
		if !hasID {
			if !autoIncrementID(collection) {
				return fmt.Errorf("CREATE requires an id, uuid, or declared primary key")
			}
			id, err = newExecutor(q.db).nextAutoIncrementID(q.ctx, collection.name, collection)
			if err != nil {
				return err
			}
		}
		delete(properties, "id")
		vector := mergeZeroVector(collection.Dimension())
		for key, value := range properties {
			if q.db.mergeUsesVectorColumn(collection, key) {
				vector, err = mergeVectorAssignment(value, collection.Dimension())
				if err != nil {
					return err
				}
				delete(properties, key)
			} else if value == nil {
				delete(properties, key)
			}
		}
		if err := epoch.Insert(q.ctx, collection.name, id, vector, properties); err != nil {
			return err
		}
		if vertex.LabelsCount > 0 {
			for _, label := range q.doc.VertexLabels[vertex.LabelsStart : vertex.LabelsStart+vertex.LabelsCount] {
				if err := epoch.RegisterVertexLabel(collection.name, id, sourceSpan(q.src, label.Start, label.End)); err != nil {
					return err
				}
			}
		} else if label != "" {
			if err := epoch.RegisterVertexLabel(collection.name, id, label); err != nil {
				return err
			}
		}
		node, err := epoch.LookupNodeID(q.ctx, collection.name, id)
		if err != nil {
			return err
		}
		nodes[i] = node
		q.nodeOwners[node] = collection.name
		if alias != "" {
			binding.nodes[alias] = node
			binding.vertices[alias] = Record{ID: id, Vector: vector, Metadata: properties}
		}
	}
	for i, ref := range path.edges {
		if err := q.charge(); err != nil {
			return err
		}
		edge := q.doc.Edges[ref.ID]
		from, to := nodes[i], nodes[i+1]
		if edge.Direction < 0 {
			from, to = to, from
		}
		if err := q.stageCreateEdge(epoch, edge, from, to, binding); err != nil {
			return err
		}
	}
	return nil
}

func (q *cypherMultiPathQuery) stageCreateEdge(epoch *EpochTx, edge parser.Edge, from, to uint64, binding cypherMatchBinding) error {
	typeName := sourceSpan(q.src, edge.TypeStart, edge.TypeEnd)
	kind := ResolveEdgeKind(typeName)
	if kind == 0 {
		return fmt.Errorf("CREATE relationship type %q is not registered", typeName)
	}
	owner := q.graphOwnerName(from)
	source, err := q.db.GetCollection(owner)
	if err != nil {
		return err
	}
	target, err := q.db.GetCollection(q.graphOwnerName(to))
	if err != nil {
		return err
	}
	if source != target {
		left, leftShared := source.GetGraph().(*collectionGraph)
		right, rightShared := target.GetGraph().(*collectionGraph)
		if !leftShared || !rightShared || left.Graph != right.Graph {
			return fmt.Errorf("unsupported CREATE relationship across independent graph namespaces")
		}
	}
	txn, err := epoch.GraphTxn(owner)
	if err != nil {
		return err
	}
	neighbors, err := txn.NeighborsOverlay(from)
	if err != nil {
		return err
	}
	for _, neighbor := range neighbors {
		if neighbor.Target == to && neighbor.GetKind() == kind {
			return fmt.Errorf("CREATE relationship %q already exists between these nodes", typeName)
		}
	}
	properties, weight, err := q.db.mergeEdgePropertiesInRow(q.ctx, q.src, q.doc, edge.Predicate, q.bindingRow(binding), q.params, q.legacy)
	if err != nil {
		return err
	}
	data, err := apexjson.Marshal(properties)
	if err != nil {
		return err
	}
	if err := epoch.expectCypherRelationship(owner, from, to, kind); err != nil {
		return err
	}
	if err := epoch.AddGraphEdgeWithPropertiesJSON(owner, from, to, weight, kind, data); err != nil {
		return err
	}
	if alias := strings.ToLower(sourceSpan(q.src, edge.Alias, edge.AliasEnd)); alias != "" {
		binding.edges[alias] = cypherEdgeBinding{from: from, target: to, kind: kind, weight: weight, properties: properties}
	}
	return nil
}
