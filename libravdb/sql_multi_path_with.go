package libravdb

import (
	"context"
	"sort"
	"strings"

	"github.com/xDarkicex/lexer/parser"
	"github.com/xDarkicex/libravdb/internal/optimizer"
)

func applyGroupedCypherOrderTerms(ctx context.Context, src []byte, doc *parser.QueryDoc, terms []parser.OrderTerm, rows []virtualSQLRow, params *optimizer.ParameterSet, legacy QueryParams, db *Database, returnNames ...string) ([]virtualSQLRow, error) {
	type orderedRow struct {
		row  virtualSQLRow
		keys []interface{}
	}
	ordered := make([]orderedRow, len(rows))
	// All keys live until this sort finishes.
	storage := make([]interface{}, len(rows)*len(terms))
	for i, row := range rows {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		keys := storage[i*len(terms) : (i+1)*len(terms)]
		for j, term := range terms {
			if len(returnNames) != 0 {
				keys[j], _ = lookupVirtualMapValue(row.Values, returnNames[j])
				continue
			}
			value, _, err := db.virtualExprValue(ctx, src, doc, term.Expr, row, params, legacy)
			if err != nil {
				return nil, err
			}
			keys[j] = value
		}
		ordered[i] = orderedRow{row: row, keys: keys}
	}
	sort.SliceStable(ordered, func(i, j int) bool {
		for k, term := range terms {
			left, right := ordered[i].keys[k], ordered[j].keys[k]
			if left == nil && right == nil {
				continue
			}
			if left == nil || right == nil {
				return (left == nil) == term.IsDesc
			}
			if cmp := compareVirtualValues(left, right); cmp != 0 {
				return (cmp > 0) == term.IsDesc
			}
		}
		return ordered[i].row.ID < ordered[j].row.ID
	})
	for i := range ordered {
		rows[i] = ordered[i].row
	}
	return rows, nil
}

func (q *cypherMultiPathQuery) runPipeline() error {
	return q.runPipelineFrom(func() error { return q.runStage(0) })
}

func (q *cypherMultiPathQuery) runPipelineFrom(seed func() error) error {
	if err := seed(); err != nil {
		return err
	}
	var nodeIDs map[string]uint64
	for i := range q.stages {
		if q.stages[i].barrier == nil {
			continue
		}
		if nodeIDs == nil {
			nodeIDs = make(map[string]uint64, len(q.records))
			for node, record := range q.records {
				nodeIDs[record.ID] = node
			}
		}
		if err := q.runWithBarrier(i, nodeIDs); err != nil {
			return err
		}
	}
	return nil
}

func (q *cypherMultiPathQuery) runWithBarrier(i int, nodeIDs map[string]uint64) error {
	stage := &q.stages[i]
	clause := stage.barrier
	in := q.boundaryRows
	q.boundaryRows = nil
	var projected []virtualSQLRow
	hasAggregate := false
	for _, projection := range clause.Projections {
		hasAggregate = hasAggregate || cypherProjectionAggregate(q.src, q.doc, projection.Expr)
	}
	if hasAggregate {
		var err error
		projected, err = q.db.cypherGroupedAggregateRows(q.ctx, q.src, q.doc, clause.Projections, in, q.params, q.legacy)
		if err != nil {
			return err
		}
	} else {
		projected = make([]virtualSQLRow, 0, len(in))
		for _, input := range in {
			row, err := q.db.projectCypherRow(q.ctx, q.src, q.doc, clause.Projections, input, q.params, q.legacy)
			if err != nil {
				return err
			}
			projected = append(projected, row)
		}
	}

	if clause.Distinct {
		projected = cypherDistinctRows(q.src, q.doc, clause.Projections, projected)
	}

	ordered, err := applyCypherOrderTerms(q.ctx, q.src, q.doc, clause.OrderTerms, projected, q.params, q.legacy, q.db)
	if err != nil {
		return err
	}
	previous := q.binding
	defer func() { q.binding = previous }()
	for _, row := range applyCypherWithWindow(ordered, clause, q.src, q.doc, q.params) {
		if err := q.charge(); err != nil {
			return err
		}
		q.binding = q.restoreWithBinding(stage.with, row, nodeIDs)
		if err := q.finishStage(i); err != nil {
			return err
		}
	}
	return nil
}

func (q *cypherMultiPathQuery) restoreWithBinding(projections []cypherWithProjection, row virtualSQLRow, nodeIDs map[string]uint64) cypherMatchBinding {
	binding := cypherMatchBinding{
		nodes: make(map[string]uint64), vertices: make(map[string]Record), edges: make(map[string]cypherEdgeBinding),
	}
	for _, projection := range projections {
		value, _ := lookupVirtualMapValue(row.Values, projection.name)
		switch projection.kind {
		case cypherVertexAlias:
			if _, typed := value.(cypherVertexValue); typed {
				q.bindCypherVertex(&binding, projection.name, value)
				continue
			}
			fields, _ := value.(map[string]interface{})
			id, _ := fields["id"].(string)
			node, found := nodeIDs[id]
			for _, scope := range row.Scopes {
				if strings.EqualFold(scope.Alias, projection.name) && scope.CypherNode != 0 {
					node, found = scope.CypherNode, true
					break
				}
			}
			if found && fields != nil {
				binding.nodes[projection.name], binding.vertices[projection.name] = node, q.records[node]
			} else {
				binding.setCypherValue(projection.name, nil)
			}
		case cypherEdgeAlias:
			fields, _ := value.(map[string]interface{})
			if fields == nil {
				binding.setCypherValue(projection.name, nil)
				continue
			}
			from, _ := fields["source_id"].(uint64)
			to, _ := fields["target_id"].(uint64)
			weight, _ := fields["edge_weight"].(float32)
			kind, _ := fields["edge_type"].(string)
			binding.edges[projection.name] = cypherEdgeBinding{
				from: from, target: to, weight: weight, kind: ResolveEdgeKind(kind), properties: fields,
			}
		default:
			binding.setCypherValue(projection.name, value)
		}
	}
	return binding
}
