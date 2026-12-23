package libravdb

import (
	"strings"

	"github.com/xDarkicex/lexer"
	"github.com/xDarkicex/lexer/parser"
)

func (b *cypherMatchPlanBuilder) orderClausePaths(stage *cypherMultiPathStage, bound map[string]cypherMatchAlias) {
	var pending []parser.NodeRef
	if stage.where.Kind != parser.NodeKindUnknown {
		pending = b.matchConjuncts(stage.where, nil)
		stage.where = parser.NodeRef{}
		if stage.match == nil {
			stage.match = &cypherMatchOptions{}
		}
		stage.match.filters = make([][]parser.NodeRef, len(stage.paths))
	}
	for i := range stage.paths {
		best := i
		for j := i + 1; j < len(stage.paths); j++ {
			if prio := cypherPathPriority(&stage.paths[j], bound); prio > cypherPathPriority(&stage.paths[best], bound) {
				best = j
			}
		}
		path := stage.paths[best]
		copy(stage.paths[i+1:best+1], stage.paths[i:best])
		stage.paths[i] = path
		for _, vertex := range path.vertices {
			if vertex.alias != "" {
				bound[vertex.alias] = cypherVertexAlias
			}
		}
		for _, edge := range path.edges {
			if edge.alias != "" {
				bound[edge.alias] = cypherEdgeAlias
			}
		}
		if path.named != nil && path.named.alias != "" {
			bound[path.named.alias] = cypherPathAlias
		}
		remaining := pending[:0]
		for _, filter := range pending {
			if i == len(stage.paths)-1 || isMultiPathFilter(b.src, b.doc, filter, func(alias string) bool {
				return bound[strings.ToLower(alias)] != 0
			}, 0) {
				stage.match.filters[i] = append(stage.match.filters[i], filter)
			} else {
				remaining = append(remaining, filter)
			}
		}
		pending = remaining
	}
}

func cypherPathPriority(path *cypherMultiPathPlan, bound map[string]cypherMatchAlias) int {
	if path.named != nil && path.named.shortest {
		return -1024 // Legacy shortestPath consumes ordinary path bindings.
	}
	score := -len(path.edges)
	for i, vertex := range path.vertices {
		if bound[vertex.alias] != 0 {
			score += 2
			if i == 0 {
				score += 32
			}
		}
		if _, keyed := vertex.properties["id"]; keyed {
			score += 8
		}
	}
	for _, edge := range path.edges {
		if edge.quantified {
			score -= 4 + min(edge.traversal.Max, 32)
			if edge.traversal.Min == 0 {
				score--
			}
		}
		if bound[edge.alias] != 0 {
			score += 2
		}
	}
	return score
}

func (b *cypherMatchPlanBuilder) matchConjuncts(ref parser.NodeRef, out []parser.NodeRef) []parser.NodeRef {
	if ref.Kind == parser.NodeKindBinaryExpr && lexer.Kind(b.doc.BinaryExprs[ref.ID].Operator) == lexer.KindAnd {
		expr := b.doc.BinaryExprs[ref.ID]
		return b.matchConjuncts(expr.Right, b.matchConjuncts(expr.Left, out))
	}
	return append(out, ref)
}

// A literal or bound string equality on id is also a candidate restriction.
// Keep the original WHERE predicate for OPTIONAL MATCH and comparison semantics.
func (b *cypherMatchPlanBuilder) applyCypherAnchorFilters(stage *cypherMultiPathStage) {
	if stage.where.Kind != parser.NodeKindBinaryExpr {
		return
	}
	for _, ref := range b.matchConjuncts(stage.where, nil) {
		if ref.Kind != parser.NodeKindBinaryExpr {
			continue
		}
		expr := b.doc.BinaryExprs[ref.ID]
		if lexer.Kind(expr.Operator) != lexer.KindEquals {
			continue
		}
		alias, id, ok := b.cypherAnchorEquality(expr.Left, expr.Right)
		if !ok {
			alias, id, ok = b.cypherAnchorEquality(expr.Right, expr.Left)
		}
		if !ok {
			continue
		}
		for i := range stage.paths {
			for j := range stage.paths[i].vertices {
				vertex := &stage.paths[i].vertices[j]
				if vertex.alias != alias {
					continue
				}
				if vertex.properties == nil {
					vertex.properties = make(map[string]interface{}, 1)
				}
				if _, constrained := vertex.properties["id"]; !constrained {
					vertex.properties["id"] = id
				}
			}
		}
	}
}

func (b *cypherMatchPlanBuilder) cypherAnchorEquality(key, value parser.NodeRef) (string, string, bool) {
	if key.Kind != parser.NodeKindIdentifier {
		return "", "", false
	}
	property := b.doc.Identifiers[key.ID]
	if property.QualEnd <= property.QualStart || !strings.EqualFold(sourceSpan(b.src, property.Start, property.End), "id") {
		return "", "", false
	}
	text, ok := b.cypherStringValue(value)
	return strings.ToLower(sourceSpan(b.src, property.QualStart, property.QualEnd)), text, ok
}

func (b *cypherMatchPlanBuilder) cypherStringValue(value parser.NodeRef) (string, bool) {
	switch value.Kind {
	case parser.NodeKindIdentifier:
		argument := b.doc.Identifiers[value.ID]
		name := sourceSpan(b.src, argument.Start, argument.End)
		if argument.QualEnd > argument.QualStart || len(name) == 0 || name[0] != '$' && name[0] != '@' {
			return "", false
		}
	case parser.NodeKindString:
	default:
		return "", false
	}
	resolved, _, err := b.db.virtualExprValue(b.ctx, b.src, b.doc, value, virtualSQLRow{}, b.params, b.legacy)
	id, ok := resolved.(string)
	return id, ok && err == nil
}
