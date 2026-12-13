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
			score -= 4
		}
		if bound[edge.alias] != 0 {
			score += 2
		}
	}
	return score
}

func (b *cypherMatchPlanBuilder) matchConjuncts(ref parser.NodeRef, out []parser.NodeRef) []parser.NodeRef {
	expr := b.doc.BinaryExprs[ref.ID]
	if lexer.Kind(expr.Operator) == lexer.KindAnd {
		return b.matchConjuncts(expr.Right, b.matchConjuncts(expr.Left, out))
	}
	return append(out, ref)
}
