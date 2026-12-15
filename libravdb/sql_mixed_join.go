package libravdb

import (
	"context"
	"strings"

	"github.com/xDarkicex/lexer"
	"github.com/xDarkicex/lexer/parser"
)

// mixedJoinLookup narrows a plain qualified equality to candidate positions.
// Positions stay in source order for duplicate keys and outer join tracking.
// The ordinary ON evaluator remains authoritative for every candidate.
type mixedJoinLookup struct {
	alias, column string
	positions     map[string][]int
}

func (m *mixedJoinLookup) matches(row virtualSQLRow) []int {
	value, ok := row.lookupQualified(m.alias, m.column)
	if !ok || value == nil {
		return nil
	}
	return m.positions[recordMetaToString(value)]
}

func indexMixedJoin(ctx context.Context, src []byte, doc *parser.QueryDoc, join *parser.JoinClause, left, right []virtualSQLRow) (*mixedJoinLookup, error) {
	runtime := mixedGraphReadFrom(ctx)
	if runtime == nil || len(left) < 2 || len(right) < 2 || join.Type == parser.JoinCross || join.OnExpr.Kind != parser.NodeKindBinaryExpr || groupedCypherQuery(ctx) != nil {
		return nil, nil
	}
	expr := doc.BinaryExprs[join.OnExpr.ID]
	if lexer.Kind(expr.Operator) != lexer.KindEquals || expr.NullTest != parser.NullTestNone || expr.Left.Kind != parser.NodeKindIdentifier || expr.Right.Kind != parser.NodeKindIdentifier {
		return nil, nil
	}
	key := func(ref parser.NodeRef) (string, string) {
		id := doc.Identifiers[ref.ID]
		name := sourceSpan(src, id.Start, id.End)
		// The virtual evaluator also represents literals and parameters as identifiers.
		if id.QualEnd <= id.QualStart || name == "" || strings.ContainsAny(name, "$@[") || strings.EqualFold(name, "true") || strings.EqualFold(name, "false") || strings.EqualFold(name, "null") {
			return "", ""
		}
		return sourceSpan(src, id.QualStart, id.QualEnd), name
	}
	leftAlias, leftKey := key(expr.Left)
	rightAlias, rightKey := key(expr.Right)
	if leftAlias == "" || rightAlias == "" || strings.EqualFold(leftAlias, rightAlias) || len(right[0].Scopes) != 1 {
		return nil, nil
	}
	if strings.EqualFold(leftAlias, right[0].Scopes[0].Alias) {
		leftAlias, rightAlias, leftKey, rightKey = rightAlias, leftAlias, rightKey, leftKey
	}
	if !strings.EqualFold(rightAlias, right[0].Scopes[0].Alias) {
		return nil, nil
	}
	// Only use disjoint, unambiguous scopes. Correlated and shadowed
	// bindings need the full merged row to resolve their references.
	for _, row := range left {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		for _, scope := range row.Scopes {
			if strings.EqualFold(rightAlias, scope.Alias) {
				return nil, nil
			}
		}
	}
	for _, row := range right {
		if len(row.Scopes) != 1 || !strings.EqualFold(rightAlias, row.Scopes[0].Alias) {
			return nil, nil
		}
	}
	if err := runtime.charge(ctx, len(right)); err != nil {
		return nil, err
	}
	lookup := &mixedJoinLookup{alias: leftAlias, column: leftKey, positions: make(map[string][]int, len(right))}
	for j, row := range right {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if value, ok := row.lookupQualified(rightAlias, rightKey); ok && value != nil {
			k := recordMetaToString(value)
			lookup.positions[k] = append(lookup.positions[k], j)
		}
	}
	return lookup, nil
}
