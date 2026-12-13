package libravdb

import (
	"context"
	"fmt"

	"github.com/xDarkicex/lexer"
	"github.com/xDarkicex/lexer/parser"
	"github.com/xDarkicex/libravdb/internal/optimizer"
)

// SQL and Cypher both keep null through logical expressions until the
// predicate boundary, where only true accepts a row.
func threeValuedLogic(and bool, left interface{}, right func() (interface{}, error)) (interface{}, error) {
	decisive := !and
	if b, ok := left.(bool); ok && b == decisive {
		return b, nil
	}
	value, err := right()
	if err != nil {
		return nil, err
	}
	if b, ok := value.(bool); ok && b == decisive {
		return b, nil
	}
	if left == nil || value == nil {
		return nil, nil
	}
	if _, ok := left.(bool); !ok {
		return nil, fmt.Errorf("logical operator expects booleans")
	}
	if _, ok := value.(bool); !ok {
		return nil, fmt.Errorf("logical operator expects booleans")
	}
	return and, nil
}

// evaluateComposedPredicate retains unknown until the mixed SQL predicate or
// projection consumes it. Native Cypher handles these operators in its value
// evaluator before reaching this function.
func (db *Database) evaluateComposedPredicate(ctx context.Context, src []byte, doc *parser.QueryDoc, ref parser.NodeRef, row virtualSQLRow, params *optimizer.ParameterSet, legacy QueryParams) (interface{}, bool, error) {
	evaluate := func(ref parser.NodeRef) (interface{}, error) {
		value, _, err := db.virtualExprValue(ctx, src, doc, ref, row, params, legacy)
		return value, err
	}
	switch ref.Kind {
	case parser.NodeKindIdentifier:
		value, err := evaluate(ref)
		return value, true, err
	case parser.NodeKindUnaryExpr:
		unary := doc.UnaryExprs[ref.ID]
		if lexer.Kind(unary.Operator) == lexer.KindNot {
			value, err := evaluate(unary.Expr)
			if err != nil || value == nil {
				return nil, true, err
			}
			b, ok := value.(bool)
			if !ok {
				return nil, true, fmt.Errorf("NOT expects a boolean")
			}
			return !b, true, nil
		}
	case parser.NodeKindBetweenExpr:
		between := doc.BetweenExprs[ref.ID]
		value, err := evaluate(between.Expr)
		if err != nil || value == nil {
			return nil, true, err
		}
		lower, err := evaluate(between.Lower)
		if err != nil {
			return nil, true, err
		}
		var above interface{}
		if lower != nil {
			above = compareVirtualValues(value, lower) >= 0
		}
		result, err := threeValuedLogic(true, above, func() (interface{}, error) {
			upper, err := evaluate(between.Upper)
			if err != nil || upper == nil {
				return nil, err
			}
			return compareVirtualValues(value, upper) <= 0, nil
		})
		if result != nil && between.Not {
			result = !result.(bool)
		}
		return result, true, err
	case parser.NodeKindInExpr:
		result, err := db.mixedSQLMembership(ctx, src, doc, doc.InExprs[ref.ID], row, params, legacy)
		return result, true, err
	}
	return nil, false, nil
}

func (db *Database) mixedSQLMembership(ctx context.Context, src []byte, doc *parser.QueryDoc, in parser.InExpr, row virtualSQLRow, params *optimizer.ParameterSet, legacy QueryParams) (interface{}, error) {
	value, _, err := db.virtualExprValue(ctx, src, doc, in.Expr, row, params, legacy)
	if err != nil {
		return nil, err
	}
	unknown := false
	matches := func(candidate interface{}) bool {
		if candidate == nil || value == nil {
			unknown = true
			return false
		}
		return sqlValueEqual(value, candidate)
	}
	switch {
	case in.HasSubquery:
		rows, _, err := db.virtualSubqueryRows(ctx, src, doc, in.Subquery, row, params, legacy)
		if err != nil {
			return nil, err
		}
		for _, candidate := range rows {
			item, _ := firstVirtualValue(candidate, nil)
			if matches(item) {
				return !in.Not, nil
			}
		}
	case in.IsParam:
		parameter, ok, err := db.virtualExprValue(ctx, src, doc, in.ParamRef, row, params, legacy)
		if err != nil {
			return nil, err
		}
		if !ok {
			return nil, fmt.Errorf("IN expects list parameter; parameter is not bound")
		}
		if parameter == nil {
			return nil, nil
		}
		items, err := virtualInParameterValues(parameter)
		if err != nil {
			return nil, err
		}
		for _, item := range items {
			if matches(item) {
				return !in.Not, nil
			}
		}
	default:
		for i := int32(0); i < in.ListCount; i++ {
			item, _, err := db.virtualExprValue(ctx, src, doc, doc.Nodes[in.ListStart+i], row, params, legacy)
			if err != nil {
				return nil, err
			}
			if matches(item) {
				return !in.Not, nil
			}
		}
	}
	if unknown {
		return nil, nil
	}
	return in.Not, nil
}
