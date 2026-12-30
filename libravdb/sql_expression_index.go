package libravdb

import (
	"context"
	"strings"

	"github.com/xDarkicex/lexer"
	"github.com/xDarkicex/lexer/parser"
	"github.com/xDarkicex/libravdb/internal/optimizer"
	"github.com/xDarkicex/libravdb/internal/storage/singlefile"
)

func expressionField(key string) (string, string, bool) {
	fn, arg, ok := strings.Cut(key, "(")
	if !ok || (fn != "lower" && fn != "upper" && fn != "trim") || !strings.HasSuffix(arg, ")") {
		return "", "", false
	}
	return fn, strings.TrimSuffix(arg, ")"), true
}

func secondaryValue(m map[string]any, key string) (any, bool) {
	fn, col, expr := expressionField(key)
	if !expr {
		return recordMetadataValue(m, key)
	}
	v, ok := recordMetadataValue(m, col)
	if !ok || v == nil {
		return nil, false
	}
	result, err := applyScalar(fn, []any{v})
	if err != nil {
		return struct{}{}, true
	} // residual candidate for normal SQL error handling
	return result, true
}

// Return only candidates. evaluateVirtualSelectRows rechecks the original WHERE.
func (db *Database) expressionRows(ctx context.Context, col *Collection, doc *parser.QueryDoc, src []byte, ref parser.NodeRef, params *optimizer.ParameterSet, legacy QueryParams) ([]Record, bool, error) {
	native, ok := col.storage.(*singlefile.Collection)
	if !ok || epochFromContext(ctx) != nil || transactionFromContext(ctx) != nil || mixedGraphReadFrom(ctx) != nil || ref.Kind != parser.NodeKindBinaryExpr {
		return nil, false, nil
	}
	b := doc.BinaryExprs[ref.ID]
	if lexer.Kind(b.Operator) == lexer.KindAnd {
		if rows, used, err := db.expressionRows(ctx, col, doc, src, b.Left, params, legacy); used || err != nil {
			return rows, used, err
		}
		return db.expressionRows(ctx, col, doc, src, b.Right, params, legacy)
	}
	if lexer.Kind(b.Operator) != lexer.KindEquals || b.NullTest != parser.NullTestNone {
		return nil, false, nil
	}
	p := scalarPlan(ctx, doc)
	left, right := b.Left, b.Right
	if left.Kind != parser.NodeKindFunctionExpr || p.calls[left.ID].folded {
		left, right = right, left
	}
	if left.Kind != parser.NodeKindFunctionExpr {
		return nil, false, nil
	}
	f := doc.FunctionExprs[left.ID]
	if f.ArgsCount != 1 {
		return nil, false, nil
	}
	arg := doc.FunctionArgs[f.ArgsStart]
	if arg.Kind != parser.NodeKindIdentifier {
		return nil, false, nil
	}
	id := doc.Identifiers[arg.ID]
	expr := p.calls[left.ID].name + "(" + sourceSpan(src, id.Start, id.End) + ")"
	if _, _, valid := expressionField(expr); !valid {
		return nil, false, nil
	}
	switch right.Kind {
	case parser.NodeKindString:
	case parser.NodeKindIdentifier:
		v := doc.Identifiers[right.ID]
		if v.Start >= v.End || (src[v.Start] != '$' && src[v.Start] != '@') {
			return nil, false, nil
		}
	case parser.NodeKindFunctionExpr:
		if !p.calls[right.ID].folded {
			return nil, false, nil
		}
	default:
		return nil, false, nil
	}
	col.mu.RLock()
	var probe sqlIndexProbe
	for _, idx := range col.config.SQLIndexes {
		if idx.BM25 == nil && len(idx.Columns) == 1 && strings.EqualFold(idx.Columns[0], expr) {
			probe.field, probe.index = idx.Columns[0], idx.Name
			break
		}
	}
	col.mu.RUnlock()
	if probe.index == "" {
		return nil, false, nil
	}
	value, found, err := db.virtualExprValue(ctx, src, doc, right, virtualSQLRow{}, params, legacy)
	key, text := value.(string)
	if err != nil || !found || !text {
		return nil, false, nil
	}
	probe.SecondaryProbe = optimizer.SecondaryProbe{Domain: optimizer.ScalarString, Op: lexer.KindEquals, Keys: []string{key}}
	return col.readSecondary(ctx, &optimizer.PhysicalPlan{}, nil, native, [][]sqlIndexProbe{{probe}})
}
