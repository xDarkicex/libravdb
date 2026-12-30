package libravdb

import (
	"context"
	"strings"

	"github.com/xDarkicex/lexer"
	"github.com/xDarkicex/lexer/parser"
	"github.com/xDarkicex/libravdb/internal/optimizer"
	"github.com/xDarkicex/libravdb/internal/storage/singlefile"
)

func trigramColumn(key string) (string, bool) {
	fn, col, ok := expressionField(key)
	return col, ok && fn == "trigram"
}

// Positive similarity requires at least one shared trigram. Use the union
// of those postings as a superset, then recheck the exact score.
func (db *Database) trigramRows(ctx context.Context, col *Collection, doc *parser.QueryDoc, src []byte, left, right parser.NodeRef, params *optimizer.ParameterSet, legacy QueryParams) ([]Record, bool, error) {
	if left.Kind != parser.NodeKindFunctionExpr || scalarPlan(ctx, doc).calls[left.ID].name != "trigram_similarity" {
		return nil, false, nil
	}
	f := doc.FunctionExprs[left.ID]
	arg, q := doc.FunctionArgs[f.ArgsStart], doc.FunctionArgs[f.ArgsStart+1]
	if arg.Kind != parser.NodeKindIdentifier {
		return nil, false, nil
	}
	id := doc.Identifiers[arg.ID]
	probe := col.expressionProbe("trigram(" + sourceSpan(src, id.Start, id.End) + ")")
	if probe.index == "" {
		return nil, false, nil
	}
	constant := func(ref parser.NodeRef) (any, bool) {
		switch ref.Kind {
		case parser.NodeKindNumber, parser.NodeKindString:
		case parser.NodeKindIdentifier:
			v := doc.Identifiers[ref.ID]
			if v.Start >= v.End || (src[v.Start] != '$' && src[v.Start] != '@') {
				return nil, false
			}
		default:
			return nil, false
		}
		v, ok, err := db.virtualExprValue(ctx, src, doc, ref, virtualSQLRow{}, params, legacy)
		return v, ok && err == nil
	}
	limit, ok := constant(right)
	threshold, valid := toFloat(limit)
	if !ok || !valid || !(threshold > 0) {
		return nil, false, nil
	}
	value, ok := constant(q)
	text, valid := value.(string)
	if !ok || !valid {
		return nil, false, nil
	}
	probe.Domain, probe.Op = optimizer.ScalarString, lexer.KindEquals
	for gram := range trigrams(text) {
		probe.Keys = append(probe.Keys, gram)
	}
	if len(probe.Keys) == 0 {
		return nil, false, nil
	}
	native := col.storage.(*singlefile.Collection)
	return col.readSecondary(ctx, &optimizer.PhysicalPlan{}, nil, native, [][]sqlIndexProbe{{probe}})
}

func expressionField(key string) (string, string, bool) {
	fn, arg, ok := strings.Cut(key, "(")
	if !ok || (fn != "lower" && fn != "upper" && fn != "trim" && fn != "trigram") || !strings.HasSuffix(arg, ")") {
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
	if b.NullTest != parser.NullTestNone {
		return nil, false, nil
	}
	if lexer.Kind(b.Operator) == lexer.KindGreaterEqual || lexer.Kind(b.Operator) == lexer.KindGreaterThan {
		return db.trigramRows(ctx, col, doc, src, b.Left, b.Right, params, legacy)
	}
	if lexer.Kind(b.Operator) != lexer.KindEquals {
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
	probe := col.expressionProbe(expr)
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

func (col *Collection) expressionProbe(expr string) sqlIndexProbe {
	col.mu.RLock()
	var probe sqlIndexProbe
	for _, idx := range col.config.SQLIndexes {
		if idx.BM25 == nil && len(idx.Columns) == 1 && strings.EqualFold(idx.Columns[0], expr) {
			probe.field, probe.index = idx.Columns[0], idx.Name
			break
		}
	}
	col.mu.RUnlock()
	return probe
}
