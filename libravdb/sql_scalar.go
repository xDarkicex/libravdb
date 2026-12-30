package libravdb

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"strings"
	"unicode/utf8"

	"github.com/xDarkicex/lexer"
	"github.com/xDarkicex/lexer/parser"
	"github.com/xDarkicex/libravdb/internal/catalog"
	"github.com/xDarkicex/libravdb/internal/optimizer"
)

type scalarSpec struct {
	min, max int
	result   uint16
}

var relationalFunctions = map[string]scalarSpec{
	"trigram_similarity": {2, 2, catalog.TypeFloat},
	"levenshtein":        {2, 2, catalog.TypeBigInt},
	"fuzzy_match":        {2, 3, catalog.TypeBool},
	"random":             {0, 0, catalog.TypeFloat},
	"lower":              {1, 1, catalog.TypeString}, "upper": {1, 1, catalog.TypeString}, "trim": {1, 2, catalog.TypeString},
	"length": {1, 1, catalog.TypeBigInt}, "substr": {2, 3, catalog.TypeString}, "substring": {2, 3, catalog.TypeString},
	"replace": {3, 3, catalog.TypeString}, "coalesce": {1, math.MaxInt, 0}, "nullif": {2, 2, 0},
	"abs": {1, 1, 0}, "round": {1, 2, catalog.TypeFloat}, "ceil": {1, 1, catalog.TypeFloat}, "floor": {1, 1, catalog.TypeFloat},
}

func scalarArithmetic(op uint8) bool {
	switch lexer.Kind(op) {
	case lexer.KindPlus, lexer.KindDash, lexer.KindAsterisk, lexer.KindSlash, lexer.KindPercent:
		return true
	}
	return false
}

// Keep the parser's expression tree. Resolve function names and arity once
// per statement, indexed by the parser's function IDs. Scope bindings to this
// document so recursive queries never reuse another statement's arguments.
type scalarProgram struct {
	doc        *parser.QueryDoc
	calls      []scalarBinding
	sampleSeed *uint64
}
type scalarBinding struct {
	name   string
	folded bool
	value  any
}
type scalarProgramKey struct{}

func scalarPlan(ctx context.Context, doc *parser.QueryDoc) *scalarProgram {
	p, _ := ctx.Value(scalarProgramKey{}).(*scalarProgram)
	if p != nil && p.doc == doc {
		return p
	}
	return nil
}

func usesRelationalScalars(src []byte, doc *parser.QueryDoc) bool {
	for _, f := range doc.FunctionExprs {
		if _, ok := relationalFunctions[strings.ToLower(sourceSpan(src, f.NameStart, f.NameEnd))]; ok {
			return true
		}
	}
	return usesScalarArithmetic(doc)
}

func usesScalarArithmetic(doc *parser.QueryDoc) bool {
	for _, b := range doc.BinaryExprs {
		if scalarArithmetic(b.Operator) {
			return true
		}
	}
	for _, u := range doc.UnaryExprs {
		if scalarArithmetic(u.Operator) {
			return true
		}
	}
	return false
}

func prepareScalars(ctx context.Context, src []byte, doc *parser.QueryDoc, params *optimizer.ParameterSet, mutation bool) (context.Context, error) {
	p := &scalarProgram{doc: doc, calls: make([]scalarBinding, len(doc.FunctionExprs))}
	for i, f := range doc.FunctionExprs {
		name := strings.ToLower(sourceSpan(src, f.NameStart, f.NameEnd))
		spec, ok := relationalFunctions[name]
		if !ok {
			if mutation && name != "now" && !functionNodeHasJSON(src, doc, parser.NodeRef{Kind: parser.NodeKindFunctionExpr, ID: int32(i)}) {
				return ctx, fmt.Errorf("unsupported mutation function %q", name)
			}
			continue
		}
		if name == "random" && f.ArgsCount == 1 && !mutation && !f.HasWindow && len(doc.SelectStmts) == 1 {
			stmt := &doc.SelectStmts[0]
			if stmt.OrderBy.Kind == parser.NodeKindFunctionExpr && int(stmt.OrderBy.ID) == i && len(stmt.OrderTerms) == 1 &&
				stmt.FromTable.Kind == parser.NodeKindTableExpr && len(stmt.Joins) == 0 && len(stmt.GroupBy) == 0 && !virtualSelectHasAggregate(doc, stmt) && !virtualSelectHasWindow(doc, stmt) {
				seed, err := optimizer.ResolveSampleSeed(doc, src, doc.FunctionArgs[f.ArgsStart], params)
				if err != nil {
					return ctx, err
				}
				p.sampleSeed = &seed
				continue
			}
		}
		if f.HasWindow || int(f.ArgsCount) < spec.min || int(f.ArgsCount) > spec.max {
			return ctx, fmt.Errorf("invalid arguments for %s", name)
		}
		call := &p.calls[i]
		call.name = name
		// Hoist e.g. LOWER($query) outside the row loop. Keep failures lazy
		// for arguments in unreachable CASE and COALESCE branches.
		if f.ArgsCount == 1 && name != "coalesce" {
			arg := doc.FunctionArgs[f.ArgsStart]
			var value any
			switch arg.Kind {
			case parser.NodeKindIdentifier:
				id := doc.Identifiers[arg.ID]
				if id.Start < id.End && (src[id.Start] == '$' || src[id.Start] == '@') {
					if v, ok := params.Lookup(src, id.Start, id.End); ok {
						value = virtualScalarInterface(v)
					}
				}
			case parser.NodeKindString:
				lit := doc.Strings[arg.ID]
				value = strings.ReplaceAll(sourceSpan(src, lit.Start+1, lit.End-1), "''", "'")
			}
			if value != nil {
				if v, err := applyScalar(name, []any{value}); err == nil {
					call.value = v
					call.folded = true
				}
			}
		}
	}
	for _, id := range doc.Identifiers {
		if id.Start < id.End && (src[id.Start] == '$' || src[id.Start] == '@') {
			if _, ok := params.Lookup(src, id.Start, id.End); !ok {
				return ctx, fmt.Errorf("missing parameter %s", src[id.Start:id.End])
			}
		}
	}
	return context.WithValue(ctx, scalarProgramKey{}, p), nil
}

// COALESCE is lazy. All remaining functions have at most three arguments.
func (db *Database) scalarCall(ctx context.Context, src []byte, doc *parser.QueryDoc, ref parser.NodeRef, row virtualSQLRow, params *optimizer.ParameterSet, legacy QueryParams, name string) (any, bool, error) {
	f := doc.FunctionExprs[ref.ID]

	var args [3]any
	for i, arg := range doc.FunctionArgs[f.ArgsStart : f.ArgsStart+f.ArgsCount] {
		value, _, err := db.virtualExprValue(ctx, src, doc, arg, row, params, legacy)
		if err != nil {
			return nil, false, err
		}
		if name == "coalesce" {
			if value != nil {
				return value, true, nil
			}
			continue
		}
		if value == nil && name != "nullif" {
			return nil, true, nil
		}
		args[i] = value
	}
	v, err := applyScalar(name, args[:min(3, int(f.ArgsCount))])
	return v, err == nil, err
}

func applyScalar(name string, args []any) (any, error) {
	switch name {
	case "random":
		return rand.Float64(), nil
	case "coalesce":
		return nil, nil
	case "nullif":
		if sqlValueEqual(args[0], args[1]) {
			return nil, nil
		}
		return args[0], nil
	case "abs", "ceil", "floor", "round":
		if name == "abs" {
			if n, ok := toInt64(args[0]); ok {
				if n == math.MinInt64 {
					if x, isFloat := args[0].(float64); isFloat {
						return math.Abs(x), nil
					}
					return nil, fmt.Errorf("ABS integer overflow")
				}
				if n < 0 {
					n = -n
				}
				return n, nil
			}
		}
		x, ok := toFloat(args[0])
		if !ok {
			return nil, fmt.Errorf("%s expects a number", name)
		}
		switch name {
		case "abs":
			return math.Abs(x), nil
		case "ceil":
			return math.Ceil(x), nil
		case "floor":
			return math.Floor(x), nil
		default:
			if len(args) == 1 {
				return math.Round(x), nil
			}
			digits, ok := toInt64(args[1])
			if !ok || digits < -308 || digits > 308 {
				return nil, fmt.Errorf("invalid ROUND precision")
			}
			scale := math.Pow10(int(digits))
			if math.IsInf(x*scale, 0) {
				return x, nil
			}
			return math.Round(x*scale) / scale, nil
		}
	}
	text, ok := args[0].(string)
	if !ok {
		return nil, fmt.Errorf("%s expects text", name)
	}
	switch name {
	case "trigram_similarity", "levenshtein", "fuzzy_match":
		return fuzzyScalar(name, text, args)
	case "lower":
		return strings.ToLower(text), nil
	case "upper":
		return strings.ToUpper(text), nil
	case "length":
		return int64(utf8.RuneCountInString(text)), nil
	case "trim":
		if len(args) == 1 {
			return strings.Trim(text, " "), nil
		}
		cut, ok := args[1].(string)
		if !ok {
			return nil, fmt.Errorf("TRIM expects text")
		}
		return strings.Trim(text, cut), nil
	case "replace":
		old, ok := args[1].(string)
		replacement, valid := args[2].(string)
		if !ok || !valid {
			return nil, fmt.Errorf("REPLACE expects text")
		}
		if old == "" {
			return text, nil
		}
		return strings.ReplaceAll(text, old, replacement), nil
	case "substr", "substring":
		start, ok := toInt64(args[1])
		if !ok {
			return nil, fmt.Errorf("SUBSTR expects an integer position")
		}
		end := int64(math.MaxInt64)
		if len(args) == 3 {
			count, ok := toInt64(args[2])
			if !ok || count < 0 {
				return nil, fmt.Errorf("invalid SUBSTR length")
			}
			if start <= math.MaxInt64-count {
				end = start + count
			}
		}
		// SQL positions start at one. Count Unicode characters without allocating a rune slice.
		lo := len(text)
		pos := int64(1)
		for offset := range text {
			if pos >= end {
				return text[min(lo, offset):offset], nil
			}
			if pos >= start && lo == len(text) {
				lo = offset
			}
			pos++
		}
		return text[lo:], nil
	}
	return nil, fmt.Errorf("unsupported function %q", name)
}

// A literal ID equality in a conjunction can restrict the input before
// evaluating expressions. Always recheck the full predicate on the candidate.
func scalarPointID(doc *parser.QueryDoc, src []byte, ref parser.NodeRef, params *optimizer.ParameterSet) (string, bool) {
	if ref.Kind != parser.NodeKindBinaryExpr {
		return "", false
	}
	b := doc.BinaryExprs[ref.ID]
	if lexer.Kind(b.Operator) == lexer.KindAnd {
		if id, ok := scalarPointID(doc, src, b.Left, params); ok {
			return id, true
		}
		return scalarPointID(doc, src, b.Right, params)
	}
	if lexer.Kind(b.Operator) != lexer.KindEquals || b.Left.Kind != parser.NodeKindIdentifier || b.NullTest != parser.NullTestNone {
		return "", false
	}
	id := doc.Identifiers[b.Left.ID]
	if !strings.EqualFold(sourceSpan(src, id.Start, id.End), "id") {
		return "", false
	}
	switch b.Right.Kind {
	case parser.NodeKindString:
		s := doc.Strings[b.Right.ID]
		return strings.ReplaceAll(sourceSpan(src, s.Start+1, s.End-1), "''", "'"), true
	case parser.NodeKindIdentifier:
		v := doc.Identifiers[b.Right.ID]
		if v.Start < v.End && (src[v.Start] == '$' || src[v.Start] == '@') {
			if val, ok := params.Lookup(src, v.Start, v.End); ok && val.Kind == optimizer.ScalarString {
				return string(val.BytesData), true
			}
		}
	}
	return "", false
}

func scalarPoint(ctx context.Context, col *Collection, doc *parser.QueryDoc, src []byte, where parser.NodeRef, params *optimizer.ParameterSet) ([]Record, bool, error) {
	if epochFromContext(ctx) != nil || transactionFromContext(ctx) != nil {
		return nil, false, nil
	}
	id, ok := scalarPointID(doc, src, where, params)
	if !ok {
		return nil, false, nil
	}
	r, err := col.Get(ctx, id)
	if tracker := sqlTrackerFromContext(ctx); tracker != nil {
		tracker.indexHits++
		if p := tracker.executor.explain; p != nil && p.Strategy == "scalar_select" {
			p.Strategy = "primary_key_lookup"
			p.Index = "PRIMARY"
			p.Collection = col.name
		}
	}
	if errors.Is(err, ErrRecordNotFound) {
		return nil, true, nil
	}
	if err != nil {
		return nil, true, err
	}
	trackSQLRowsExamined(ctx, 1)
	return []Record{r}, true, nil
}
