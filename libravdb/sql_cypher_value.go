package libravdb

import (
	"context"
	"fmt"
	"maps"
	"reflect"
	"strings"
	"unicode/utf8"

	"github.com/xDarkicex/lexer"
	"github.com/xDarkicex/lexer/parser"
	"github.com/xDarkicex/libravdb/internal/optimizer"
)

type cypherExpressionSource interface {
	CypherExpressionParts(parser.NodeRef) (string, []parser.NodeRef)
	CypherUnwind(int32) (parser.NodeRef, parser.NodeRef)
}

type cypherValueContextKey struct{}

type cypherVertexValue struct {
	node   uint64
	fields map[string]interface{}
}

func cypherObject(value interface{}) (map[string]interface{}, bool) {
	switch object := value.(type) {
	case cypherVertexValue:
		return object.fields, true
	case map[string]interface{}:
		return object, true
	default:
		return nil, false
	}
}

type cypherPathValue struct {
	GraphPath
	nodes, relationships []interface{}
}

func cypherExpressionParts(doc *parser.QueryDoc, ref parser.NodeRef) (string, []parser.NodeRef) {
	if source, ok := any(doc).(cypherExpressionSource); ok {
		return source.CypherExpressionParts(ref)
	}
	return "", nil
}

func cypherIdentifierName(src []byte, doc *parser.QueryDoc, ref parser.NodeRef) string {
	id := doc.Identifiers[ref.ID]
	return sourceSpan(src, id.Start, id.End)
}

func cypherFunction(src []byte, doc *parser.QueryDoc, ref parser.NodeRef) (string, []parser.NodeRef) {
	if ref.Kind != parser.NodeKindFunctionExpr {
		return "", nil
	}
	fn := doc.FunctionExprs[ref.ID]
	if fn.HasWindow {
		return "", nil
	}
	name := strings.ToLower(sourceSpan(src, fn.NameStart, fn.NameEnd))
	switch name {
	case "nodes", "relationships", "length", "size", "type", "coalesce", "collect", "range", "keys", "head", "last", "tostring", "tointeger", "tofloat":
		return name, doc.FunctionArgs[fn.ArgsStart : fn.ArgsStart+fn.ArgsCount]
	default:
		return "", nil
	}
}

func cypherList(value interface{}) (reflect.Value, bool) {
	list := reflect.ValueOf(value)
	if list.Kind() != reflect.Slice && list.Kind() != reflect.Array {
		return reflect.Value{}, false
	}
	return list, list.Type().Elem().Kind() != reflect.Uint8
}

type cypherValueEvaluator struct {
	ctx    context.Context
	db     *Database
	src    []byte
	doc    *parser.QueryDoc
	params *optimizer.ParameterSet
	legacy QueryParams
	query  *cypherMultiPathQuery
}

func (e cypherValueEvaluator) value(ref parser.NodeRef, row virtualSQLRow) (interface{}, error) {
	value, _, err := e.db.virtualExprValue(e.ctx, e.src, e.doc, ref, row, e.params, e.legacy)
	if err != nil {
		return nil, err
	}
	return e.query.materializeCypherValue(value)
}

func (e cypherValueEvaluator) evaluate(ref parser.NodeRef, row virtualSQLRow) (interface{}, bool, error) {
	if op, args := cypherExpressionParts(e.doc, ref); op != "" {
		value, err := e.expression(op, args, row)
		return value, true, err
	}
	if name, args := cypherFunction(e.src, e.doc, ref); name != "" {
		value, err := e.function(name, args, row)
		return value, true, err
	}
	switch ref.Kind {
	case parser.NodeKindIdentifier:
		id := e.doc.Identifiers[ref.ID]
		name := sourceSpan(e.src, id.Start, id.End)
		if id.QualEnd == id.QualStart && name != "" && (name[0] == '$' || name[0] == '@') {
			if e.params != nil {
				if bound, found := e.params.Lookup(e.src, id.Start, id.End); found {
					return virtualScalarInterface(bound), true, nil
				}
			}
			return nil, true, fmt.Errorf("parameter %s is not bound", name)
		}
		if id.QualEnd > id.QualStart {
			qualifier := sourceSpan(e.src, id.QualStart, id.QualEnd)
			if scoped, ok := lookupVirtualMapValue(row.Values, qualifier); ok {
				if fields, ok := cypherObject(scoped); ok {
					return fields[name], true, nil
				}
				return nil, true, nil
			}
		} else if id.ResolvedKind != parser.ResolvedKindLiteral && name != "" && name[0] != '$' && name[0] != '@' {
			if value, ok := lookupVirtualMapValue(row.Values, name); ok {
				return value, true, nil
			}
			for _, scope := range virtualRowScopes(row) {
				if strings.EqualFold(scope.Alias, name) {
					return scope.Values, true, nil
				}
			}
		}
	case parser.NodeKindCaseExpr:
		value, err := e.caseValue(e.doc.CaseExprs[ref.ID], row)
		return value, true, err
	case parser.NodeKindInExpr:
		in := e.doc.InExprs[ref.ID]
		if !in.HasSubquery {
			input := []parser.NodeRef{in.ParamRef}
			if !in.IsParam {
				input = e.doc.Nodes[in.ListStart : in.ListStart+in.ListCount]
			}
			value, err := e.includes(in.Expr, input, in.IsParam, in.Not, row)
			return value, true, err
		}
	case parser.NodeKindUnaryExpr:
		un := e.doc.UnaryExprs[ref.ID]
		if lexer.Kind(un.Operator) == lexer.KindNot {
			value, err := e.value(un.Expr, row)
			if err != nil || value == nil {
				return nil, true, err
			}
			if b, ok := value.(bool); ok {
				return !b, true, nil
			}
			return nil, true, fmt.Errorf("NOT expects a boolean")
		}
	case parser.NodeKindBinaryExpr:
		be := e.doc.BinaryExprs[ref.ID]
		if be.NullTest != parser.NullTestNone {
			value, err := e.value(be.Left, row)
			return (value == nil) == (be.NullTest == parser.NullTestIsNull), true, err
		}
		if op := lexer.Kind(be.Operator); op == lexer.KindAnd || op == lexer.KindOr {
			value, err := e.logical(op, be, row)
			return value, true, err
		}
		switch lexer.Kind(be.Operator) {
		case lexer.KindEquals, lexer.KindNotEqual, lexer.KindLessThan, lexer.KindLessEqual,
			lexer.KindGreaterThan, lexer.KindGreaterEqual, lexer.KindPlus:
			value, err := e.compareOrAdd(be, row)
			return value, true, err
		}
	}
	return nil, false, nil
}

func (e cypherValueEvaluator) logical(op lexer.Kind, be parser.BinaryExpr, row virtualSQLRow) (interface{}, error) {
	left, err := e.value(be.Left, row)
	if err != nil {
		return nil, err
	}
	return threeValuedLogic(op == lexer.KindAnd, left, func() (interface{}, error) {
		return e.value(be.Right, row)
	})
}

func (e cypherValueEvaluator) function(name string, args []parser.NodeRef, row virtualSQLRow) (interface{}, error) {
	if name == "coalesce" {
		for _, arg := range args {
			if value, err := e.value(arg, row); err != nil || value != nil {
				return value, err
			}
		}
		return nil, nil
	}
	if name == "range" {
		return e.rangeValues(args, row)
	}
	if len(args) != 1 {
		return nil, fmt.Errorf("%s() expects one argument", name)
	}
	value, err := e.value(args[0], row)
	if err != nil || value == nil {
		return nil, err
	}
	switch name {
	case "head", "last":
		if list, ok := cypherList(value); ok {
			if list.Len() == 0 {
				return nil, nil
			}
			if name == "head" {
				return list.Index(0).Interface(), nil
			}
			return list.Index(list.Len() - 1).Interface(), nil
		}
	case "keys":
		return e.mapKeys(value)
	case "tostring", "tointeger", "tofloat":
		return cypherConvert(name, value)
	case "size":
		if s, ok := value.(string); ok {
			return int64(utf8.RuneCountInString(s)), nil
		}
		if list, ok := cypherList(value); ok {
			return int64(list.Len()), nil
		}
	case "type":
		if fields, ok := cypherObject(value); ok {
			return fields["edge_type"], nil
		}
	case "length":
		switch path := value.(type) {
		case GraphPath:
			return int64(len(path.EdgeTypes)), nil
		case cypherPathValue:
			return int64(len(path.EdgeTypes)), nil
		}
	case "nodes", "relationships":
		if path, ok := value.(cypherPathValue); ok {
			if name == "nodes" {
				return path.nodes, nil
			}
			return path.relationships, nil
		}
	}
	return nil, fmt.Errorf("%s() cannot use %T", name, value)
}

func (e cypherValueEvaluator) expression(op string, args []parser.NodeRef, row virtualSQLRow) (interface{}, error) {
	switch op {
	case "list":
		if err := e.query.chargeWork(len(args)); err != nil {
			return nil, err
		}
		values := make([]interface{}, len(args))
		for i, ref := range args {
			value, err := e.value(ref, row)
			if err != nil {
				return nil, err
			}
			values[i] = value
		}
		return values, nil
	case "map":
		if err := e.query.chargeWork(len(args) / 2); err != nil {
			return nil, err
		}
		fields := make(map[string]interface{}, len(args)/2)
		for i := 0; i < len(args); i += 2 {
			value, err := e.value(args[i+1], row)
			if err != nil {
				return nil, err
			}
			fields[cypherIdentifierName(e.src, e.doc, args[i])] = value
		}
		return fields, nil
	case "comprehension":
		return e.comprehension(args, row)
	case "starts", "ends", "contains", "regex", "concat":
		return e.stringOrListOperator(op, args, row)
	case "in", "not_in":
		return e.includes(args[0], args[1:], true, op == "not_in", row)
	case "property", "index", "slice":
		return e.subscript(op, args, row)
	default:
		return nil, fmt.Errorf("unsupported Cypher expression %q", op)
	}
}

func (e cypherValueEvaluator) includes(needle parser.NodeRef, input []parser.NodeRef, useList, negated bool, row virtualSQLRow) (interface{}, error) {
	value, err := e.value(needle, row)
	if err != nil {
		return nil, err
	}
	var list reflect.Value
	n := len(input)
	if useList {
		candidates, err := e.value(input[0], row)
		if err != nil || candidates == nil {
			return nil, err
		}
		var ok bool
		list, ok = cypherList(candidates)
		if !ok {
			return nil, fmt.Errorf("IN expects a list")
		}
		n = list.Len()
	}
	if err := e.query.chargeWork(n); err != nil {
		return nil, err
	}
	unknown := false
	for i := 0; i < n; i++ {
		var candidate interface{}
		if useList {
			candidate = list.Index(i).Interface()
		} else {
			candidate, err = e.value(input[i], row)
			if err != nil {
				return nil, err
			}
		}
		if equal, known := cypherEqual(value, candidate); !known {
			unknown = true
		} else if equal {
			return !negated, nil
		}
	}
	if unknown {
		return nil, nil
	}
	return negated, nil
}

func (e cypherValueEvaluator) comprehension(args []parser.NodeRef, row virtualSQLRow) (interface{}, error) {
	value, err := e.value(args[0], row)
	if err != nil || value == nil {
		return nil, err
	}
	list, ok := cypherList(value)
	if !ok {
		return nil, fmt.Errorf("list comprehension expects a list")
	}
	if err := e.query.chargeWork(list.Len()); err != nil {
		return nil, err
	}
	local := strings.ToLower(cypherIdentifierName(e.src, e.doc, args[1]))
	row.Values = maps.Clone(row.Values)
	if row.Values == nil {
		row.Values = make(map[string]interface{}, 1)
	}
	result := make([]interface{}, 0, list.Len())
	for i := 0; i < list.Len(); i++ {
		item := list.Index(i).Interface()
		row.Values[local] = item
		if args[2].Kind != parser.NodeKindUnknown {
			test, err := e.value(args[2], row)
			if err != nil {
				return nil, err
			}
			if match, _ := test.(bool); !match {
				continue
			}
		}
		if args[3].Kind != parser.NodeKindUnknown {
			item, err = e.value(args[3], row)
			if err != nil {
				return nil, err
			}
		}
		result = append(result, item)
	}
	return result, nil
}

func (e cypherValueEvaluator) subscript(op string, args []parser.NodeRef, row virtualSQLRow) (interface{}, error) {
	value, err := e.value(args[0], row)
	if err != nil || value == nil {
		return nil, err
	}
	if op == "property" {
		if fields, ok := cypherObject(value); ok {
			return fields[cypherIdentifierName(e.src, e.doc, args[1])], nil
		}
		return nil, fmt.Errorf("property access expects a map, node, or relationship")
	}
	if fields, ok := cypherObject(value); op == "index" && ok {
		key, err := e.value(args[1], row)
		if err != nil || key == nil {
			return nil, err
		}
		if name, ok := key.(string); ok {
			return fields[name], nil
		}
		return nil, fmt.Errorf("map subscript expects a string")
	}
	list, ok := cypherList(value)
	if !ok {
		return nil, fmt.Errorf("list subscript expects a list")
	}
	index := func(ref parser.NodeRef, fallback int) (int64, bool, error) {
		if ref.Kind == parser.NodeKindUnknown {
			return int64(fallback), true, nil
		}
		arg, err := e.value(ref, row)
		if err != nil || arg == nil {
			return 0, false, err
		}
		switch arg.(type) {
		case int, int64, int32, uint64:
		default:
			return 0, false, fmt.Errorf("list subscript expects an integer")
		}
		n, ok := toInt64(arg)
		if !ok {
			return 0, false, fmt.Errorf("list subscript is out of range")
		}
		if n < 0 {
			n += int64(list.Len())
		}
		return n, true, nil
	}
	lo, valid, err := index(args[1], 0)
	if err != nil || !valid {
		return nil, err
	}
	n := int64(list.Len())
	if op == "index" {
		if lo < 0 || lo >= n {
			return nil, nil
		}
		return list.Index(int(lo)).Interface(), nil
	}
	hi, valid, err := index(args[2], list.Len())
	if err != nil || !valid {
		return nil, err
	}
	lo, hi = min(max(0, lo), n), min(max(0, hi), n)
	hi = max(lo, hi)
	if err := e.query.chargeWork(int(hi - lo)); err != nil {
		return nil, err
	}
	out := make([]interface{}, hi-lo)
	for i := range out {
		out[i] = list.Index(int(lo) + i).Interface()
	}
	return out, nil
}

func publicCypherValue(value interface{}) (interface{}, bool) {
	switch value := value.(type) {
	case cypherVertexValue:
		return value.fields, true
	case cypherPathValue:
		return value.GraphPath, true
	case []interface{}:
		var result []interface{}
		for i, item := range value {
			if converted, changed := publicCypherValue(item); changed {
				if result == nil {
					result = append(make([]interface{}, 0, len(value)), value...)
				}
				result[i] = converted
			}
		}
		if result != nil {
			return result, true
		}
	case map[string]interface{}:
		var result map[string]interface{}
		for key, item := range value {
			if converted, changed := publicCypherValue(item); changed {
				if result == nil {
					result = maps.Clone(value)
				}
				result[key] = converted
			}
		}
		if result != nil {
			return result, true
		}
	}
	return value, false
}

func (q *cypherMultiPathQuery) enableCypherValues() {
	q.ctx = context.WithValue(q.ctx, cypherMatchPropertyScopeKey{}, true)
	q.ctx = context.WithValue(q.ctx, cypherValueContextKey{}, q)
	for _, fn := range q.doc.FunctionExprs {
		name := sourceSpan(q.src, fn.NameStart, fn.NameEnd)
		if strings.EqualFold(name, "nodes") || strings.EqualFold(name, "relationships") {
			q.pathDetails = true
		}
	}
	if q.pathDetails || len(q.doc.FunctionExprs) != 0 {
		q.kindNames = newExecutor(q.db).graphEdgeKindNames()
	}
}

func (q *cypherMultiPathQuery) testPredicate(ref parser.NodeRef, row virtualSQLRow) (bool, error) {
	value, _, err := q.db.virtualExprValue(q.ctx, q.src, q.doc, ref, row, q.params, q.legacy)
	if err != nil || value == nil {
		return false, err
	}
	if b, ok := value.(bool); ok {
		return b, nil
	}
	return false, fmt.Errorf("predicate in Cypher WHERE expects a boolean")
}

func (b *cypherMatchPlanBuilder) addUnwind(expr, alias parser.NodeRef) error {
	if err := b.validateScalar(expr, "UNWIND"); err != nil {
		return err
	}
	name := strings.ToLower(cypherIdentifierName(b.src, b.doc, alias))
	if b.scope[name] != 0 {
		return newSQLError(SQLErrorUndefinedColumn, "42703", fmt.Errorf("UNWIND alias %q is already bound", name))
	}
	kind := cypherScalarAlias
	if b.valueKind(expr) == cypherVertexListAlias {
		kind = cypherVertexAlias
	}
	b.scope[name] = kind
	b.stages = append(b.stages, cypherMultiPathStage{unwind: &cypherWithProjection{name: name, expr: expr, kind: kind}})
	return nil
}

func (q *cypherMultiPathQuery) runUnwind(stage int, unwind cypherWithProjection) error {
	row := q.bindingRow(q.binding)
	value, _, err := q.db.virtualExprValue(q.ctx, q.src, q.doc, unwind.expr, row, q.params, q.legacy)
	if err != nil || value == nil {
		return err
	}
	value, err = q.materializeCypherValue(value)
	if err != nil {
		return err
	}
	list, ok := cypherList(value)
	if !ok {
		return q.emitUnwind(stage, unwind, value)
	}
	if err := q.chargeWork(list.Len()); err != nil {
		return err
	}
	for i := 0; i < list.Len(); i++ {
		if err := q.emitUnwind(stage, unwind, list.Index(i).Interface()); err != nil {
			return err
		}
	}
	return nil
}

func (b *cypherMatchPlanBuilder) valueKind(ref parser.NodeRef) cypherMatchAlias {
	if ref.Kind == parser.NodeKindIdentifier {
		id := b.doc.Identifiers[ref.ID]
		if id.QualEnd == id.QualStart {
			if kind := b.scope[strings.ToLower(sourceSpan(b.src, id.Start, id.End))]; kind != 0 {
				return kind
			}
		}
	}
	if name, _ := cypherFunction(b.src, b.doc, ref); name == "nodes" {
		return cypherVertexListAlias
	}
	op, args := cypherExpressionParts(b.doc, ref)
	switch op {
	case "index", "slice":
		if b.valueKind(args[0]) == cypherVertexListAlias {
			if op == "index" {
				return cypherVertexAlias
			}
			return cypherVertexListAlias
		}
	case "comprehension":
		projection := args[3]
		if projection.Kind == parser.NodeKindUnknown || projection.Kind == parser.NodeKindIdentifier &&
			b.doc.Identifiers[projection.ID].QualStart == b.doc.Identifiers[projection.ID].QualEnd &&
			strings.EqualFold(cypherIdentifierName(b.src, b.doc, projection), cypherIdentifierName(b.src, b.doc, args[1])) {
			if b.valueKind(args[0]) == cypherVertexListAlias {
				return cypherVertexListAlias
			}
		}
	}
	return cypherScalarAlias
}

func (q *cypherMultiPathQuery) bindCypherVertex(binding *cypherMatchBinding, name string, value interface{}) {
	node, ok := value.(cypherVertexValue)
	if !ok {
		binding.setCypherValue(name, nil)
		return
	}
	binding.nodes[name], binding.vertices[name] = node.node, q.records[node.node]
}

func (q *cypherMultiPathQuery) emitUnwind(i int, unwind cypherWithProjection, value interface{}) error {
	if unwind.kind != cypherVertexAlias || value == nil {
		return q.withCypherValue(unwind.name, value, func() error { return q.advanceStage(i) })
	}
	q.bindCypherVertex(&q.binding, unwind.name, value)
	defer delete(q.binding.nodes, unwind.name)
	defer delete(q.binding.vertices, unwind.name)
	return q.advanceStage(i)
}

func (q *cypherMultiPathQuery) kindName(kind uint8) string {
	return graphPathEdgeName(q.kindNames, kind)
}

func (q *cypherMultiPathQuery) bindingRow(binding cypherMatchBinding) virtualSQLRow {
	row := q.db.cypherBindingRowWithKinds(binding, q.vectorName, q.kindNames)
	q.annotateMixedGraphRow(&row)
	q.bindIntegers(&row, len(virtualRowScopes(binding.base)))
	return row
}

func groupedCypherQuery(ctx context.Context) *cypherMultiPathQuery {
	if ctx == nil {
		return nil
	}
	query, _ := ctx.Value(cypherValueContextKey{}).(*cypherMultiPathQuery)
	return query
}

func (q *cypherMultiPathQuery) materializeCypherValue(value interface{}) (interface{}, error) {
	if raw, ok := value.(sqlLazyJSONValue); ok {
		if err := q.chargeWork((len(raw.raw) + 255) / 256); err != nil {
			return nil, err
		}
	}
	return materializeSQLJSONValue(value), nil
}
