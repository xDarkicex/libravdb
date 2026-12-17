package libravdb

import (
	"fmt"
	"math"
	"reflect"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"github.com/xDarkicex/lexer"
	"github.com/xDarkicex/lexer/parser"
)

func cypherScalarArity(name string, args int) bool {
	switch name {
	case "", "collect":
		return false
	case "coalesce":
		return args > 0
	case "range":
		return args == 2 || args == 3
	default:
		return args == 1
	}
}

func cypherCaseOperand(choice parser.CaseExpr) parser.NodeRef {
	if simple, ok := any(choice).(interface{ CaseOperand() parser.NodeRef }); ok {
		return simple.CaseOperand()
	}
	return parser.NodeRef{}
}

func (e cypherValueEvaluator) caseValue(choice parser.CaseExpr, row virtualSQLRow) (interface{}, error) {
	operand := cypherCaseOperand(choice)
	var input interface{}
	if operand.Kind != parser.NodeKindUnknown {
		var err error
		input, err = e.value(operand, row)
		if err != nil {
			return nil, err
		}
	}
	for _, branch := range e.doc.CaseWhens[choice.WhensStart : choice.WhensStart+choice.WhensCount] {
		test, err := e.value(branch.Condition, row)
		if err != nil {
			return nil, err
		}
		match, _ := test.(bool)
		if operand.Kind != parser.NodeKindUnknown {
			match, _ = cypherEqual(input, test)
		}
		if match {
			return e.value(branch.Value, row)
		}
	}
	if choice.HasElse {
		return e.value(choice.Else, row)
	}
	return nil, nil
}

// cypherEqual returns an unknown result when equivalent list or map entries
// contain null. A different shape or a definite unequal entry is false.
func cypherEqual(left, right interface{}) (equal, known bool) {
	if left == nil || right == nil {
		return false, false
	}
	if l, ok := left.(cypherVertexValue); ok {
		r, ok := right.(cypherVertexValue)
		return ok && l.node == r.node, true
	}
	if l, ok := cypherList(left); ok {
		r, ok := cypherList(right)
		if !ok || l.Len() != r.Len() {
			return false, true
		}
		known = true
		for i := 0; i < l.Len(); i++ {
			same, definite := cypherEqual(l.Index(i).Interface(), r.Index(i).Interface())
			if definite && !same {
				return false, true
			}
			known = known && definite
		}
		return known, known
	}
	if l, ok := left.(map[string]interface{}); ok {
		r, ok := right.(map[string]interface{})
		if !ok || len(l) != len(r) {
			return false, true
		}
		known = true
		for key, value := range l {
			other, exists := r[key]
			if !exists {
				return false, true
			}
			same, definite := cypherEqual(value, other)
			if definite && !same {
				return false, true
			}
			known = known && definite
		}
		return known, known
	}
	if l, ok := cypherInteger(left); ok {
		if r, ok := cypherInteger(right); ok {
			return l == r, true
		}
	}
	if l, ok := cypherNumber(left); ok {
		if r, ok := cypherNumber(right); ok {
			return l == r, true
		}
	}
	left, _ = publicCypherValue(left)
	right, _ = publicCypherValue(right)
	return reflect.DeepEqual(left, right), true
}

func cypherInteger(value interface{}) (int64, bool) {
	switch value.(type) {
	case int, int32, int64, uint64:
		return toInt64(value)
	default:
		return 0, false
	}
}

func cypherNumber(value interface{}) (float64, bool) {
	switch value.(type) {
	case int, int32, int64, uint64, float32, float64:
		return toFloat(value)
	default:
		return 0, false
	}
}

func (e cypherValueEvaluator) compareOrAdd(expr parser.BinaryExpr, row virtualSQLRow) (interface{}, error) {
	left, err := e.value(expr.Left, row)
	if err != nil {
		return nil, err
	}
	right, err := e.value(expr.Right, row)
	if err != nil || left == nil || right == nil {
		return nil, err
	}
	return e.compareOrAddValues(lexer.Kind(expr.Operator), left, right)
}

// Both inputs have already been resolved and are non-null.
func (e cypherValueEvaluator) compareOrAddValues(op lexer.Kind, left, right any) (any, error) {
	switch op {
	case lexer.KindEquals, lexer.KindNotEqual:
		equal, known := cypherEqual(left, right)
		if !known {
			return nil, nil
		}
		return equal == (op == lexer.KindEquals), nil
	case lexer.KindPlus:
		if list, ok := cypherList(left); ok {
			return e.concatLists(list, right, false)
		}
		if list, ok := cypherList(right); ok {
			return e.concatLists(list, left, true)
		}
		if l, ok := left.(string); ok {
			if r, ok := right.(string); ok {
				return l + r, nil
			}
		}
		l, leftNumber := cypherNumber(left)
		r, rightNumber := cypherNumber(right)
		if !leftNumber || !rightNumber {
			return nil, fmt.Errorf("operator + expects numbers, lists, or strings")
		}
		if li, ok := cypherInteger(left); ok {
			if ri, ok := cypherInteger(right); ok {
				if (ri > 0 && li > math.MaxInt64-ri) || (ri < 0 && li < math.MinInt64-ri) {
					return nil, fmt.Errorf("integer overflow in Cypher expression")
				}
				return li + ri, nil
			}
		}
		return l + r, nil
	default:
		if _, leftNumber := cypherNumber(left); leftNumber {
			if _, rightNumber := cypherNumber(right); !rightNumber {
				return nil, nil
			}
		} else {
			if _, ok := left.(string); !ok {
				return nil, nil
			}
			if _, ok := right.(string); !ok {
				return nil, nil
			}
		}
		cmp := compareVirtualValues(left, right)
		if l, ok := left.(string); ok {
			cmp = strings.Compare(l, right.(string))
		}
		if l, ok := cypherInteger(left); ok {
			if r, ok := cypherInteger(right); ok {
				switch {
				case l < r:
					cmp = -1
				case l > r:
					cmp = 1
				default:
					cmp = 0
				}
			}
		}
		switch op {
		case lexer.KindLessThan:
			return cmp < 0, nil
		case lexer.KindLessEqual:
			return cmp <= 0, nil
		case lexer.KindGreaterThan:
			return cmp > 0, nil
		default:
			return cmp >= 0, nil
		}
	}
}

func (e cypherValueEvaluator) concatLists(list reflect.Value, value interface{}, prepend bool) ([]interface{}, error) {
	other, isList := cypherList(value)
	n := 1
	if isList {
		n = other.Len()
	}
	if n > math.MaxInt-list.Len() {
		return nil, ErrCypherMultiPathWorkBudget
	}
	if err := e.query.chargeWork(list.Len() + n); err != nil {
		return nil, err
	}
	out := make([]interface{}, 0, list.Len()+n)
	if prepend {
		out = append(out, value)
	}
	for i := 0; i < list.Len(); i++ {
		out = append(out, list.Index(i).Interface())
	}
	if !prepend {
		if isList {
			for i := 0; i < other.Len(); i++ {
				out = append(out, other.Index(i).Interface())
			}
		} else {
			out = append(out, value)
		}
	}
	return out, nil
}

func (e cypherValueEvaluator) stringOrListOperator(op string, args []parser.NodeRef, row virtualSQLRow) (interface{}, error) {
	left, err := e.value(args[0], row)
	if err != nil || left == nil {
		return nil, err
	}
	right, err := e.value(args[1], row)
	if err != nil || right == nil {
		return nil, err
	}
	if op == "concat" {
		if a, ok := cypherList(left); ok {
			if _, ok := cypherList(right); !ok {
				return nil, fmt.Errorf("|| expects two lists or two strings")
			}
			return e.concatLists(a, right, false)
		}
	}
	l, leftText := left.(string)
	r, rightText := right.(string)
	if !leftText || !rightText {
		if op == "concat" {
			return nil, fmt.Errorf("|| expects two lists or two strings")
		}
		return nil, nil
	}
	switch op {
	case "starts":
		return strings.HasPrefix(l, r), nil
	case "ends":
		return strings.HasSuffix(l, r), nil
	case "contains":
		return strings.Contains(l, r), nil
	case "concat":
		return l + r, nil
	case "regex":
		if err := e.query.chargeWork((len(l)+len(r))/64 + 1); err != nil {
			return nil, err
		}
		regex, err := regexp.Compile("\\A(?:" + r + ")\\z")
		if err != nil {
			return nil, fmt.Errorf("unsupported Cypher regular expression: %w", err)
		}
		return regex.MatchString(l), nil
	}
	return nil, fmt.Errorf("unsupported Cypher string operator %q", op)
}

func (e cypherValueEvaluator) mapKeys(value interface{}) (interface{}, error) {
	object, ok := cypherObject(value)
	if !ok {
		return nil, fmt.Errorf("keys() expects a map or entity")
	}
	if err := e.query.chargeWork(len(object)); err != nil {
		return nil, err
	}
	keys := make([]string, 0, len(object))
	for key := range object {
		keys = append(keys, key)
	}
	slices.Sort(keys)
	return keys, nil
}

func cypherConvert(name string, value interface{}) (interface{}, error) {
	switch name {
	case "tostring":
		switch value.(type) {
		case string, bool, int, int32, int64, uint64, float32, float64:
			return recordMetaToString(value), nil
		}
	case "tointeger":
		if n, ok := cypherInteger(value); ok {
			return n, nil
		}
		if flag, ok := value.(bool); ok {
			if flag {
				return int64(1), nil
			}
			return int64(0), nil
		}
		if text, ok := value.(string); ok {
			if n, err := strconv.ParseInt(strings.TrimSpace(text), 10, 64); err == nil {
				return n, nil
			}
		}
		if n, ok := toFloat(value); ok && n >= math.MinInt64 && n < -float64(math.MinInt64) {
			return int64(n), nil
		}
		return nil, nil
	case "tofloat":
		if n, ok := toFloat(value); ok {
			return n, nil
		}
		return nil, nil
	}
	return nil, fmt.Errorf("%s() cannot convert %T", name, value)
}

func (e cypherValueEvaluator) rangeValues(args []parser.NodeRef, row virtualSQLRow) (interface{}, error) {
	if len(args) < 2 || len(args) > 3 {
		return nil, fmt.Errorf("range() expects two or three integer arguments")
	}
	bounds := [3]int64{0, 0, 1}
	for i, ref := range args {
		value, err := e.value(ref, row)
		if err != nil || value == nil {
			return nil, err
		}
		n, ok := cypherInteger(value)
		if !ok {
			return nil, fmt.Errorf("range() expects integer bounds")
		}
		bounds[i] = n
	}
	start, end, step := bounds[0], bounds[1], bounds[2]
	if step == 0 {
		return nil, fmt.Errorf("range() step must not be zero")
	}
	if step > 0 && start > end || step < 0 && start < end {
		return []int64{}, nil
	}
	distance, stride := uint64(end)-uint64(start), uint64(step)
	if step < 0 {
		distance, stride = uint64(start)-uint64(end), 0-uint64(step)
	}
	count := distance / stride
	if count >= uint64(math.MaxInt) {
		return nil, ErrCypherMultiPathWorkBudget
	}
	count++
	if err := e.query.chargeWork(int(count)); err != nil {
		return nil, err
	}
	out := make([]int64, int(count))
	for i := range out {
		out[i] = start + int64(i)*step
	}
	return out, nil
}
