package optimizer

import (
	"encoding/binary"
	"math"
	"strconv"

	"github.com/xDarkicex/lexer"
)

// SecondaryProbe is rebound on every execution. Keys are comparable within
// one scalar domain only. An unusable predicate remains a residual filter.
type SecondaryProbe struct {
	Domain ScalarKind
	Keys   []string
	Op     lexer.Kind
}

func PlanSecondary(p RelationalPredicate) (SecondaryProbe, bool) {
	if p.Not || p.Like || p.ILike || p.NullTest != NullTestNone || p.ValueIsNull {
		return SecondaryProbe{}, false
	}
	op := lexer.Kind(p.Operator)
	values := p.InValues
	if p.InList || len(values) > 0 {
		op = lexer.KindEquals
	} else {
		switch op {
		case lexer.KindEquals, lexer.KindGreaterThan, lexer.KindLessThan, lexer.KindGreaterEqual, lexer.KindLessEqual:
		default:
			return SecondaryProbe{}, false
		}
		if p.Inclusive {
			if op == lexer.KindGreaterThan {
				op = lexer.KindGreaterEqual
			} else if op == lexer.KindLessThan {
				op = lexer.KindLessEqual
			}
		}
		values = []ScalarValue{p.PredicateValue()}
	}
	probe := SecondaryProbe{Op: op}
	for _, v := range values {
		if v.IsNull() {
			continue
		}
		domain := v.Kind
		var key string
		switch domain {
		case ScalarString, ScalarBytes:
			domain = ScalarString
			key = string(v.BytesData)
		case ScalarInt, ScalarFloat:
			domain = ScalarFloat
			n := v.Float
			if v.Kind == ScalarInt {
				n = float64(v.Int)
			}
			if math.IsNaN(n) {
				return SecondaryProbe{}, false
			}
			key = numberKey(n)
		case ScalarBool:
			key = strconv.FormatBool(v.Bool)
		default:
			return SecondaryProbe{}, false
		}
		if probe.Domain != ScalarInvalid && probe.Domain != domain {
			return SecondaryProbe{}, false
		}
		probe.Domain = domain
		probe.Keys = append(probe.Keys, key)
	}
	return probe, len(probe.Keys) > 0
}

// Preserve CompareScalar's float64 equivalence and ordering, including -0.
func numberKey(n float64) string {
	if n == 0 {
		n = 0
	}
	bits := math.Float64bits(n)
	if n < 0 {
		bits = ^bits
	} else {
		bits ^= 1 << 63
	}
	var buf [8]byte
	binary.BigEndian.PutUint64(buf[:], bits)
	return string(buf[:])
}

// SecondaryKey follows CompareScalar. Unsupported values must be rechecked
// against every probe since some legacy comparisons accept untyped values.
func SecondaryKey(actual any, domain ScalarKind) (string, bool) {
	switch domain {
	case ScalarFloat:
		n, err := numericAsFloat(actual)
		if err != nil || math.IsNaN(n) {
			return "", false
		}
		return numberKey(n), true
	case ScalarBool:
		b, ok := boolValue(actual)
		return strconv.FormatBool(b), ok
	case ScalarString:
		switch x := actual.(type) {
		case string:
			return x, true
		case []byte:
			return string(x), true
		case float32:
			return strconv.FormatFloat(float64(x), 'f', -1, 32), true
		case float64:
			return strconv.FormatFloat(x, 'f', -1, 64), true
		case int:
			return strconv.Itoa(x), true
		case int64:
			return strconv.FormatInt(x, 10), true
		case uint64:
			return strconv.FormatUint(x, 10), true
		case bool:
			return strconv.FormatBool(x), true
		}
	}
	return "", false
}
