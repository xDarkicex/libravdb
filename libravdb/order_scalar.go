package libravdb

import (
	"cmp"
	"fmt"
	"strings"

	"github.com/xDarkicex/libravdb/internal/catalog"
	"github.com/xDarkicex/libravdb/internal/optimizer"
)

func orderTextValue(value interface{}) string {
	if text, ok := value.(string); ok {
		return text
	}
	return fmt.Sprint(value)
}
func numericStringCandidate(text string) bool {
	if text == "" {
		return false
	}
	first := text[0]
	if first >= '0' && first <= '9' {
		return true
	}
	if first == '+' || first == '-' || first == '.' {
		return true
	}
	return strings.EqualFold(text, "NaN") || strings.EqualFold(text, "Inf") || strings.EqualFold(text, "Infinity")
}

func orderColumnValue(row *SearchResult, column string) (interface{}, bool) {
	if row == nil {
		return nil, false
	}
	if value, ok := recordMetadataValue(row.Metadata, column); ok {
		return value, true
	}
	if strings.EqualFold(column, "id") {
		return row.ID, true
	}
	return nil, false
}

func orderedRowsLess(left, right *SearchResult, column string) bool {
	a, aok := orderColumnValue(left, column)
	b, bok := orderColumnValue(right, column)
	if !aok && !bok {
		return left.ID < right.ID
	}
	if !aok {
		return true
	}
	if !bok {
		return false
	}
	return presentOrderValuesLess(left.ID, a, right.ID, b)
}
func presentOrderValuesLess(leftID string, a interface{}, rightID string, b interface{}) bool {
	af, an := toFloat(a)
	bf, bn := toFloat(b)
	if an && bn {
		if af != bf {
			return af < bf
		}
		return leftID < rightID
	}
	as, bs := orderTextValue(a), orderTextValue(b)
	if as != bs {
		return as < bs
	}
	return leftID < rightID
}

// Compare every explicit key before applying the deterministic row-ID tie
// break. As in the scalar evaluator, NULL sorts last ascending, first DESC.
func compareOrderKeys(keys []optimizer.OrderKey, aid string, a map[string]any, bid string, b map[string]any, source bool) int {
	for _, key := range keys {
		name := key.Name
		if source {
			name = key.Source
		}
		var av, bv any
		if strings.EqualFold(key.Source, "id") {
			av, bv = aid, bid
		} else {
			av, _ = recordMetadataValue(a, name)
			bv, _ = recordMetadataValue(b, name)
		}
		c := compareOrderValue(av, bv, key.Type)
		if c != 0 {
			if key.Desc {
				return -c
			}
			return c
		}
	}
	return strings.Compare(aid, bid)
}

func compareOrderValue(a, b any, typ uint16) int {
	if a == nil {
		if b == nil {
			return 0
		}
		return 1
	}
	if b == nil {
		return -1
	}
	// SQL literals may be stored as strings. Compare according to the
	// declared type, without rounding BIGINTs through float64.
	switch typ {
	case catalog.TypeInt, catalog.TypeBigInt, catalog.TypeSmallInt:
		x, xok := toInt64(a)
		y, yok := toInt64(b)
		if xok && yok {
			return cmp.Compare(x, y)
		}
	case catalog.TypeString, catalog.TypeName, catalog.TypeUUID:
		return strings.Compare(orderTextValue(a), orderTextValue(b))
	}
	return compareVirtualValues(a, b)
}
