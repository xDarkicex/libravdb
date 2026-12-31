package graph

import (
	"strconv"

	apexjson "github.com/xDarkicex/apexJSON/v2"
)

// Walk the validated tape directly. Bound the stack scratch per document,
// delegating unusual shapes and all non-integer scalar encoding to the codec.
func appendSmallProperty(dst []byte, v apexjson.Value, depth int) ([]byte, bool) {
	if depth >= 8 {
		return nil, false
	}
	switch v.Type() {
	case apexjson.TypeObject:
		return appendSmallObject(dst, v, depth)
	case apexjson.TypeArray:
		return appendSmallArray(dst, v, depth)
	case apexjson.TypeNumber:
		if i, err := strconv.ParseInt(string(v.Bytes()), 10, 64); err == nil {
			return strconv.AppendInt(dst, i, 10), true
		}
	case apexjson.TypeString:
		return appendPropertyString(dst, v.Str())
	}
	x, ok := edgePropertyNative(v)
	if !ok {
		return nil, false
	}
	out, err := apexjson.AppendMarshal(dst, x)
	return out, err == nil
}

func appendPropertyString(dst []byte, s string) ([]byte, bool) {
	for i := 0; i < len(s); i++ {
		c := s[i]
		if c < ' ' || c == '"' || c == '\\' || c >= 127 {
			out, err := apexjson.AppendMarshal(dst, s)
			return out, err == nil
		}
	}
	dst = append(dst, '"')
	dst = append(dst, s...)
	return append(dst, '"'), true
}

func appendSmallObject(dst []byte, v apexjson.Value, depth int) ([]byte, bool) {
	var keys [8]string
	var values [8]apexjson.Value
	n := 0
	it := v.ObjectIter()
	for it.Next() {
		if n == len(keys) {
			return nil, false
		}
		k := it.Key()
		j := n
		for j > 0 && keys[j-1] > k {
			keys[j], values[j] = keys[j-1], values[j-1]
			j--
		}
		if j > 0 && keys[j-1] == k {
			return nil, false
		}
		keys[j], values[j] = k, it.Value()
		n++
	}
	return appendSortedObject(dst, keys[:n], values[:n], depth)
}

func appendSortedObject(dst []byte, keys []string, values []apexjson.Value, depth int) ([]byte, bool) {
	dst = append(dst, '{')
	for i, k := range keys {
		if i > 0 {
			dst = append(dst, ',')
		}
		var ok bool
		dst, ok = appendPropertyString(dst, k)
		if !ok {
			return nil, false
		}
		dst, ok = appendSmallProperty(append(dst, ':'), values[i], depth+1)
		if !ok {
			return nil, false
		}
	}
	return append(dst, '}'), true
}

func appendSmallArray(dst []byte, v apexjson.Value, depth int) ([]byte, bool) {
	dst = append(dst, '[')
	it := v.ArrayIter()
	for first := true; it.Next(); first = false {
		if !first {
			dst = append(dst, ',')
		}
		var ok bool
		dst, ok = appendSmallProperty(dst, it.Value(), depth+1)
		if !ok {
			return nil, false
		}
	}
	return append(dst, ']'), true
}
