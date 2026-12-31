package graph

import (
	"bytes"
	"fmt"
	"math"
	"runtime"
	"strconv"
	"sync"

	apexjson "github.com/xDarkicex/apexJSON/v2"
)

var graphDecoderPool sync.Pool

func getGraphDecoder() (*apexjson.Decoder, error) {
	if dec, ok := graphDecoderPool.Get().(*apexjson.Decoder); ok {
		return dec, nil
	}
	dec, err := apexjson.NewDecoder()
	if err == nil {
		// sync.Pool can evict a decoder at any GC. Its off-heap tape needs explicit release.
		runtime.SetFinalizer(dec, (*apexjson.Decoder).Free)
	}
	return dec, err
}

func putGraphDecoder(dec *apexjson.Decoder) {
	if dec != nil {
		dec.Reset()
		graphDecoderPool.Put(dec)
	}
}

// EdgePropertyEncodingVersion identifies the on-edge property envelope. The
// envelope is intentionally small: [version byte][canonical JSON object]. A
// future version can change the value encoding without changing WAL/page
// plumbing.
const EdgePropertyEncodingVersion byte = 1

// EdgePropertyValueKind is the JSON scalar type used by edge predicates.
type EdgePropertyValueKind uint8

const (
	EdgePropertyNull EdgePropertyValueKind = iota
	EdgePropertyNumber
	EdgePropertyString
	EdgePropertyBool
)

// EdgePropertyValue is the typed comparison value carried in a planned edge
// predicate. Missing properties and JSON null both evaluate as SQL NULL and
// therefore fail ordinary comparisons.
type EdgePropertyValue struct {
	Kind   EdgePropertyValueKind
	Number float64
	String string
	Bool   bool
}

// NormalizeEdgeProperties validates edge properties, strips non-canonical
// formatting, and packs the payload into the on-edge envelope. The input must
// be a canonical JSON object: graph predicates bind to top-level object
// properties. Top-level arrays/scalars are rejected so r.field is unambiguous.
func NormalizeEdgeProperties(raw []byte) ([]byte, error) {
	return NormalizeEdgePropertiesInto(nil, raw)
}

// NormalizeEdgePropertiesInto reuses empty caller-owned storage. The caller
// must keep the result alive and disjoint from raw and other envelopes.
func NormalizeEdgePropertiesInto(dst, raw []byte) ([]byte, error) {
	raw = bytes.TrimSpace(raw)
	if len(raw) == 0 || bytes.Equal(raw, []byte("null")) {
		return nil, nil
	}
	dec, err := getGraphDecoder()
	if err != nil {
		return nil, fmt.Errorf("edge properties must be a JSON object: %w", err)
	}
	defer putGraphDecoder(dec)
	if err := dec.Parse(raw); err != nil {
		return nil, fmt.Errorf("edge properties must be a JSON object: %w", err)
	}
	root := dec.Root()
	if root.Type() == apexjson.TypeNull {
		return nil, nil
	}
	if root.Type() != apexjson.TypeObject {
		return nil, fmt.Errorf("edge properties must be a JSON object")
	}
	return encodePropertyObject(dst, root, len(raw)+1)
}

func encodePropertyObject(dst []byte, root apexjson.Value, size int) ([]byte, error) {
	if cap(dst) < size {
		dst = make([]byte, 0, size)
	}
	out := append(dst[:0], EdgePropertyEncodingVersion)
	if encoded, ok := appendSmallProperty(out, root, 0); ok {
		return encoded, nil
	}
	// Wide or duplicate-key objects use the original last-key-wins codec.
	object, ok := edgePropertyNative(root)
	if !ok {
		return nil, fmt.Errorf("edge properties contain an unsupported value")
	}

	out, err := apexjson.AppendMarshal(out, object)
	if err != nil {
		return nil, fmt.Errorf("encode edge properties: %w", err)
	}
	return out, nil
}

// EncodeEdgeProperties converts a Go property map into the durable envelope.
func EncodeEdgeProperties(properties map[string]interface{}) ([]byte, error) {
	if len(properties) == 0 {
		return nil, nil
	}
	raw, err := apexjson.Marshal(properties)
	if err != nil {
		return nil, err
	}
	return NormalizeEdgeProperties(raw)
}

// EdgePropertyJSON returns the canonical JSON object without the internal
// envelope. It returns a copy suitable for application/API use.
func EdgePropertyJSON(raw []byte) ([]byte, error) {
	if len(raw) == 0 {
		return nil, nil
	}
	if raw[0] != EdgePropertyEncodingVersion {
		return nil, fmt.Errorf("unsupported edge property encoding version %d", raw[0])
	}
	return append([]byte(nil), raw[1:]...), nil
}

func findEdgeProperty(raw []byte, name string) (EdgePropertyValue, bool) {
	if len(raw) == 0 || raw[0] != EdgePropertyEncodingVersion {
		return EdgePropertyValue{}, false
	}
	dec, err := getGraphDecoder()
	if err != nil {
		return EdgePropertyValue{}, false
	}
	defer putGraphDecoder(dec)
	if err := dec.Parse(raw[1:]); err != nil {
		return EdgePropertyValue{}, false
	}
	value := dec.Get(name)
	return edgePropertyJSONValue(value)
}

func edgePropertyDocument(dec *apexjson.Decoder, raw []byte) bool {
	if dec == nil || len(raw) == 0 || raw[0] != EdgePropertyEncodingVersion {
		return false
	}
	return dec.Parse(raw[1:]) == nil
}

func edgePropertyJSONValue(value apexjson.Value) (EdgePropertyValue, bool) {
	switch value.Type() {
	case apexjson.TypeNull:
		return EdgePropertyValue{Kind: EdgePropertyNull}, true
	case apexjson.TypeNumber:
		f := value.Float()
		if math.IsNaN(f) || math.IsInf(f, 0) {
			return EdgePropertyValue{}, false
		}
		return EdgePropertyValue{Kind: EdgePropertyNumber, Number: f}, true
	case apexjson.TypeString:
		return EdgePropertyValue{Kind: EdgePropertyString, String: value.Str()}, true
	case apexjson.TypeBool:
		return EdgePropertyValue{Kind: EdgePropertyBool, Bool: value.Bool()}, true
	default:
		return EdgePropertyValue{}, false
	}
}

func edgePropertyNative(value apexjson.Value) (interface{}, bool) {
	switch value.Type() {
	case apexjson.TypeNull:
		return nil, true
	case apexjson.TypeBool:
		return value.Bool(), true
	case apexjson.TypeString:
		return value.Str(), true
	case apexjson.TypeNumber:
		text := value.Bytes()
		if bytes.ContainsAny(text, ".eE") {
			f, err := strconv.ParseFloat(string(text), 64)
			if err != nil || math.IsNaN(f) || math.IsInf(f, 0) {
				return nil, false
			}
			return f, true
		}
		if i, err := strconv.ParseInt(string(text), 10, 64); err == nil {
			return i, true
		}
		if u, err := strconv.ParseUint(string(text), 10, 64); err == nil {
			return u, true
		}
		return nil, false
	case apexjson.TypeArray:
		out := make([]interface{}, 0, 4)
		it := value.ArrayIter()
		for it.Next() {
			item, ok := edgePropertyNative(it.Value())
			if !ok {
				return nil, false
			}
			out = append(out, item)
		}
		return out, true
	case apexjson.TypeObject:
		out := make(map[string]interface{}, 8)
		it := value.ObjectIter()
		for it.Next() {
			item, ok := edgePropertyNative(it.Value())
			if !ok {
				return nil, false
			}
			out[it.Key()] = item
		}
		return out, true
	default:
		return nil, false
	}
}
