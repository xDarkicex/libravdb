package graph

import (
	"bytes"
	"testing"

	apexjson "github.com/xDarkicex/apexJSON/v2"
)

func TestPropertyEncodingParity(t *testing.T) {
	dec, err := getGraphDecoder()
	if err != nil {
		t.Fatal(err)
	}
	defer putGraphDecoder(dec)
	for _, raw := range []string{
		`{}`,
		`{"sites":[{"site":"s1","ord":1,"line":42},{"ord":-0,"line":7}]}`,
		`{"k":false,"k":true,"z":null,"a":[[],{},true,1e-3,-0.0,1.05]}`,
		`{"text":"a\n\t\u0000\"\\","\u00e9":"🐙","html":"<>&"}`,
		`{"a":18446744073709551615,"b":-9223372036854775808,"c":9.01e20,"t":true,"n":null}`,
		`{"z":0,"y":1,"x":2,"w":3,"v":4,"u":5,"t":6,"s":7,"r":8}`,
		`{"deep":[[[[[[[[{}]]]]]]]]}`,
	} {
		dec.Reset()
		if err := dec.Parse([]byte(raw)); err != nil {
			t.Fatal(err)
		}
		v, ok := edgePropertyNative(dec.Root())
		if !ok {
			t.Fatal(raw)
		}
		want, err := apexjson.AppendMarshal([]byte{EdgePropertyEncodingVersion}, v)
		if err != nil {
			t.Fatal(err)
		}
		got, err := NormalizeEdgePropertiesInto(make([]byte, 0, 512), []byte(raw))
		if err != nil || !bytes.Equal(got, want) {
			t.Fatalf("%s got %q, want %q (%v)", raw, got, want, err)
		}
	}
}
