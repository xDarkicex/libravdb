package bm25

import (
	"bytes"
	"maps"
	"math"
	"reflect"
	"slices"
	"testing"

	"github.com/xDarkicex/libravdb/internal/util"
)

func TestBM25Identifiers(t *testing.T) {
	var got []string
	n := tokens("HTTPAuth2_token.ÉcoleBleue", true, func(s string, _ uint32) { got = append(got, s) })
	if n != 2 || !slices.Equal(got, []string{"httpauth2_token", "http", "auth", "2", "token", "écolebleue", "école", "bleue"}) {
		t.Fatal(n, got)
	}
}

func TestBM25Scores(t *testing.T) {
	x := New([]string{"name", "body", "ignored"}, Options{"identifier", []float64{3, 1, 0}})
	meta := map[string]any{"name": "AuthService", "body": "auth auth", "ignored": "login"}
	x.Add(0, "a", meta)
	x.Add(1, "b", map[string]any{"name": "Other"})
	x.Add(2, "c", nil)
	// N=3, df=1, tf=5, length=3, average=4/3.
	want := math.Log(4.0/1.5) * 11 / (5 + 1.2*(.25+.75*3/(4.0/3)))
	for _, q := range []string{"auth", "AUTH* OR login", "auth:* | auth:*"} {
		got, err := x.Scores(t.Context(), q)
		if err != nil || len(got) != 1 || math.Abs(got[0]-want) > 1e-12 {
			t.Fatalf("%s: %v %v want %v", q, got, err, want)
		}
	}
	x.Remove(0, "a", meta)
	if got, err := x.Scores(t.Context(), "auth*"); err != nil || len(got) != 0 || x.total != 1 {
		t.Fatal(got, err, x.total)
	}
}

func TestBM25Codec(t *testing.T) {
	x := New([]string{"name"}, Options{"simple", []float64{1.5}})
	for _, ord := range []uint32{0, 32, 100000} {
		x.Add(ord, "", map[string]any{"name": "alpha beta"})
	}
	var e util.BinaryEncoder
	x.Encode(&e)
	decode := func(data []byte) *Index {
		return Decode(&util.BinaryDecoder{Data: data}, x.columns, x.options, 3, func(ord uint32) bool { _, ok := x.lengths[ord]; return ok })
	}
	for i := range e.Buf {
		if decode(e.Buf[:i]) != nil {
			t.Fatalf("accepted truncation at %d", i)
		}
	}
	y := decode(e.Buf)
	if y == nil || !maps.Equal(x.lengths, y.lengths) || !reflect.DeepEqual(x.terms["beta"], y.terms["beta"]) {
		t.Fatal("round trip")
	}
	var other util.BinaryEncoder
	y.Encode(&other)
	if !bytes.Equal(other.Buf, e.Buf) {
		t.Fatal("non-deterministic encoding")
	}
	clear(e.Buf[len(e.Buf)-8:])
	if decode(e.Buf) != nil {
		t.Fatal("accepted zero term frequency")
	}
}
