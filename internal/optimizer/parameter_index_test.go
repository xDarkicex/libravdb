package optimizer

import (
	"strconv"
	"testing"
)

func TestLargeParameterSetLookup(t *testing.T) {
	params := map[string]interface{}{"$1": "ordinal"}
	for i := range 800 {
		params["name"+strconv.Itoa(i)] = i
	}
	p := NewParameterSet(params)
	for i := range 800 {
		src := []byte("@NaMe" + strconv.Itoa(i))
		v, ok := p.Lookup(src, 0, uint32(len(src)))
		if !ok || v.Int != int64(i) {
			t.Fatalf("parameter %s: %#v", src, v)
		}
	}
	if _, ok := p.Lookup([]byte("$absent"), 0, 7); ok {
		t.Fatal("resolved absent binding")
	}
	p.namedIndex[foldedParameterHash([]byte("wrong"))] = 0
	if _, ok := p.Lookup([]byte("@wrong"), 0, 6); ok {
		t.Fatal("hash collision")
	}
}
