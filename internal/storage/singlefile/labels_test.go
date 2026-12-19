package singlefile

import (
	"reflect"
	"strconv"
	"strings"
	"testing"

	"github.com/xDarkicex/libravdb/internal/index"
	"github.com/xDarkicex/libravdb/internal/storage"
)

func TestSingleIndexedFieldReadOwnership(t *testing.T) {
	for _, key := range []string{"tag", "other"} {
		t.Run(key, func(t *testing.T) {
			r := &recordValue{
				Ordinal: 3, Version: 7, GraphNodeID: 11, Vector: []float32{1, 2},
				Metadata: map[string]any{key: []any{[]byte("value")}},
			}
			collection := &persistedCollection{
				Config:  storage.CollectionConfig{IndexedFields: []string{"tag"}},
				Records: map[string]*recordValue{"a": r},
			}
			engine := &Engine{state: &persistedState{Collections: map[string]*persistedCollection{"docs": collection}}}
			c := &Collection{engine: engine, name: "docs"}
			var dst index.VectorEntry
			for range 2 {
				got, err := c.GetForMergeInto(t.Context(), "a", nil, &dst)
				if err != nil || got != &dst || got.ID != "a" || got.Ordinal != 3 || got.Version != 7 || got.GraphNodeID != 11 {
					t.Fatalf("header = %+v, err = %v", got, err)
				}
				if !reflect.DeepEqual(got.Metadata, map[string]any{key: []any{[]byte("value")}}) || got.Vector[0] != 1 {
					t.Fatalf("read changed: %+v", got)
				}
				got.Vector[0] = 0
				got.Metadata[key].([]any)[0].([]byte)[0] = 'X'
				delete(got.Metadata, key)
			}
		})
	}
}

func TestLabelCacheBoundsAndOwnership(t *testing.T) {
	var cache labelCache
	for _, metadata := range []map[string]any{
		nil, {}, {"k": 1}, {"k": []byte("v")}, {"k": map[string]any{"key": "value"}},
		{"a": "v", "b": "v"}, {strings.Repeat("k", 65): "v"}, {"k": strings.Repeat("v", 129)},
	} {
		cache.intern(metadata)
	}
	if cache.ids != nil || cache.entries != nil {
		t.Fatal("ineligible metadata allocated a cache")
	}
	input := map[string]any{"k": "v"}
	first, slot := cache.intern(input)
	input["k"] = "changed"
	if first["k"] != "v" {
		t.Fatal("cached label aliases the input")
	}
	if got, _ := cache.intern(map[string]any{"other": "v"}); got["other"] != "v" {
		t.Fatal("label key omitted the field")
	}
	for i := range maxLabels * 2 {
		v := strconv.Itoa(i)
		if got, _ := cache.intern(map[string]any{"k": v}); got["k"] != v {
			t.Fatalf("lost label %s", v)
		}
	}
	if len(cache.entries) != maxLabels {
		t.Fatalf("cache has %d entries, want %d", len(cache.entries), maxLabels)
	}
	if _, overflow := cache.intern(map[string]any{"k": "overflow"}); overflow != 0 {
		t.Fatal("overflow must use ordinary metadata reads")
	}
	allocs := testing.AllocsPerRun(100, func() {
		if got, hit := cache.intern(map[string]any{"k": "v"}); got["k"] != "v" || hit != slot || hit == 0 {
			t.Fatal("cache hit lost its value")
		}
	})
	if allocs != 0 {
		t.Fatalf("cache hit allocated %.1f objects", allocs)
	}
}

func TestLabelSlotReplacementAndSnapshot(t *testing.T) {
	e := feedEngine(t)
	c := &Collection{engine: e, name: "rows"}
	put := func(m map[string]any) {
		t.Helper()
		_, err := e.CommitTxDurable(t.Context(), []storage.TxOperation{{
			Type: storage.TxOperationPut, Collection: "rows", ID: "id", Vector: []float32{1}, Metadata: m,
		}})
		if err != nil {
			t.Fatal(err)
		}
	}
	check := func(reader *Collection, want map[string]any) {
		t.Helper()
		for range 2 {
			row, err := reader.Get(t.Context(), "id")
			if err != nil || !reflect.DeepEqual(row.Metadata, want) || row.Vector[0] != 1 {
				t.Fatalf("Get = %+v, %v, want %v", row, err, want)
			}
			row.Metadata["tag"] = "reader"
			row.Vector[0] = 0
		}
	}
	for _, m := range []map[string]any{{"tag": "first"}, {"tag": "second"}, {"tag": "third", "other": "value"}, {"other": "last"}} {
		put(m)
		check(c, m)
	}
	e.mu.RLock()
	snapshot := captureState(e)
	e.mu.RUnlock()
	wire, err := encodeStateBinary(snapshot)
	if err != nil {
		t.Fatal(err)
	}
	decoded, err := decodeStateBinary(wire)
	if err != nil {
		t.Fatal(err)
	}
	if decoded.Collections["rows"].Records["id"].labelSlot == 0 {
		t.Fatal("missing label after recovery")
	}
	check(&Collection{engine: &Engine{state: decoded}, name: "rows"}, map[string]any{"other": "last"})
}
