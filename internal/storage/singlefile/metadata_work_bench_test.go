package singlefile

import (
	"fmt"
	"math"
	"testing"

	"github.com/xDarkicex/libravdb/internal/index"
	"github.com/xDarkicex/libravdb/internal/storage"
)

func metadataWorkFixture(n int) (*Collection, []storage.TxOperation, []index.VectorEntry) {
	col := &persistedCollection{Records: make(map[string]*recordValue, n)}
	e := &Engine{state: &persistedState{Collections: map[string]*persistedCollection{"docs": col}}}
	c := &Collection{engine: e, name: "docs"}
	ops := make([]storage.TxOperation, n)
	rows := make([]index.VectorEntry, n)
	fields := func() map[string]any {
		return map[string]any{"a": 1, "b": 2, "c": 3, "d": 4, "e": 5, "f": 6, "g": 7, "h": 8}
	}
	for i := range ops {
		id := fmt.Sprintf("%06d", i)
		col.Records[id] = &recordValue{Metadata: fields(), Version: 1, UpdatedLSN: 1, GraphNodeID: uint64(i + 1)}
		ops[i] = storage.TxOperation{Type: storage.TxOperationPut, Collection: "docs", ID: id, GraphNodeID: uint64(i + 1), Metadata: fields()}
		rows[i].ID = id
	}
	return c, ops, rows
}

func TestMetadataWorkIsolation(t *testing.T) {
	c, ops, rows := metadataWorkFixture(4096)
	e := c.engine
	a := e.StartRepeatCheck(ops)
	b := e.StartRepeatCheck(ops)
	a.Wait()
	b.Wait()
	if a.buffer == b.buffer || a.refs[0] == nil || b.refs[0] == nil {
		t.Fatal("overlapping checks must own independent results")
	}
	buf := a.buffer
	a.Release()
	for _, ref := range *buf {
		if ref != nil {
			t.Fatal("retained record after release")
		}
	}
	changed := ops[0]
	changed.Metadata = map[string]any{"a": 9, "extra": 10}
	rows[0].Metadata = changed.Metadata
	if !c.MergeMetadataRows(rows[:1]) || len(rows[0].Metadata) != 9 || rows[0].Metadata["b"] != 2 || rows[0].Metadata["a"] != 9 || rows[0].Metadata["extra"] != 10 || len(changed.Metadata) != 2 {
		t.Fatal("merge lost fields or mutated the input")
	}
	changed.Metadata = rows[0].Metadata
	next := e.StartRepeatCheck([]storage.TxOperation{changed})
	next.Wait()
	if next.buffer != buf || next.refs[0] != nil || b.refs[0] == nil {
		t.Fatal("stale or overwritten comparison result")
	}
	next.Release()
	b.Release()
}

func BenchmarkMetadataWork(b *testing.B) {
	const n = 4096
	c, ops, rows := metadataWorkFixture(n)
	e := c.engine
	for _, mode := range []string{"Replace", "Partial", "Extend"} {
		b.Run(mode, func(b *testing.B) {
			patch := map[string]any{"a": 9}
			if mode == "Extend" {
				patch["extra"] = 10
			}
			for b.Loop() {
				for i := range rows {
					if mode == "Replace" {
						rows[i].Metadata = ops[i].Metadata
					} else {
						rows[i].Metadata = patch
					}
				}
				if !c.MergeMetadataRows(rows) {
					b.Fatal("merge failed")
				}
			}
		})
	}
	b.Run("Compare", func(b *testing.B) {
		for b.Loop() {
			p := e.StartRepeatCheck(ops)
			p.Wait()
			if p.refs[n-1] == nil {
				b.Fatal("expected repeat")
			}
			p.Release()
		}
	})
}

func TestUnchangedPatchExact(t *testing.T) {
	base := map[string]any{"null": nil, "f": float64(0), "v": int64(3)}
	for _, patch := range []map[string]any{{"null": nil}, {"f": float64(0)}, base} {
		if !unchangedPatch(base, patch) {
			t.Fatalf("rejected matching patch %#v", patch)
		}
	}
	for _, patch := range []map[string]any{{"missing": nil}, {"null": nil, "extra": nil}, {"v": int(3)}, {"f": math.Copysign(0, -1)}} {
		if unchangedPatch(base, patch) {
			t.Fatalf("accepted different patch %#v", patch)
		}
	}
	base["nested"] = map[string]any{"key": "value"}
	if unchangedPatch(base, map[string]any{"null": nil}) {
		t.Fatal("shared mutable container")
	}
}
