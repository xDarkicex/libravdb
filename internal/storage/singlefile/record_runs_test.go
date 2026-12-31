package singlefile

import (
	"bytes"
	"fmt"
	"runtime"
	"strings"
	"testing"

	"github.com/xDarkicex/libravdb/internal/storage"
)

func commitRecordRun(t *testing.T, e *Engine, group int) storage.CommitReceipt {
	t.Helper()
	const n = 1024
	var keys strings.Builder
	ops := make([]storage.TxOperation, n)
	values := make([][]byte, 0, 2*n)
	for i := range ops {
		// Interleave ranges between runs so lookups also exercise hash misses.
		id := fmt.Sprintf("item%04d-%d", i, group)
		keys.WriteString("rows\x00")
		keys.WriteString(id)
		values = append(values, []byte(id), []byte("original"))
		ops[i] = storage.TxOperation{Collection: "rows", Type: storage.TxOperationPut, ID: id}
	}
	rows := PackRowsInto(nil, []string{"id", "title"}, []int{1}, values, keys.String(), 5, 0)
	if len(rows) != n {
		t.Fatal("missing rows")
	}
	for i := range ops {
		ops[i].Packed = &rows[i]
	}
	if _, err := e.PrepareOwnedTx(t.Context(), ops); err != nil {
		t.Fatal(err)
	}
	receipt, err := e.CommitOwnedTxDurable(t.Context(), ops)
	if err != nil {
		t.Fatal(err)
	}
	clear(rows)
	clear(ops)
	return receipt
}

func TestRecordRunsPromotionAndSnapshot(t *testing.T) {
	path := t.TempDir() + "/runs.db"
	e := coordinationEngine(t, path)
	if err := e.createCollection("rows", storage.CollectionConfig{IndexType: demandBTree}); err != nil {
		t.Fatal(err)
	}
	first := commitRecordRun(t, e, 0)
	frozen := captureSnapshot(e, true)
	col := frozen.Collections["rows"]
	if col.runs.count != 1024 || len(col.Records) != 0 {
		t.Fatal("did not publish compact rows")
	}
	before, err := encodeStateBinary(frozen)
	if err != nil {
		t.Fatal(err)
	}
	const key = "item0008-0"
	done := make(chan bool, 1)
	go func() {
		for range 20000 {
			r := col.record(key, &recordValue{})
			if r == nil || r.Ordinal != 8 || col.record("item0008-1", &recordValue{}) != nil {
				done <- false
				return
			}
		}
		done <- true
	}()
	for i := 1; i < 5; i++ {
		commitRecordRun(t, e, i)
	}
	if !<-done {
		t.Fatal("snapshot changed during hash resize")
	}
	raw, err := e.GetCollection("rows")
	if err != nil {
		t.Fatal(err)
	}
	c := raw.(*Collection)
	node, err := e.GetNodeID(t.Context(), "rows", key)
	if err != nil {
		t.Fatal(err)
	}
	if name, id, err := e.ResolveNodeID(t.Context(), node); err != nil || name != "rows" || id != key {
		t.Fatalf("reverse %s %s %v", name, id, err)
	}
	put := func(id, value string) {
		ops, err := e.PrepareTx(t.Context(), []storage.TxOperation{{Type: storage.TxOperationPut, Collection: "rows", ID: id, Metadata: map[string]any{"title": value}}})
		if err != nil {
			t.Fatal(err)
		}
		if err = e.CommitTx(t.Context(), ops); err != nil {
			t.Fatal(err)
		}
	}
	put(key, "changed")
	put("ordinary", "added")
	if err := e.CommitTx(t.Context(), []storage.TxOperation{{Type: storage.TxOperationDelete, Collection: "rows", ID: key}}); err != nil {
		t.Fatal(err)
	}
	if _, err := c.GetIDByOrdinal(t.Context(), 8); err == nil {
		t.Fatal("ordinal resurrected deleted row")
	}
	put(key, "restored")
	if id, err := c.GetIDByOrdinal(t.Context(), 8); err != nil || id != key {
		t.Fatalf("ordinal: %s %v", id, err)
	}
	if r, err := e.GetRecordAtLSN("rows", key, first.CommitLSN); err != nil || r == nil || r.Metadata["title"] != "original" {
		t.Fatalf("historical: %#v %v", r, err)
	}
	runtime.GC()
	after, err := encodeStateBinary(frozen)
	if err != nil || !bytes.Equal(before, after) {
		t.Fatalf("frozen snapshot changed: %v", err)
	}
	state := captureSnapshot(e, true)
	live := state.Collections["rows"]
	if live.recordCount() != 5121 || len(live.Records) != 2 || live.runs.promoted != 1 {
		t.Fatalf("incorrect promotion %d %d %d", live.recordCount(), len(live.Records), live.runs.promoted)
	}
	compact, err := encodeStateBinary(state)
	if err != nil {
		t.Fatal(err)
	}
	plain := make(map[string]*recordValue)
	for id, r := range live.allRecords {
		copyRow := *r
		plain[id] = &copyRow
	}
	live.Records, live.runs = plain, recordRuns{}
	expanded, err := encodeStateBinary(state)
	if err != nil || !bytes.Equal(compact, expanded) {
		t.Fatalf("wire bytes differ: %v", err)
	}
	if err = e.Close(); err != nil {
		t.Fatal(err)
	}
	runtime.GC()
	if r := col.record(key, &recordValue{}); r == nil || r.readMetadata()["title"] != "original" {
		t.Fatal("snapshot lost after close")
	}
	reopened := coordinationEngine(t, path)
	re, err := reopened.GetCollection("rows")
	if err != nil {
		t.Fatal(err)
	}
	for id, title := range map[string]string{key: "restored", "ordinary": "added", "item0008-4": "original"} {
		r, err := re.(*Collection).Get(t.Context(), id)
		if err != nil || r.Metadata["title"] != title {
			t.Fatalf("reopen %s: %#v %v", id, r, err)
		}
	}
}
