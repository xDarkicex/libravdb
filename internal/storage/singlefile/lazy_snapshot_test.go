package singlefile

import (
	"context"
	"path/filepath"
	"reflect"
	"sync"
	"testing"

	"github.com/xDarkicex/libravdb/internal/storage"
	"github.com/xDarkicex/libravdb/internal/util"
)

func lazyRow(value string) storage.TxOperation {
	vector := make([]float32, 16)
	vector[15] = 42
	return storage.TxOperation{Type: storage.TxOperationPut, Collection: "docs", ID: "a", Vector: vector, Metadata: map[string]any{
		"name": value, "flag": true, "count": int64(3), "bytes": []byte{1, 2, 3},
		"nested": []any{map[string]any{"f": float32(2), "empty": nil}, []string{"a", "b"}, util.JSONNull{}},
	}}
}

func openLazyRow(t *testing.T) (*Engine, string, *recordValue) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "lazy.db")
	e := coordinationEngine(t, path)
	if err := e.createCollection("docs", storage.CollectionConfig{Dimension: 16}); err != nil {
		t.Fatal(err)
	}
	if _, err := e.CommitTxDurable(context.Background(), []storage.TxOperation{lazyRow("first")}); err != nil {
		t.Fatal(err)
	}
	if err := e.Close(); err != nil {
		t.Fatal(err)
	}
	reopened := coordinationEngine(t, path)
	r := reopened.state.Collections["docs"].Records["a"]
	if r.pending == nil || r.pending.metadata != nil || r.pending.vector != nil {
		t.Fatal("unexpected eager load")
	}
	return reopened, path, r
}

func TestLazySnapshotProjection(t *testing.T) {
	_, _, r := openLazyRow(t)
	cloneProjectedEntry(r, []string{})
	if r.pending.metadata != nil || r.pending.vector != nil {
		t.Fatal("empty projection decoded payload")
	}
	entry := cloneProjectedEntry(r, []string{"NAME"})
	if entry.Metadata["NAME"] != "first" || r.pending.vector != nil {
		t.Fatalf("wrong projection %+v", entry)
	}
	entry.Metadata["NAME"] = "mutated"
	if !reflect.DeepEqual(cloneEntry(r).Metadata, lazyRow("first").Metadata) {
		t.Fatal("lost metadata")
	}
}

func TestLazySnapshotConcurrentReads(t *testing.T) {
	e, _, _ := openLazyRow(t)
	col, err := e.GetCollection("docs")
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for range 12 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			entry, err := col.Get(context.Background(), "a")
			if err != nil {
				t.Error(err)
				return
			}
			if entry.Vector[15] != 42 || entry.Metadata["name"] != "first" {
				t.Error("shared mutable result")
			}
			entry.Vector[15] = 0
			entry.Metadata["name"] = "mutated"
		}()
	}
	wg.Wait()
}

func TestLazySnapshotUpdate(t *testing.T) {
	e, path, r := openLazyRow(t)
	first, err := e.LatestCommitLSN()
	if err != nil {
		t.Fatal(err)
	}
	if _, err = e.CommitTxDurable(context.Background(), []storage.TxOperation{lazyRow("second")}); err != nil {
		t.Fatal(err)
	}
	if r.pending != nil {
		t.Fatal("stale checkpoint bytes after update")
	}
	if err = e.Close(); err != nil {
		t.Fatal(err)
	}
	reopened := coordinationEngine(t, path)
	old, err := reopened.GetRecordAtLSN("docs", "a", first)
	if err != nil || old.Metadata["name"] != "first" {
		t.Fatalf("historical row %v %v", old, err)
	}
	row := reopened.state.Collections["docs"].Records["a"]
	if row.readMetadata()["name"] != "second" {
		t.Fatal("lost update")
	}
}

func TestLazySnapshotCopy(t *testing.T) {
	e, _, r := openLazyRow(t)
	backup := filepath.Join(t.TempDir(), "backup.db")
	if err := e.Backup(context.Background(), backup); err != nil {
		t.Fatal(err)
	}
	if r.pending.metadata != nil || r.pending.vector != nil {
		t.Fatal("backup materialized payload")
	}
	b := coordinationEngine(t, backup)
	row := b.state.Collections["docs"].Records["a"]
	want := lazyRow("first")
	if !reflect.DeepEqual(row.readMetadata(), want.Metadata) || !reflect.DeepEqual(row.readVector(), want.Vector) {
		t.Fatal("backup payload mismatch")
	}
}

func TestLazySnapshotMalformed(t *testing.T) {
	var enc util.BinaryEncoder
	op := lazyRow("first")
	enc.WriteVector(op.Vector)
	if err := enc.WriteMetadata(op.Metadata); err != nil {
		t.Fatal(err)
	}
	for n := range enc.Buf {
		d := util.BinaryDecoder{Data: enc.Buf[:n]}
		if err := new(recordValue).loadPayload(&d, new(labelCache), true); err == nil {
			t.Fatalf("accepted %d bytes", n)
		}
	}
}
