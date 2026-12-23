package libravdb

import (
	"context"
	"errors"
	"testing"

	"github.com/xDarkicex/libravdb/internal/index"
	"github.com/xDarkicex/libravdb/internal/storage"
)

type recoveryScanSpy struct {
	storage.Collection
	full, projected int
	failure         error
}

func (s *recoveryScanSpy) Iterate(_ context.Context, visit func(*index.VectorEntry) error) error {
	s.full++
	return visit(&index.VectorEntry{ID: "full", Vector: []float32{5}, Metadata: map[string]any{"key": "value"}})
}

func (s *recoveryScanSpy) IterateProjected(_ context.Context, columns []string, visit func(*index.VectorEntry) error) error {
	s.projected++
	if columns == nil || len(columns) != 0 {
		return errors.New("expected empty non-nil projection")
	}
	if err := visit(&index.VectorEntry{}); err != nil {
		return err
	}
	if err := visit(&index.VectorEntry{ID: "key", Ordinal: 12, Version: 3, GraphNodeID: 45}); err != nil {
		return err
	}
	return s.failure
}

func TestRecoveryBTreeProjection(t *testing.T) {
	spy := new(recoveryScanSpy)
	rows, err := recoveryEntries(context.Background(), spy, BTree)
	if err != nil || len(rows) != 1 || spy.full != 0 || spy.projected != 1 {
		t.Fatalf("scan %+v rows %v error %v", spy, rows, err)
	}
	row := rows[0]
	if row.ID != "key" || row.Ordinal != 12 || row.Version != 3 || row.GraphNodeID != 45 {
		t.Fatalf("lost key fields %+v", row)
	}
}

func TestRecoveryProjectionFailure(t *testing.T) {
	spy := &recoveryScanSpy{failure: errors.New("scan interrupted")}
	_, err := recoveryEntries(context.Background(), spy, BTree)
	if !errors.Is(err, spy.failure) || spy.full != 0 || spy.projected != 1 {
		t.Fatalf("scan %+v error %v", spy, err)
	}
}

func TestRecoveryFullScan(t *testing.T) {
	for _, kind := range []IndexType{HNSW, IVFPQ, BTree} {
		spy := new(recoveryScanSpy)
		var col storage.Collection = spy
		if kind == BTree {
			col = struct{ storage.Collection }{spy}
		}
		rows, err := recoveryEntries(context.Background(), col, kind)
		if err != nil || len(rows) != 1 || spy.full != 1 || spy.projected != 0 {
			t.Fatalf("kind %v scan %+v error %v", kind, spy, err)
		}
		if len(rows[0].Vector) != 1 || rows[0].Metadata["key"] != "value" {
			t.Fatalf("missing payload %+v", rows[0])
		}
	}
}

func TestRecoveryBTreeKeysOnReopen(t *testing.T) {
	db, _ := indexedDocuments(t)
	path := db.config.StoragePath
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	reopened, col := openIndexedDocuments(t, path)
	tree := col.GetIndex().(interface {
		Get(context.Context, string) (uint32, uint32, uint64, error)
	})
	ctx := context.Background()
	for _, id := range []string{"a", "b", "c", "d"} {
		row, err := col.storage.Get(ctx, id)
		if err != nil {
			t.Fatal(err)
		}
		ordinal, version, node, err := tree.Get(ctx, id)
		if err != nil || ordinal != row.Ordinal || version != uint32(row.Version) || node != row.GraphNodeID {
			t.Fatalf("%s got (%d,%d,%d,%v) storage %+v", id, ordinal, version, node, err, row)
		}
	}
	checkWarmDocumentIndex(t, reopened, col)
}
