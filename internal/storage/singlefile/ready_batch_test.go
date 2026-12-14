package singlefile

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/xDarkicex/libravdb/internal/index"
	"github.com/xDarkicex/libravdb/internal/storage"
)

func TestReadyBatchRequiresSuccessfulSync(t *testing.T) {
	db, err := New(filepath.Join(t.TempDir(), "batch.libravdb"), WithWALSync(false))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	col, err := db.CreateCollection("vectors", &storage.CollectionConfig{Dimension: 3})
	if err != nil {
		t.Fatal(err)
	}
	e := db.(*Engine)
	failure := errors.New("injected batch sync error")
	e.walSync = true
	e.walSyncFn = func(*os.File) error { return failure }
	defer func() { e.walSyncFn = nil }()
	entries := make([]*index.VectorEntry, batchSize/2)
	for i := range entries {
		entries[i] = &index.VectorEntry{ID: fmt.Sprint(i), Vector: []float32{1, 2, 3}}
	}
	ctx := context.Background()
	if err := col.InsertBatch(ctx, entries); !errors.Is(err, failure) {
		t.Fatalf("sync error: %v", err)
	}
	for _, entry := range entries {
		if found, err := col.Exists(ctx, entry.ID); err != nil || found {
			t.Fatalf("failed row %s visible=%t: %v", entry.ID, found, err)
		}
	}
}
