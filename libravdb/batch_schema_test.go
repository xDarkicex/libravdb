package libravdb

import (
	"context"

	"errors"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/xDarkicex/libravdb/internal/index"
	"github.com/xDarkicex/libravdb/internal/storage"
)

func TestInsertBatchUsesSchemaAfterWriteAdmission(t *testing.T) {
	ctx := t.Context()
	path := filepath.Join(t.TempDir(), "batch.db")
	db, err := Open(WithStoragePath(path), WithMaxConcurrentWrites(1), WithMaxWriteQueueDepth(1))
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if db != nil {
			if err := db.Close(); err != nil {
				t.Error(err)
			}
		}
	}()
	c, err := db.CreateCollection(ctx, "docs", WithDimension(2), WithFlat())
	if err != nil {
		t.Fatal(err)
	}

	// Hold the sole permit so DDL completes while the batch is queued.
	release, err := c.acquireWrite(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if release != nil {
			release()
		}
	}()
	done := make(chan error, 1)
	go func() {
		done <- c.InsertBatch(ctx, []VectorEntry{
			{ID: "a", Vector: []float32{1, 0}},
			{ID: "b", Vector: []float32{0, 1}},
		})
	}()
	deadline := time.Now().Add(5 * time.Second)
	for {
		c.writes.mu.Lock()
		queued := c.writes.waiting == 1
		c.writes.mu.Unlock()
		if queued {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("batch did not enter write queue")
		}
		time.Sleep(time.Millisecond)
	}
	if !db.ddlMu.TryLock() {
		t.Fatal("queued batch blocked schema changes")
	}
	db.ddlMu.Unlock()
	_, err = db.Query(ctx, "ALTER TABLE docs ADD COLUMN required_field TEXT NOT NULL")
	release()
	release = nil
	batchErr := <-done
	if err != nil {
		t.Fatal(err)
	}
	if batchErr == nil || !strings.Contains(batchErr.Error(), "NOT NULL") {
		t.Errorf("expected NOT NULL violation, got %v", batchErr)
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	db, err = Open(WithStoragePath(path))
	if err != nil {
		t.Fatal(err)
	}
	c, err = db.GetCollection("docs")
	if err != nil {
		t.Fatal(err)
	}
	for _, id := range []string{"a", "b"} {
		if _, err := c.Get(ctx, id); !errors.Is(err, ErrRecordNotFound) {
			t.Errorf("expected %q absent after reopen, got %v", id, err)
		}
	}
}

// Check the other side of admission at the storage boundary, without timing
// a concurrent ALTER against a fast batch.
type schemaGuardStore struct {
	storage.Collection
	db *Database
}

func (s schemaGuardStore) InsertBatch(ctx context.Context, rows []*index.VectorEntry) error {
	if s.db.ddlMu.TryLock() {
		s.db.ddlMu.Unlock()
		return errors.New("schema can change during batch persistence")
	}
	return s.Collection.InsertBatch(ctx, rows)
}

func TestInsertBatchGuardsSchemaDuringPersistence(t *testing.T) {
	db, err := Open(WithStoragePath(filepath.Join(t.TempDir(), "batch.db")))
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := db.Close(); err != nil {
			t.Error(err)
		}
	}()
	c, err := db.CreateCollection(t.Context(), "docs", WithDimension(2), WithFlat(), WithSharding(false))
	if err != nil {
		t.Fatal(err)
	}
	c.storage = schemaGuardStore{Collection: c.storage, db: db}
	if err := c.InsertBatch(t.Context(), []VectorEntry{{ID: "a", Vector: []float32{1, 0}}}); err != nil {
		t.Fatal(err)
	}
}
