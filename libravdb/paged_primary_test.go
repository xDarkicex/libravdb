//go:build darwin || linux

package libravdb

import (
	"context"
	"errors"
	"fmt"
	"os"
	"sync"
	"testing"

	"github.com/xDarkicex/libravdb/internal/storage/singlefile"
)

func pagedDocuments(t *testing.T, vacuum bool) (*Database, *Collection) {
	t.Helper()
	db, c := indexedDocuments(t)
	path := db.config.StoragePath
	rows := make([]VectorEntry, 4096)
	for i := range rows {
		rows[i] = VectorEntry{ID: fmt.Sprintf("row-%05d", i), Metadata: map[string]any{"document_id": "extra", "kind": "data", "n": i, "x": 1, "y": 2}}
	}
	if err := c.InsertBatch(context.Background(), rows); err != nil {
		t.Fatal(err)
	}
	if vacuum {
		if err := db.Vacuum(context.Background()); err != nil {
			t.Fatal(err)
		}
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	db, c = openIndexedDocuments(t, path)
	if _, ok := c.currentIndex().(*pagedPrimary); !ok {
		t.Fatalf("expected paged primary, got %T", c.currentIndex())
	}
	return db, c
}

func TestPagedWritableRecovery(t *testing.T) {
	for _, vacuum := range []bool{false, true} {
		t.Run(fmt.Sprint(vacuum), func(t *testing.T) {
			db, c := pagedDocuments(t, vacuum)
			checkWarmDocumentIndex(t, db, c)
			ctx := context.Background()
			if r, err := c.Get(ctx, "row-01000"); err != nil || r.Metadata["kind"] != "data" {
				t.Fatalf("%v %v", r, err)
			}
			if c.currentIndex().(*pagedPrimary).ready.Load() {
				t.Fatal("point lookup loaded entire tree")
			}
			documentQuery(t, db, "UPDATE entities SET document_id = 'other' WHERE id = 'a'")
			checkMovedDocument(t, db)
			documentQuery(t, db, "INSERT INTO entities (id,document_id,kind) VALUES ('z','new','note')")
			documentQuery(t, db, "INSERT INTO GRAPH_EDGES VALUES ('z','DOC_LINK','c')")
			if err := db.Close(); err != nil {
				t.Fatal(err)
			}
			final, live := openIndexedDocuments(t, db.config.StoragePath)
			checkMovedDocument(t, final)
			if r := documentQuery(t, final, documentJoin+"a.document_id = 'new'"); r.Total != 1 || r.Results[0].ID != "z|c" {
				t.Fatalf("wrong new edge: %v", r)
			}
			if _, err := live.Get(ctx, "row-01000"); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestPagedConcurrentReads(t *testing.T) {
	db, c := pagedDocuments(t, true)
	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			ctx := context.Background()
			for i := range 50 {
				id := fmt.Sprintf("row-%05d", i)
				if _, err := c.Get(ctx, id); err != nil {
					t.Error(err)
					return
				}
				node, err := db.GetNodeID(ctx, "entities", id)
				if err != nil {
					t.Error(err)
					return
				}
				if _, got, err := db.ResolveNodeID(ctx, node); err != nil || got != id {
					t.Errorf("resolve %d: %q %v", node, got, err)
					return
				}
			}
		})
	}
	wg.Wait()
}

func TestPagedWALSuffix(t *testing.T) {
	db, _ := pagedDocuments(t, true)
	documentQuery(t, db, "UPDATE entities SET document_id = 'other' WHERE id = 'a'")
	path := t.TempDir() + "/wal.libravdb"
	copyFile(t, db.config.StoragePath, path)
	restored, c := openIndexedDocuments(t, path)
	checkMovedDocument(t, restored)
	if _, ok := c.currentIndex().(*pagedPrimary); ok {
		t.Fatal("uncovered WAL skipped")
	}
}

func TestPagedPayloadChecksumOnFirstAccess(t *testing.T) {
	db, _ := pagedDocuments(t, true)
	path := db.config.StoragePath
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	// Compaction puts the snapshot after the four fixed pages. The first
	// four records are inline, so the first payload belongs to row-00000.
	file, err := os.OpenFile(path, os.O_RDWR, 0)
	if err != nil {
		t.Fatal(err)
	}
	var b [1]byte
	const off = 4*4096 + 16 + 9 + 12
	if _, err = file.ReadAt(b[:], off); err != nil {
		t.Fatal(err)
	}
	b[0] ^= 1
	if _, err = file.WriteAt(b[:], off); err != nil {
		t.Fatal(err)
	}
	if err = file.Close(); err != nil {
		t.Fatal(err)
	}
	_, c := openIndexedDocuments(t, path)
	ctx := context.Background()
	if _, err := c.Get(ctx, "row-04000"); err != nil {
		t.Fatal(err)
	}
	if _, err := c.Get(ctx, "row-00000"); !errors.Is(err, singlefile.ErrPageCorrupt) {
		t.Fatalf("corrupt page reported as %v", err)
	}
	if err := c.Insert(ctx, "bad", nil, nil); err == nil {
		t.Fatal("write admitted on corrupt snapshot")
	}
}
