//go:build darwin || linux

package libravdb

import (
	"context"
	"errors"
	"fmt"
	"os"
	"strings"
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
	if p, ok := c.currentIndex().(*pagedPrimary); !ok || p.ready.Load() || c.MetadataLookupStats().IndexRebuilds != 0 {
		t.Fatal("small WAL suffix forced full recovery")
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

func TestPagedOneShotChanges(t *testing.T) {
	db, _ := pagedDocuments(t, true)
	path := db.config.StoragePath
	ctx := context.Background()
	base, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	original, err := db.LatestCommitLSN(ctx)
	if err != nil {
		t.Fatal(err)
	}
	for _, sql := range []string{
		"INSERT INTO entities (id,document_id,kind) VALUES ('new','page1','note')",
		"INSERT INTO GRAPH_EDGES VALUES ('new','DOC_LINK','a')",
		"UPDATE entities SET document_id = 'other' WHERE id = 'a'",
		"DELETE FROM entities WHERE id='c'",
	} {
		documentQuery(t, db, sql)
		if err := db.Close(); err != nil {
			t.Fatal(err)
		}
		file, err := os.Stat(path)
		if err != nil {
			t.Fatal(err)
		}
		if file.Size() <= base.Size() || file.Size()-base.Size() > 65536 {
			t.Fatalf("unexpected WAL growth %d", file.Size()-base.Size())
		}
		var col *Collection
		db, col = openIndexedDocuments(t, path)
		if p, ok := col.currentIndex().(*pagedPrimary); !ok || p.ready.Load() {
			t.Fatal("expected sparse recovery")
		}
	}
	verify := func() {
		t.Helper()
		for page, want := range map[string]string{"page1": "new|a", "other": "a|b"} {
			rows := documentQuery(t, db, documentJoin+"a.document_id='"+page+"'")
			if rows.Total != 1 || rows.Results[0].ID != want {
				t.Fatalf("%s wanted %s got %v", page, want, rows.Results)
			}
		}
		if got := documentQuery(t, db, "SELECT id FROM entities WHERE id='c'"); got.Total != 0 {
			t.Fatal("deleted key visible")
		}
	}
	verify()
	if old, err := db.storage.(*singlefile.Engine).GetRecordAtLSN("entities", "a", original); err != nil || old == nil || old.Metadata["document_id"] != "page1" {
		t.Fatalf("historical row %v %v", old, err)
	}
	verify()
	if err := db.Vacuum(ctx); err != nil {
		t.Fatal(err)
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	db, _ = openIndexedDocuments(t, path)
	verify()
}

func TestPagedPartialTail(t *testing.T) {
	db, _ := pagedDocuments(t, true)
	documentQuery(t, db, "UPDATE entities SET document_id = 'other' WHERE id = 'a'")
	path := t.TempDir() + "/partial.libravdb"
	copyFile(t, db.config.StoragePath, path)
	file, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Truncate(path, file.Size()-1); err != nil {
		t.Fatal(err)
	}
	restored, c := openIndexedDocuments(t, path)
	if _, ok := c.currentIndex().(*pagedPrimary); ok {
		t.Fatal("truncated transaction used sparse recovery")
	}
	checkWarmDocumentIndex(t, restored, c)
}

func TestPagedPeerVacuum(t *testing.T) {
	first, _ := pagedDocuments(t, true)
	second, _ := openIndexedDocuments(t, first.config.StoragePath)
	documentQuery(t, first, "UPDATE entities SET document_id = 'other' WHERE id = 'a'")
	if err := first.Vacuum(context.Background()); err != nil {
		t.Fatal(err)
	}
	documentQuery(t, second, "INSERT INTO entities (id,document_id,kind) VALUES ('fresh','page5','note')")
	checkMovedDocument(t, second)
	if err := second.Close(); err != nil {
		t.Fatal(err)
	}
	restored, col := openIndexedDocuments(t, first.config.StoragePath)
	checkMovedDocument(t, restored)
	if _, err := col.Get(context.Background(), "fresh"); err != nil {
		t.Fatal(err)
	}
}

func TestPagedCheckpointAfterLargeWrite(t *testing.T) {
	db, c := pagedDocuments(t, true)
	path := db.config.StoragePath
	ctx := context.Background()
	text := strings.Repeat("a", 220<<10)
	if err := c.Insert(ctx, "large", nil, map[string]any{"kind": text, "a": text, "b": text, "c": text, "d": text, "document_id": "large-page"}); err != nil {
		t.Fatal(err)
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	_, restored := openIndexedDocuments(t, path)
	row, err := restored.Get(ctx, "large")
	if err != nil || row.Metadata["kind"] != text {
		t.Fatalf("missing large put, err=%v type=%T length=%d", err, row.Metadata["kind"], len(fmt.Sprint(row.Metadata["kind"])))
	}
	p, ok := restored.currentIndex().(*pagedPrimary)
	if !ok {
		t.Fatal("close did not checkpoint the large WAL")
	}
	if err := p.ensure(); err != nil {
		t.Fatal(err)
	}
	if p.Size() != 4101 {
		t.Fatalf("checkpoint tree contains %d entries", p.Size())
	}
}
