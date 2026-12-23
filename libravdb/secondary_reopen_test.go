package libravdb

import (
	"context"
	"testing"
)

func openIndexedDocuments(t *testing.T, path string, opts ...Option) (*Database, *Collection) {
	t.Helper()
	db, err := Open(append([]Option{WithStoragePath(path)}, opts...)...)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	col, err := db.GetCollection("entities")
	if err != nil {
		t.Fatal(err)
	}
	return db, col
}

func TestSecondaryCheckpointBeforeFirstQuery(t *testing.T) {
	db, _ := indexedDocuments(t)
	path := db.config.StoragePath
	documentQuery(t, db, "CREATE INDEX entities_kind ON entities (kind)")
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	reopened, col := openIndexedDocuments(t, path)
	checkWarmDocumentIndex(t, reopened, col)
	rows := documentQuery(t, reopened, documentJoin+"a.kind = 'cell'")
	if rows.Total != 1 || rows.Results[0].ID != "a|b" {
		t.Fatalf("wrong kind result: %+v", rows)
	}
	if stats := col.MetadataLookupStats(); stats.IndexRebuilds != 0 || stats.IndexedLookups != 3 {
		t.Fatalf("unexpected rebuild: %+v", stats)
	}
}

func TestSecondaryBackupAndVacuum(t *testing.T) {
	db, _ := indexedDocuments(t)
	path := db.config.StoragePath
	backup := t.TempDir() + "/copy.libravdb"
	if err := db.Backup(context.Background(), backup); err != nil {
		t.Fatal(err)
	}
	if err := db.Vacuum(context.Background()); err != nil {
		t.Fatal(err)
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	for _, file := range []string{path, backup} {
		reopened, col := openIndexedDocuments(t, file)
		rows, err := col.ListByMetadata(context.Background(), "document_id", "page1")
		if err != nil || len(rows) != 2 || col.MetadataLookupStats().IndexRebuilds != 0 {
			t.Fatalf("%s: rows=%d err=%v stats=%+v", file, len(rows), err, col.MetadataLookupStats())
		}
		reopened.Close()
	}
}

func TestSecondaryMutationAfterRestore(t *testing.T) {
	db, _ := indexedDocuments(t)
	path := db.config.StoragePath
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	reopened, col := openIndexedDocuments(t, path)
	checkWarmDocumentIndex(t, reopened, col)
	documentQuery(t, reopened, "UPDATE entities SET document_id = 'other' WHERE id = 'a'")
	checkMovedDocument(t, reopened)
	if err := reopened.Close(); err != nil {
		t.Fatal(err)
	}
	final, live := openIndexedDocuments(t, path)
	checkMovedDocument(t, final)
	if live.MetadataLookupStats().IndexRebuilds != 0 {
		t.Fatal("checkpoint did not save updated postings")
	}
}

func checkMovedDocument(t *testing.T, db *Database) {
	t.Helper()
	for page, want := range map[string]string{"other": "a|b", "page1": "c|d"} {
		rows := documentQuery(t, db, documentJoin+"a.document_id = '"+page+"'")
		if rows.Total != 1 || rows.Results[0].ID != want {
			t.Fatalf("page %s: %+v", page, rows)
		}
	}
}

// Copy the durable file before Close so the recovery image contains both
// checkpoint postings and a newer, committed WAL replacement.
func TestSecondaryWALInvalidatesCheckpoint(t *testing.T) {
	db, _ := indexedDocuments(t)
	if err := db.Vacuum(context.Background()); err != nil {
		t.Fatal(err)
	}
	documentQuery(t, db, "UPDATE entities SET document_id = 'other' WHERE id = 'a'")
	path := t.TempDir() + "/recovery.libravdb"
	copyFile(t, db.config.StoragePath, path)
	reopened, col := openIndexedDocuments(t, path)
	checkMovedDocument(t, reopened)
	if stats := col.MetadataLookupStats(); stats.IndexRebuilds != 1 {
		t.Fatalf("expected one fallback after replay: %+v", stats)
	}
}

func TestSecondaryNumericKeysDoNotDuplicateRows(t *testing.T) {
	db, _ := indexedDocuments(t)
	path := db.config.StoragePath
	documentQuery(t, db, "CREATE TABLE counts (id TEXT PRIMARY KEY, n INTEGER)")
	// Insert native integer metadata so each row has both text and numeric
	// posting keys. SQL literal insertion stores a string on this path.
	insertNumericPosting(t, db)
	documentQuery(t, db, "CREATE INDEX counts_n ON counts (n)")
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	reopened, _ := openIndexedDocuments(t, path)
	counts, err := reopened.GetCollection("counts")
	if err != nil {
		t.Fatal(err)
	}
	rows, err := counts.ListByMetadata(context.Background(), "n", int64(42))
	if err != nil || len(rows) != 1 || rows[0].ID != "x" {
		t.Fatalf("numeric lookup returned %v, %v", rows, err)
	}
	if stats := counts.MetadataLookupStats(); stats.CandidateRecordsRead != 1 || stats.IndexRebuilds != 0 {
		t.Fatalf("unexpected numeric lookup work: %+v", stats)
	}
}

func insertNumericPosting(t *testing.T, db *Database) {
	t.Helper()
	counts, err := db.GetCollection("counts")
	if err != nil {
		t.Fatal(err)
	}
	if err := counts.Insert(context.Background(), "x", nil, map[string]any{"n": int64(42)}); err != nil {
		t.Fatal(err)
	}
}
