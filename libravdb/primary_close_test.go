package libravdb

import (
	"context"
	"testing"
)

func requirePrimaryRecovery(t *testing.T, db *Database, restored, rebuilt uint64) {
	t.Helper()
	want := IndexRecoveryStats{RestoredIndexes: restored, RebuiltIndexes: rebuilt}
	if got := db.IndexRecoveryStats(); got != want {
		t.Fatalf("primary recovery %+v, want %+v", got, want)
	}
}

func TestPrimaryCloseRecovery(t *testing.T) {
	db, _ := indexedDocuments(t)
	path := db.config.StoragePath
	for i := 0; i < 2; i++ {
		if err := db.Close(); err != nil {
			t.Fatal(err)
		}
		reopened, col := openIndexedDocuments(t, path)
		requirePrimaryRecovery(t, reopened, 1, 0)
		checkWarmDocumentIndex(t, reopened, col)
		db = reopened
	}
}

func TestPrimaryBackupVacuumRecovery(t *testing.T) {
	db, _ := indexedDocuments(t)
	path := db.config.StoragePath
	backup := t.TempDir() + "/backup.libravdb"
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
		requirePrimaryRecovery(t, reopened, 1, 0)
		checkWarmDocumentIndex(t, reopened, col)
	}
}

func TestPrimaryWALRecovery(t *testing.T) {
	db, _ := indexedDocuments(t)
	if err := db.Vacuum(context.Background()); err != nil {
		t.Fatal(err)
	}
	documentQuery(t, db, "UPDATE entities SET document_id = 'other' WHERE id = 'a'")
	path := t.TempDir() + "/wal.libravdb"
	copyFile(t, db.config.StoragePath, path)
	reopened, _ := openIndexedDocuments(t, path)
	requirePrimaryRecovery(t, reopened, 1, 0)
	checkMovedDocument(t, reopened)
}

// Simulate a writer advancing storage after the close image was captured.
func TestPrimaryStaleCloseImageRebuild(t *testing.T) {
	db, col := indexedDocuments(t)
	path := db.config.StoragePath
	db.mu.Lock()
	closeStorage := db.prepareStorageClose()
	db.mu.Unlock()
	documentQuery(t, db, "UPDATE entities SET document_id = 'other' WHERE id = 'a'")
	if err := col.Close(); err != nil {
		t.Fatal(err)
	}
	if err := closeStorage(); err != nil {
		t.Fatal(err)
	}
	reopened, _ := openIndexedDocuments(t, path)
	requirePrimaryRecovery(t, reopened, 0, 1)
	checkMovedDocument(t, reopened)
}

func TestPrimaryCorruptImageRebuild(t *testing.T) {
	db, _ := indexedDocuments(t)
	path := db.config.StoragePath
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	corruptIndexChunk(t, path)
	reopened, _ := openIndexedDocuments(t, path)
	requirePrimaryRecovery(t, reopened, 0, 1)
	rows := documentQuery(t, reopened, documentJoin+"a.document_id = 'page1'")
	if rows.Total != 2 {
		t.Fatalf("unexpected rows after fallback: %+v", rows)
	}
}
