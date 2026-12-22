package libravdb

import (
	"context"
	"testing"
)

func TestGraphBackupPreservesCommittedEdgesAndRemovals(t *testing.T) {
	db, _ := indexedDocuments(t)
	documentQuery(t, db, "DELETE FROM GRAPH_EDGES WHERE source = 'a' AND type = 'DOC_LINK' AND target = 'b'")
	for range 2 {
		path := t.TempDir() + "/backup.db"
		if err := db.Backup(context.Background(), path); err != nil {
			t.Fatal(err)
		}
		if err := db.Close(); err != nil {
			t.Fatal(err)
		}
		db, _ = openIndexedDocuments(t, path)
		rows := documentQuery(t, db, documentJoin+"a.document_id = 'page1'")
		if rows.Total != 1 || rows.Results[0].ID != "c|d" {
			t.Fatalf("wrong graph after backup %+v", rows)
		}
	}
}
