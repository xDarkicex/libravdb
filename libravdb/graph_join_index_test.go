package libravdb

import (
	"context"
	"testing"
)

const documentJoin = "SELECT a.id AS src, b.id AS dst FROM entities a JOIN MATCH (a)-[:DOC_LINK]->(b:entities) WHERE "

func documentQuery(t *testing.T, db *Database, query string) *SearchResults {
	t.Helper()
	rows, err := db.Query(context.Background(), query)
	if err != nil {
		t.Fatalf("%s: %v", query, err)
	}
	return rows
}

func indexedDocuments(t *testing.T) (*Database, *Collection) {
	t.Helper()
	db, err := Open(WithStoragePath(t.TempDir() + "/docs.libravdb"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	for _, q := range []string{
		"CREATE GRAPH TABLE entities (id TEXT PRIMARY KEY, document_id TEXT, kind TEXT)",
		"CREATE EDGE TYPE DOC_LINK",
		"INSERT INTO entities (id,document_id,kind) VALUES ('a','page1','cell'),('b','page2','note'),('c','page1','note'),('d','page3','cell')",
		"INSERT INTO GRAPH_EDGES VALUES ('a','DOC_LINK','b')",
		"INSERT INTO GRAPH_EDGES VALUES ('c','DOC_LINK','d')",
		"CREATE INDEX entities_doc ON entities (document_id)",
	} {
		documentQuery(t, db, q)
	}
	col, err := db.GetCollection("entities")
	if err != nil {
		t.Fatal(err)
	}
	return db, col
}

func TestGraphJoinDocumentIndex(t *testing.T) {
	db, col := indexedDocuments(t)
	col.ResetMetadataLookupStats()
	db.ResetSQLStats()
	rows := documentQuery(t, db, documentJoin+"a.kind = 'cell' AND a.document_id = 'page1'")
	if rows.Total != 1 || rows.Results[0].ID != "a|b" {
		t.Fatalf("wrong residual predicate or destination: %+v", rows.Results)
	}
	if stats := db.SQLStats(); stats.RowsExamined != 2 || stats.IndexHits != 1 {
		t.Fatalf("expected only two source candidates: %+v", stats)
	}
	if stats := col.MetadataLookupStats(); stats.IndexRebuilds != 1 || stats.IndexRebuildRecords != 4 {
		t.Fatalf("unexpected build: %+v", stats)
	}
	checkWarmDocumentIndex(t, db, col)
}

func checkWarmDocumentIndex(t *testing.T, db *Database, col *Collection) {
	t.Helper()
	col.ResetMetadataLookupStats()
	for _, tc := range []struct {
		page  string
		count int
	}{{"page1", 2}, {"missing", 0}} {
		db.ResetSQLStats()
		rows, err := db.QueryWithParams(context.Background(), documentJoin+"a.document_id = $page", QueryParams{"page": tc.page})
		if err != nil {
			t.Fatal(err)
		}
		if rows.Total != tc.count || db.SQLStats().RowsExamined != uint64(tc.count) {
			t.Fatalf("%s: %d rows, stats %+v", tc.page, rows.Total, db.SQLStats())
		}
	}
	stats := col.MetadataLookupStats()
	if stats.IndexedLookups != 2 || stats.IndexRebuildRecords != 0 || stats.CandidateRecordsRead != 2 {
		t.Fatalf("unexpected warm work: %+v", stats)
	}
}

func TestGraphJoinDocumentIndexInvalidation(t *testing.T) {
	db, col := indexedDocuments(t)
	query := documentJoin + "a.document_id = 'page1'"
	documentQuery(t, db, query)
	documentQuery(t, db, "UPDATE entities SET document_id = 'page4' WHERE id = 'a'")
	if rows := documentQuery(t, db, query); rows.Total != 1 || rows.Results[0].ID != "c|d" {
		t.Fatalf("stale page1: %v", rows.Results)
	}
	if rows := documentQuery(t, db, documentJoin+"a.document_id = 'page4'"); rows.Total != 1 || rows.Results[0].ID != "a|b" {
		t.Fatalf("missing page4: %v", rows.Results)
	}
	documentQuery(t, db, "DROP INDEX entities_doc")
	col.ResetMetadataLookupStats()
	if rows := documentQuery(t, db, query); rows.Total != 1 || col.MetadataLookupStats().IndexedLookups != 0 {
		t.Fatal("unexpected result after DROP INDEX")
	}
}

func TestGraphJoinDocumentIndexFallbacks(t *testing.T) {
	db, col := indexedDocuments(t)
	col.ResetMetadataLookupStats()
	for _, tc := range []struct {
		where string
		count int
	}{
		{"a.document_id LIKE 'page%'", 2},
		{"a.document_id IN ('page1','page2')", 2},
		{"a.document_id != 'page1'", 0},
		{"a.id = 'a' AND a.document_id = 'page2'", 0},
	} {
		if rows := documentQuery(t, db, documentJoin+tc.where); rows.Total != tc.count {
			t.Fatalf("%s: got %d", tc.where, rows.Total)
		}
	}
	if stats := col.MetadataLookupStats(); stats.IndexedLookups != 0 {
		t.Fatalf("unexpected secondary lookup: %+v", stats)
	}
}

func TestGraphJoinDocumentDirectUpdate(t *testing.T) {
	db, col := indexedDocuments(t)
	query := documentJoin + "a.document_id = 'page1'"
	documentQuery(t, db, query)
	if err := col.Update(context.Background(), "a", nil, map[string]interface{}{"document_id": "moved"}); err != nil {
		t.Fatal(err)
	}
	if rows := documentQuery(t, db, query); rows.Total != 1 || rows.Results[0].ID != "c|d" {
		t.Fatalf("unexpected old posting: %+v", rows.Results)
	}
	rows := documentQuery(t, db, documentJoin+"a.document_id = 'moved' AND a.kind = 'cell'")
	if rows.Total != 1 || rows.Results[0].ID != "a|b" {
		t.Fatalf("partial update lost source fields: %+v", rows.Results)
	}
}
