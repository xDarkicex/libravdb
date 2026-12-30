package pgwire

import (
	"context"
	"testing"

	"github.com/xDarkicex/libravdb/libravdb"
)

func TestPostgreSQLFTS_SimpleQuery(t *testing.T) {
	ctx := context.Background()
	db, err := libravdb.Open(libravdb.WithStoragePath(":memory:pgwire_fts"), libravdb.WithMetrics(false))
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer db.Close()
	col, err := db.CreateCollection(ctx, "documents", libravdb.WithMetadataOnly(), libravdb.WithMetadataSchema(libravdb.MetadataSchema{
		"content": libravdb.StringField,
	}))
	if err != nil {
		t.Fatalf("CreateCollection: %v", err)
	}
	for _, row := range []struct{ id, content string }{
		{"d1", "security incident response"},
		{"d2", "gardening notes"},
	} {
		if err := col.Insert(ctx, row.id, nil, map[string]interface{}{"content": row.content}); err != nil {
			t.Fatalf("Insert %s: %v", row.id, err)
		}
	}

	srv := startTestServer(t, db)
	defer srv.Close()
	conn := dialTestServer(t, srv)
	defer conn.Close()
	doTestStartup(t, conn)

	sendSimpleQuery(t, conn, "SELECT id, ts_rank(to_tsvector(content), plainto_tsquery('security incident')) AS rank FROM documents WHERE to_tsvector(content) @@ plainto_tsquery('security incident') ORDER BY rank DESC")
	msgType, payload, err := ReadMessage(conn)
	if err != nil {
		t.Fatalf("RowDescription: %v", err)
	}
	if msgType != msgRowDescription {
		t.Fatalf("first response: got %q, want RowDescription", msgType)
	}
	cols := decodeRowDescription(t, payload)
	if len(cols) != 2 || cols[0].Name != "id" || cols[1].Name != "rank" || cols[1].TypeOID != OIDFloat8 {
		t.Fatalf("FTS RowDescription: %#v", cols)
	}
	rows := readDataRowsUntilComplete(t, conn)
	if len(rows) != 1 || rows[0][0] != "d1" {
		t.Fatalf("FTS DataRows: %#v", rows)
	}
	consumeReadyForQuery(t, conn)
	sendSimpleQuery(t, conn, "SELECT MATCH_OFFSETS(content,'incident') AS spans,SNIPPET(content,'incident',8) AS excerpt FROM documents WHERE id='d1'")
	msgType, payload, err = ReadMessage(conn)
	if err != nil || msgType != msgRowDescription {
		t.Fatalf("passages: %q %s %v", msgType, payload, err)
	}
	rows = readDataRowsUntilComplete(t, conn)
	if len(rows) != 1 || rows[0][0] != "[[9,17]]" || rows[0][1] != "…<mark>incident</mark>…" {
		t.Fatalf("passage rows: %#v", rows)
	}
	consumeReadyForQuery(t, conn)
}

func TestDescribeStatement_PostgreSQLFTS(t *testing.T) {
	db := openDescribeTestDB(t, "fts")
	defer db.Close()
	query := "SELECT ts_rank(to_tsvector(title), plainto_tsquery($query)) AS rank FROM docs WHERE to_tsvector(title) @@ plainto_tsquery($query)"
	params, cols, err := describeStatement(db, query, 1)
	if err != nil {
		t.Fatalf("describeStatement: %v", err)
	}
	if len(params) != 1 || params[0] != OIDText {
		t.Fatalf("FTS parameter OIDs: got %v, want [%d]", params, OIDText)
	}
	if len(cols) != 1 || cols[0].Name != "rank" || cols[0].TypeOID != OIDFloat8 {
		t.Fatalf("FTS columns: got %#v", cols)
	}
	params, _, err = describeStatement(db, "SELECT ts_rank(to_tsvector(title), plainto_tsquery($query), 2) AS rank FROM docs", 1)
	if err != nil {
		t.Fatalf("describe normalized FTS: %v", err)
	}
	if len(params) != 1 || params[0] != OIDText {
		t.Fatalf("normalized FTS parameter OIDs: got %v, want [%d]", params, OIDText)
	}
}

func TestDescribePassage(t *testing.T) {
	db := openDescribeTestDB(t, "passage")
	defer db.Close()
	params, cols, err := describeStatement(db, "SELECT SNIPPET(title,$1,$2) AS excerpt,MATCH_OFFSETS(title,$1) AS spans,BM25('words',$1) AS score FROM docs", 2)
	if err != nil || len(params) != 2 || params[0] != OIDText || params[1] != OIDInt4 || len(cols) != 3 || cols[0].TypeOID != OIDText || cols[1].TypeOID != OIDJSON || cols[2].TypeOID != OIDFloat8 {
		t.Fatalf("%v %+v %v", params, cols, err)
	}
}
