package pgwire

import (
	"context"
	"database/sql"
	"net"
	"testing"

	_ "github.com/jackc/pgx/v5/stdlib"
	"github.com/xDarkicex/libravdb/libravdb"
)

func TestPGWireSQLFTSParameterized(t *testing.T) {
	ctx := context.Background()
	db, err := libravdb.Open(libravdb.WithStoragePath(t.TempDir()+"/pgwire_fts_driver"), libravdb.WithMetrics(false))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	col, err := db.CreateCollection(ctx, "documents", libravdb.WithMetadataOnly(), libravdb.WithMetadataSchema(libravdb.MetadataSchema{
		"content": libravdb.StringField,
	}))
	if err != nil {
		t.Fatal(err)
	}
	for _, row := range []struct{ id, content string }{
		{"d1", "security incident response"},
		{"d2", "gardening notes"},
	} {
		if err := col.Insert(ctx, row.id, nil, map[string]interface{}{"content": row.content}); err != nil {
			t.Fatal(err)
		}
	}

	srv := startTestServer(t, db)
	defer srv.Close()
	host, port, err := net.SplitHostPort(srv.Addr())
	if err != nil {
		t.Fatal(err)
	}
	sqlDB, err := sql.Open("pgx", "postgres://test:test@"+net.JoinHostPort(host, port)+"/test?sslmode=disable")
	if err != nil {
		t.Fatal(err)
	}
	defer sqlDB.Close()
	if err := sqlDB.PingContext(ctx); err != nil {
		t.Fatal(err)
	}
	rows, err := sqlDB.QueryContext(ctx, "SELECT id, ts_rank(to_tsvector(content), plainto_tsquery($1)) AS rank FROM documents WHERE to_tsvector(content) @@ plainto_tsquery($1) ORDER BY rank DESC", "security incident")
	if err != nil {
		t.Fatal(err)
	}
	defer rows.Close()
	if !rows.Next() {
		t.Fatal("parameterized FTS returned no rows")
	}
	var id string
	var rank float64
	if err := rows.Scan(&id, &rank); err != nil {
		t.Fatal(err)
	}
	if id != "d1" || rank <= 0 {
		t.Fatalf("parameterized FTS row id=%q rank=%v", id, rank)
	}
	if rows.Next() {
		t.Fatal("parameterized FTS returned an unrelated row")
	}
	if err := rows.Err(); err != nil {
		t.Fatal(err)
	}
}
