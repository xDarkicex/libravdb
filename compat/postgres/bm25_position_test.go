package pgwire

import (
	"database/sql"
	"testing"

	"github.com/xDarkicex/libravdb/libravdb"
)

func TestPGWireBM25Positions(t *testing.T) {
	db, err := libravdb.Open(libravdb.WithStoragePath(t.TempDir()+"/positions.db"), libravdb.WithMetrics(false))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	srv := startTestServer(t, db)
	defer srv.Close()
	client, err := sql.Open("pgx", "postgres://test:test@"+srv.Addr()+"/test?sslmode=disable")
	if err != nil {
		t.Fatal(err)
	}
	defer client.Close()
	for _, sql := range []string{"CREATE TABLE docs (id TEXT PRIMARY KEY, body TEXT)", "INSERT INTO docs (id,body) VALUES ('a','red fox'),('b','fox quick red')", "CREATE INDEX words ON docs USING BM25 (body)"} {
		if _, err := client.ExecContext(t.Context(), sql); err != nil {
			t.Fatal(err)
		}
	}
	for q, want := range map[string]string{`"red fox"`: "a", `"fox red"~1`: "b"} {
		var id string
		var rank float64
		if err := client.QueryRowContext(t.Context(), "SELECT id,BM25('words',$1) AS score FROM docs ORDER BY score DESC LIMIT 1", q).Scan(&id, &rank); err != nil || id != want || rank <= 0 {
			t.Fatalf("%s: %s %f %v", q, id, rank, err)
		}
	}
}
