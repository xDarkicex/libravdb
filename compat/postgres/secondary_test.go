package pgwire

import (
	"database/sql"
	"encoding/json"
	"testing"

	_ "github.com/jackc/pgx/v5/stdlib"
	"github.com/xDarkicex/libravdb/libravdb"
)

func TestPGWireSecondaryPlan(t *testing.T) {
	db, err := libravdb.Open(libravdb.WithStoragePath(t.TempDir()+"/secondary.db"), libravdb.WithMetrics(false))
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
	for _, q := range []string{"CREATE TABLE sym (id TEXT PRIMARY KEY,name TEXT)", "INSERT INTO sym (id,name) VALUES ('a','One'),('b','Two')", "CREATE INDEX ix_name ON sym(name)"} {
		if _, err := client.ExecContext(t.Context(), q); err != nil {
			t.Fatal(err)
		}
	}
	for _, name := range []string{"One", "Two"} {
		var raw []byte
		if err := client.QueryRowContext(t.Context(), "EXPLAIN ANALYZE SELECT id FROM sym WHERE name=$1", name).Scan(&raw); err != nil {
			t.Fatal(err)
		}
		var p libravdb.SQLExplainPlan
		if err := json.Unmarshal(raw, &p); err != nil || p.Index != "ix_name" || p.RowsExamined != 1 || p.IndexHits != 1 || p.RowsReturned != 1 {
			t.Fatalf("%s: %v", raw, err)
		}
	}
	for _, q := range []string{"DROP INDEX ix_name", "CREATE INDEX ix_active ON sym(name) INCLUDE (id) WHERE name IS NOT NULL"} {
		if _, err := client.ExecContext(t.Context(), q); err != nil {
			t.Fatal(err)
		}
	}
	var raw []byte
	if err := client.QueryRowContext(t.Context(), "EXPLAIN ANALYZE SELECT id FROM sym WHERE name=$1", "Two").Scan(&raw); err != nil {
		t.Fatal(err)
	}
	var plan libravdb.SQLExplainPlan
	if err := json.Unmarshal(raw, &plan); err != nil || !plan.PartialIndex || !plan.CoveringIndex || plan.RowsReturned != 1 {
		t.Fatalf("%s: %v", raw, err)
	}
}
