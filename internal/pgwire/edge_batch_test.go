package pgwire

import (
	"database/sql"
	"testing"

	"github.com/xDarkicex/libravdb/libravdb"
)

func TestGraphEdgeBatchBind(t *testing.T) {
	db, err := libravdb.Open(libravdb.WithStoragePath(t.TempDir() + "/edges.libravdb"))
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
	for _, stmt := range []string{
		"CREATE GRAPH TABLE ends (id TEXT PRIMARY KEY)",
		"CREATE EDGE TYPE IF NOT EXISTS BATCH_WIRE",
		"INSERT INTO ends (id) VALUES ('a'),('b'),('c')",
	} {
		if _, err := client.Exec(stmt); err != nil {
			t.Fatal(err)
		}
	}
	const insert = "INSERT INTO GRAPH_EDGES (source_table,source,type,target_table,target,properties) VALUES ('ends',$1,'BATCH_WIRE','ends',$2,$3),('ends',$4,'BATCH_WIRE','ends',$5,$6)"
	result, err := client.Exec(insert, "a", "b", `{"val":1}`, "b", "c", `{"val":2}`)
	if err != nil {
		t.Fatal(err)
	}
	if n, err := result.RowsAffected(); err != nil || n != 2 {
		t.Fatalf("affected %d: %v", n, err)
	}
}
