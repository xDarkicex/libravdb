package libravdb

import (
	"context"
	"path/filepath"
	"strings"
	"testing"
)

func TestDurableGraphBlockJoinReopen(t *testing.T) {
	const n = 111990
	path := filepath.Join(t.TempDir(), "fanout.db")
	open := func() *Database {
		db, err := Open(WithStoragePath(path), WithMetrics(false), WithDurability(DurabilitySynchronous))
		if err != nil {
			t.Fatal(err)
		}
		return db
	}
	db := open()
	defer func() { db.Close() }()
	for _, q := range []string{
		"CREATE GRAPH TABLE docs (id TEXT PRIMARY KEY)",
		"CREATE GRAPH TABLE ents (id TEXT PRIMARY KEY)",
		"CREATE EDGE TYPE IF NOT EXISTS DURABLE_LINK",
		"INSERT INTO docs (id) VALUES ('root')",
	} {
		conflictSQL(t, db, q)
	}
	batch, _ := benchEdgeRows(n)
	for i := 0; i < n; i += 512 {
		conflictSQL(t, db, "INSERT INTO ents (id) VALUES ('"+strings.Join(batch.Targets[i:min(i+512, n)], "'),('")+"')")
	}
	s, err := db.NewSQLSession(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	edgeSQL(t, s, "BEGIN EPOCH TRANSACTION")
	if err := s.AddOutgoingEdges("docs", "root", "DURABLE_LINK", "ents", batch.Targets); err != nil {
		t.Fatal(err)
	}
	edgeSQL(t, s, "COMMIT")
	s.Close()
	verify := func() {
		r, err := db.QueryWithParams(context.Background(), "SELECT d.id AS doc_id, target.id AS ent_id FROM docs AS d JOIN MATCH (d)-[:DURABLE_LINK]->(target:ents) WHERE d.id = $did", QueryParams{"did": "root"})
		if err != nil {
			t.Fatal(err)
		}
		if len(r.Results) != n {
			t.Fatalf("count %d want %d", len(r.Results), n)
		}
		seen := make(map[string]bool, n)
		for _, v := range r.Results {
			id, _ := v.Metadata["ent_id"].(string)
			seen[id] = true
		}
		for _, id := range batch.Targets {
			if !seen[id] {
				t.Fatalf("lost %q", id)
			}
		}
	}
	verify()
	if err := db.storage.(interface{ Compact() error }).Compact(); err != nil {
		t.Fatal(err)
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	db = open()
	verify()
}
