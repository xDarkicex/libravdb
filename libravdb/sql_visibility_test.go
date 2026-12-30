package libravdb

import (
	"context"
	"sync"
	"testing"
)

func TestSQLRejectIncompletePredicates(t *testing.T) {
	db := openTempDB(t, "incomplete")
	defer db.Close()
	exec(t, db, "CREATE TABLE nodes (id TEXT PRIMARY KEY, name TEXT, kind TEXT)")
	exec(t, db, "INSERT INTO nodes (id,name,kind) VALUES ('a','AuthService','x'),('b','Login','y')")
	ctx := context.Background()
	for _, sql := range []string{
		"SELECT id FROM nodes WHERE unsupported_scalar(name) = 'login'",
		"SELECT id FROM nodes WHERE kind='x' OR unsupported_scalar(name) = 'login'",
		"SELECT id FROM nodes WHERE json_extract(name, '$.x') = 'none'",
		"SELECT a.id FROM nodes a JOIN nodes b ON a.id=b.id AND unsupported_scalar(b.name)='login'",
		"SELECT id FROM nodes ORDER BY unsupported_scalar(name)",
		"SELECT id FROM nodes ORDER BY kind, unsupported_scalar(name)",
		"SELECT id FROM nodes ORDER BY unsupported_scalar(name) LIMIT 1",
		"UPDATE nodes SET name='changed' WHERE kind='x' AND unsupported_scalar(name)='login'",
		"DELETE FROM nodes WHERE kind='x' AND unsupported_scalar(name)=$needle",
		"DELETE FROM nodes WHERE kind='x' AND name=unsupported_scalar('LOGIN')",
		"DELETE FROM nodes WHERE kind='x' AND unsupported_scalar(name) IN ('login')",
		"DELETE FROM nodes WHERE kind='x' AND unsupported_scalar(name) BETWEEN 'a' AND 'b'",
		"DELETE FROM nodes WHERE kind='x' AND (unsupported_scalar(name)='login' OR id='b')",
		"DELETE FROM nodes WHERE kind='x' AND to_tsvector(name) @@ to_tsquery('login')",
	} {
		if _, err := db.QueryWithParams(ctx, sql, QueryParams{"needle": "missing"}); err == nil {
			t.Errorf("accepted %s", sql)
		}
	}
	r, err := db.Query(ctx, "SELECT * FROM nodes ORDER BY id")
	if err != nil || r.Total != 2 || r.Results[0].Metadata["name"] != "AuthService" || r.Results[1].Metadata["name"] != "Login" {
		t.Fatalf("rows changed: %+v %v", r, err)
	}
}

func TestSQLPeerVisibility(t *testing.T) {
	path := t.TempDir() + "/shared.libravdb"
	open := func() *Database {
		db, err := Open(WithStoragePath(path), WithMetrics(false))
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := db.Close(); err != nil {
				t.Error(err)
			}
		})
		return db
	}
	a := open()
	exec(t, a, "CREATE TABLE nodes (id TEXT PRIMARY KEY, name TEXT)")
	exec(t, a, "CREATE INDEX idx_names ON nodes (name)")
	exec(t, a, "INSERT INTO nodes (id,name) VALUES ('a','first')")
	b := open()
	check := func(db *Database, name string, count int) {
		t.Helper()
		for _, sql := range []string{"SELECT * FROM nodes WHERE id=$id", "SELECT * FROM nodes WHERE name=$name", "SELECT * FROM nodes"} {
			want := count
			if sql == "SELECT * FROM nodes" {
				want++
			}
			r, err := db.QueryWithParams(context.Background(), sql, QueryParams{"id": "b", "name": name})
			if err != nil || r.Total != want || count == 1 && want == 1 && r.Results[0].Metadata["name"] != name {
				t.Errorf("%s want %d (%s), got %+v %v", sql, want, name, r, err)
			}
		}
	}
	check(b, "second", 0)
	exec(t, a, "INSERT INTO nodes (id,name) VALUES ('b','second')")
	check(b, "second", 1)
	exec(t, b, "UPDATE nodes SET name='updated' WHERE id='b'")
	check(a, "updated", 1)
	exec(t, a, "DELETE FROM nodes WHERE id='b'")
	check(b, "updated", 0)

	ctx := context.Background()
	exec(t, a, "INSERT INTO nodes (id,name) VALUES ('c','third')")
	lsn, err := a.LatestCommitLSN(ctx)
	if err != nil {
		t.Fatal(err)
	}
	const lookup = "SELECT * FROM nodes WHERE id='c'"
	snapshot, err := b.QueryAtLSN(ctx, lsn, lookup, nil, nil)
	if err != nil || snapshot.Total != 1 {
		t.Fatalf("peer snapshot: %+v %v", snapshot, err)
	}
	epoch, err := b.BeginEpochTx(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := epoch.Rollback(ctx); err != nil {
			t.Error(err)
		}
	}()
	exec(t, a, "DELETE FROM nodes WHERE id='c'")
	var readers sync.WaitGroup
	for range 8 {
		readers.Go(func() {
			r, err := b.Query(ctx, lookup)
			if err != nil || r.Total != 0 {
				t.Errorf("peer delete: %+v %v", r, err)
			}
		})
	}
	readers.Wait()
	pinned, err := epoch.Query(ctx, lookup, nil)
	if err != nil || pinned.Total != 1 {
		t.Fatalf("epoch lost pinned row: %+v %v", pinned, err)
	}

}

func BenchmarkSQLPeerVisibility(b *testing.B) {
	path := b.TempDir() + "/bench.libravdb"
	db, err := Open(WithStoragePath(path), WithMetrics(false))
	if err != nil {
		b.Fatal(err)
	}
	defer db.Close()
	ctx := context.Background()
	params := QueryParams{"id": "a"}
	run := func(sql string) {
		if _, err := db.QueryWithParams(ctx, sql, params); err != nil {
			b.Fatal(err)
		}
	}
	run("CREATE TABLE nodes (id TEXT PRIMARY KEY, name TEXT)")
	run("INSERT INTO nodes (id,name) VALUES ('a','first')")
	for _, tc := range []struct{ name, sql string }{
		{"Point", "SELECT * FROM nodes WHERE id=$id"},
		{"Scan", "SELECT * FROM nodes"},
		{"NoMatch", "UPDATE nodes SET name='updated' WHERE id=$id AND name='updated'"},
		{"Write", "UPDATE nodes SET name='first' WHERE id=$id AND name='first'"},
	} {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				run(tc.sql)
			}
		})
	}
}
