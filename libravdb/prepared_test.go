package libravdb

import (
	"context"
	"errors"
	"fmt"
	"reflect"
	"sync"
	"testing"
)

func prepareForTest(t *testing.T, db *Database, sql string) *PreparedStatement {
	t.Helper()
	s, err := db.Prepare(sql)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { s.Close() })
	return s
}

func TestNativePreparedStatement(t *testing.T) {
	db := openTempDB(t, "prepared")
	defer db.Close()
	ctx := context.Background()
	for _, sql := range []string{" ", "SELECT * FROM ("} {
		if _, err := db.Prepare(sql); err == nil {
			t.Fatalf("accepted %q", sql)
		}
	}
	exec(t, db, "CREATE TABLE nodes (id TEXT PRIMARY KEY, name TEXT)")
	insert := prepareForTest(t, db, "INSERT INTO nodes (id,name) VALUES ($id,$name)")
	if r, err := db.Query(ctx, "SELECT id FROM nodes"); err != nil || r.Total != 0 {
		t.Fatalf("prepare ran insert: %v %v", r, err)
	}
	for _, id := range []string{"a", "b"} {
		if _, err := insert.Execute(ctx, QueryParams{"id": id, "name": id}); err != nil {
			t.Fatal(err)
		}
	}
	stmt := prepareForTest(t, db, "SELECT * FROM nodes WHERE id=$id")
	check := func(id string) *SearchResults {
		t.Helper()
		r, err := stmt.Execute(ctx, QueryParams{"id": id})
		if err != nil || r.Total != 1 || r.Results[0].ID != id {
			t.Fatalf("lookup %s: %v %v", id, r, err)
		}
		return r
	}
	db.ResetSQLStats()
	check("a")
	check("b")
	if stats := db.SQLStats(); stats.PlanCacheHits != 1 || stats.PlanCacheMisses != 1 {
		t.Fatalf("%+v", stats)
	}
	if _, err := stmt.Execute(ctx, nil); err == nil {
		t.Fatal("missing binding reused a value")
	}
	check("b")
	exec(t, db, "ALTER TABLE nodes ADD COLUMN tag TEXT")
	exec(t, db, "UPDATE nodes SET tag='updated' WHERE id='a'")
	if got := check("a").Results[0].Metadata["tag"]; got != "updated" {
		t.Fatalf("stale projection %v", got)
	}
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := stmt.Execute(cancelled, nil); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	stmt.Close()
	stmt.Close()
	if _, err := stmt.Execute(ctx, QueryParams{"id": "a"}); err == nil {
		t.Fatal("used closed statement")
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := insert.Execute(ctx, nil); !errors.Is(err, ErrDatabaseClosed) {
		t.Fatal(err)
	}
	if _, err := db.Prepare("SELECT id FROM nodes"); !errors.Is(err, ErrDatabaseClosed) {
		t.Fatal(err)
	}
}

func TestNativePreparedConcurrent(t *testing.T) {
	db := openTempDB(t, "stmt-concurrent")
	defer db.Close()
	exec(t, db, "CREATE TABLE nodes (id TEXT PRIMARY KEY, name TEXT)")
	exec(t, db, "INSERT INTO nodes (id,name) VALUES ('a','foo'),('b','bar')")
	stmt := prepareForTest(t, db, "SELECT id FROM nodes WHERE id=$id")
	var wg sync.WaitGroup
	for i := range 8 {
		wg.Go(func() {
			for j := range 100 {
				id := []string{"a", "b"}[(i+j)%2]
				r, err := stmt.Execute(context.Background(), QueryParams{"id": id})
				if err != nil || r.Total != 1 || r.Results[0].ID != id {
					t.Errorf("lookup %s: %v %v", id, r, err)
					return
				}
			}
		})
	}
	wg.Wait()
}

func TestNativePreparedPeerVisibility(t *testing.T) {
	path := t.TempDir() + "/shared.db"
	writer, err := Open(WithStoragePath(path), WithMetrics(false))
	if err != nil {
		t.Fatal(err)
	}
	defer writer.Close()
	exec(t, writer, "CREATE TABLE nodes (id TEXT PRIMARY KEY, name TEXT)")
	exec(t, writer, "INSERT INTO nodes (id,name) VALUES ('a','first')")
	reader, err := Open(WithStoragePath(path), WithMetrics(false))
	if err != nil {
		t.Fatal(err)
	}
	defer reader.Close()
	stmt := prepareForTest(t, reader, "SELECT id,name FROM nodes WHERE id=$id")
	for _, want := range []string{"first", "second"} {
		if want == "second" {
			exec(t, writer, "UPDATE nodes SET name='second' WHERE id='a'")
		}
		r, err := stmt.Execute(context.Background(), QueryParams{"id": "a"})
		if err != nil || r.Total != 1 || r.Results[0].Metadata["name"] != want {
			t.Fatalf("expected %s: %v %v", want, r, err)
		}
	}
}

func TestNativePreparedSnapshotAndEviction(t *testing.T) {
	db := openTempDB(t, "stmt-history")
	defer db.Close()
	ctx := t.Context()
	exec(t, db, "CREATE TABLE nodes (id TEXT PRIMARY KEY)")
	exec(t, db, "INSERT INTO nodes (id) VALUES ('a')")
	old, err := db.LatestCommitLSN(ctx)
	if err != nil {
		t.Fatal(err)
	}
	exec(t, db, "INSERT INTO nodes (id) VALUES ('b')")
	live, err := db.LatestCommitLSN(ctx)
	if err != nil {
		t.Fatal(err)
	}
	stmt := prepareForTest(t, db, "SELECT id FROM nodes AS OF LSN $lsn ORDER BY id LIMIT $n OFFSET $skip")
	check := func(lsn uint64, offset int, want string) {
		t.Helper()
		r, err := stmt.Execute(ctx, QueryParams{"lsn": int64(lsn), "n": 1, "skip": offset})
		if err != nil || r.Total != 1 || r.Results[0].ID != want {
			t.Fatalf("expected %s: %v %v", want, r, err)
		}
	}
	check(old, 0, "a")
	for i := 0; i <= db.sqlPlanCache.maxEntries; i++ {
		if _, err := db.Query(ctx, fmt.Sprintf("SELECT id FROM nodes LIMIT %d", i+1)); err != nil {
			t.Fatal(err)
		}
	}
	db.ResetSQLStats()
	check(live, 1, "b")
	if stats := db.SQLStats(); stats.PlanCacheHits != 1 {
		t.Fatalf("evicted handle: %+v", stats)
	}
}

func TestNativePreparedHybridFallback(t *testing.T) {
	db := openTempDB(t, "stmt-hybrid")
	defer db.Close()
	exec(t, db, "CREATE TABLE articles (id TEXT PRIMARY KEY, title TEXT, embedding VECTOR(2))")
	exec(t, db, "INSERT INTO articles (id,title,embedding) VALUES ('a','alpha','[1,0]'),('b','beta','[0,1]')")
	exec(t, db, "CREATE INDEX words ON articles USING BM25 (title)")
	sql := hybridSelect + hybridOrder
	stmt := prepareForTest(t, db, sql)
	for _, params := range []QueryParams{
		{"q": "alpha", "v": []float32{1, 0}},
		{"q": "beta", "v": []float32{0, 1}},
		{"q": "absent", "v": []float32{1, 0}},
	} {
		want, err := db.QueryWithParams(t.Context(), sql, params)
		if err != nil {
			t.Fatal(err)
		}
		got, err := stmt.Execute(t.Context(), params)
		if err != nil || got.Total != 2 || !reflect.DeepEqual(got.Results, want.Results) {
			t.Fatalf("hybrid %v: got %v %v, want %v", params, got, err, want)
		}
	}
}
