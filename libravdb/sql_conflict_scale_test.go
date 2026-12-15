package libravdb

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"
)

func rollbackTestEpoch(t testing.TB, ctx context.Context, ep *EpochTx) {
	t.Helper()
	if err := ep.Rollback(ctx); err != nil && !errors.Is(err, ErrEpochClosed) {
		t.Errorf("rollback epoch: %v", err)
	}
}

func conflictScaleDB(t testing.TB, size int) *Database {
	t.Helper()
	db, err := Open(WithStoragePath(t.TempDir()+"/scale.libravdb"), WithMetrics(false))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	conflictSQL(t, db, "CREATE TABLE docs (id TEXT PRIMARY KEY, title TEXT)")
	for i := 0; i < size; i += 128 {
		conflictSQL(t, db, conflictValues(i, min(128, size-i)))
	}
	return db
}

func conflictValues(start, n int) string {
	values := make([]string, n)
	for i := range values {
		values[i] = fmt.Sprintf("('d%d','value')", start+i)
	}
	return "INSERT INTO docs (id,title) VALUES " + strings.Join(values, ",")
}

func conflictSQL(t testing.TB, db *Database, sql string) *SearchResults {
	t.Helper()
	res, err := db.Query(context.Background(), sql)
	if err != nil {
		t.Fatal(err)
	}
	return res
}

const updateTitle = " ON CONFLICT (id) DO UPDATE SET title = EXCLUDED.title"

func TestIDConflictExaminesOnlyIncomingKeys(t *testing.T) {
	db := conflictScaleDB(t, 512)
	before := db.SQLStats().RowsExamined
	res := conflictSQL(t, db, "INSERT INTO docs (id,title) VALUES ('d1','first'),('new','added'),('d1','last')"+updateTitle+" RETURNING id,title")
	if got := db.SQLStats().RowsExamined - before; got > 2 {
		t.Fatalf("examined %d rows for two distinct IDs", got)
	}
	if res.Total != 3 {
		t.Fatalf("returned %d rows", res.Total)
	}
	col, err := db.GetCollection("docs")
	if err != nil {
		t.Fatal(err)
	}
	rec, err := col.Get(context.Background(), "d1")
	if err != nil || rec.Metadata["title"] != "last" {
		t.Fatalf("last write: %v %v", rec, err)
	}
}

func BenchmarkSQLConflictScale(b *testing.B) {
	for _, size := range []int{1024, 32768} {
		for _, kind := range []string{"insert", "upsert", "update"} {
			b.Run(fmt.Sprintf("%s/%d", kind, size), func(b *testing.B) {
				db := conflictScaleDB(b, size)
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					start := size + i*64
					if kind == "update" {
						start = 0
					}
					sql := conflictValues(start, 64)
					if kind != "insert" {
						sql += updateTitle
					}
					conflictSQL(b, db, sql)
				}
			})
		}
	}
}

func TestConflictEpochPointVisibility(t *testing.T) {
	ctx := context.Background()
	db := conflictScaleDB(t, 128)
	ep, err := db.BeginEpochTx(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer rollbackTestEpoch(t, ctx, ep)
	conflictSQL(t, db, "INSERT INTO docs (id,title) VALUES ('late','live')")
	if err := ep.Delete(ctx, "docs", "d0"); err != nil {
		t.Fatal(err)
	}
	before := db.SQLStats().RowsExamined
	for _, test := range []struct {
		values string
		want   int
	}{
		{"('d0','again'),('late','snapshot'),('d1','ignored')", 2},
		{"('d0','ignored'),('late','ignored'),('new','added'),('new','ignored')", 1},
	} {
		res, err := ep.Query(ctx, "INSERT INTO docs (id,title) VALUES "+test.values+" ON CONFLICT (id) DO NOTHING", nil)
		if err != nil {
			t.Fatal(err)
		}
		if res.Total != test.want {
			t.Fatalf("got %d affected, want %d", res.Total, test.want)
		}
	}
	if got := db.SQLStats().RowsExamined - before; got > 5 {
		t.Fatalf("epoch scanned %d rows", got)
	}
}

func TestConflictStatementRollback(t *testing.T) {
	db := conflictScaleDB(t, 1)
	conflictSQL(t, db, "CREATE TABLE limited (id TEXT PRIMARY KEY, title TEXT NOT NULL)")
	_, err := db.Query(context.Background(), "INSERT INTO limited (id,title) VALUES ('a','ok'), ('b',NULL)"+updateTitle)
	if err == nil {
		t.Fatal("invalid row accepted")
	}
	if got := conflictSQL(t, db, "SELECT * FROM limited").Total; got != 0 {
		t.Fatalf("partial write: %d", got)
	}
}

func BenchmarkEpochEndpointVisibility(b *testing.B) {
	for _, n := range []int{128, 4096} {
		b.Run(fmt.Sprint(n), func(b *testing.B) {
			db := conflictScaleDB(b, 1)
			ctx := context.Background()
			ep, err := db.BeginEpochTx(ctx)
			if err != nil {
				b.Fatal(err)
			}
			defer rollbackTestEpoch(b, ctx, ep)
			for i := 0; i < n; i += 128 {
				if _, err := ep.Query(ctx, conflictValues(i+1, 128), nil); err != nil {
					b.Fatal(err)
				}
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if _, err := ep.LookupNodeID(ctx, "docs", "d1"); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestEndpointVisibilityRewind(t *testing.T) {
	ctx := context.Background()
	db := conflictScaleDB(t, 2)
	ep, err := db.BeginEpochTx(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer rollbackTestEpoch(t, ctx, ep)
	if err := ep.Savepoint("start"); err != nil {
		t.Fatal(err)
	}
	if err := ep.Rename(ctx, "docs", "d0", "renamed", nil, nil); err != nil {
		t.Fatal(err)
	}
	checkEndpoint(t, ep, "d0", false)
	checkEndpoint(t, ep, "renamed", true)
	if err := ep.RollbackTo("start"); err != nil {
		t.Fatal(err)
	}
	// Regrow to the same log length with a different key before looking up.
	if err := ep.Delete(ctx, "docs", "d1"); err != nil {
		t.Fatal(err)
	}
	checkEndpoint(t, ep, "d0", true)
	checkEndpoint(t, ep, "renamed", false)
	checkEndpoint(t, ep, "d1", false)
}

func checkEndpoint(t *testing.T, ep *EpochTx, id string, want bool) {
	t.Helper()
	got, err := ep.recordVisible(context.Background(), "docs", id)
	if err != nil || got != want {
		t.Fatalf("%s visible=%v, want %v, error %v", id, got, want, err)
	}
}

func TestGraphIDConflictSequentialAssignments(t *testing.T) {
	db := conflictScaleDB(t, 0)
	conflictSQL(t, db, "CREATE GRAPH TABLE items (id TEXT PRIMARY KEY, title TEXT)")
	conflictSQL(t, db, "INSERT INTO items (id,title) VALUES ('a','old'), ('b','keep')")
	before := db.SQLStats().RowsExamined
	res := conflictSQL(t, db, "INSERT INTO items (id,title) VALUES ('a','1'),('a','2'),('c','3'),('c','4') ON CONFLICT (id) DO UPDATE SET title = title || EXCLUDED.title RETURNING id,title")
	if got := db.SQLStats().RowsExamined - before; got != 1 {
		t.Fatalf("examined %d records, want one hit", got)
	}
	want := []string{"old1", "old12", "3", "34"}
	if len(res.Results) != len(want) {
		t.Fatalf("returned %d rows", len(res.Results))
	}
	for i, row := range res.Results {
		if row.Metadata["title"] != want[i] {
			t.Fatalf("row %d: got %+v, want %q", i, row, want[i])
		}
	}
}
