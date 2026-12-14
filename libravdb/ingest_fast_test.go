package libravdb

import (
	"context"
	"fmt"
	"strings"
	"testing"

	"github.com/xDarkicex/libravdb/internal/storage/singlefile"
)

func BenchmarkUniqueBatch(b *testing.B) {
	db := conflictScaleDB(b, 0)
	conflictSQL(b, db, "CREATE TABLE accounts (id TEXT PRIMARY KEY,email TEXT UNIQUE,name TEXT)")
	for i := 0; i < 256; i += 32 {
		conflictSQL(b, db, accountBatch(i, 32))
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		b.StopTimer()
		sql := accountBatch(256+32*i, 32)
		b.StartTimer()
		conflictSQL(b, db, sql)
	}
}
func accountBatch(start, n int) string {
	rows := make([]string, n)
	for j := range rows {
		rows[j] = fmt.Sprintf("('a%d','e%d','test')", start+j, start+j)
	}
	return "INSERT INTO accounts (id,email,name) VALUES " + strings.Join(rows, ",") + " ON CONFLICT (email) DO UPDATE SET name=EXCLUDED.name"
}

func BenchmarkHNSWDeleteBatch(b *testing.B) {
	db := conflictScaleDB(b, 0)
	ctx := context.Background()
	col, err := db.CreateCollection(ctx, "vectors", WithDimension(8), WithHNSW(8, 32, 16))
	if err != nil {
		b.Fatal(err)
	}
	entries := make([]VectorEntry, 512+b.N)
	for i := range entries {
		entries[i] = VectorEntry{ID: fmt.Sprint(i), Vector: []float32{1, float32(i % 7), float32(i % 11), float32(i % 17), 1, 2, 3, 4}}
	}
	if err := col.InsertBatch(ctx, entries); err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := col.Delete(ctx, entries[i].ID); err != nil {
			b.Fatal(err)
		}
	}
}

func TestProjectedUniqueOwnership(t *testing.T) {
	db := conflictScaleDB(t, 0)
	conflictSQL(t, db, "CREATE TABLE accounts (id TEXT PRIMARY KEY,email TEXT UNIQUE,name TEXT)")
	conflictSQL(t, db, accountBatch(0, 64))
	before := db.SQLStats().RowsExamined
	res := conflictSQL(t, db, "INSERT INTO accounts (id,email,name) VALUES ('b','e0','X'),('c','e0','Y'),('d','e90','Z') ON CONFLICT (email) DO UPDATE SET name = name || EXCLUDED.name RETURNING id,name")
	if got := db.SQLStats().RowsExamined - before; got != 64 {
		t.Fatalf("expected one scan, got %d", got)
	}
	if len(res.Results) != 3 || res.Results[1].ID != "a0" || res.Results[1].Metadata["name"] != "testXY" {
		t.Fatalf("wrong owner: %+v", res)
	}
	_, err := db.Query(context.Background(), "INSERT INTO accounts (id,email,name) VALUES ('b','e0','X') ON CONFLICT (email) DO UPDATE SET email='e1'")
	if err == nil {
		t.Fatal("key-changing update overwrote another owner")
	}
	res = conflictSQL(t, db, "INSERT INTO accounts (id,email,name) VALUES ('u','e0','e80'),('v','e0','free') ON CONFLICT (email) DO UPDATE SET email=EXCLUDED.name RETURNING id,email")
	if len(res.Results) != 2 || res.Results[1].ID != "v" {
		t.Fatalf("old binding retained: %+v", res)
	}
}

func TestTupleUniqueFraming(t *testing.T) {
	cols := []string{"a", "b"}
	key := func(a, b string) string {
		k, ok := namedUniqueKey("", map[string]any{"a": a, "b": b}, cols)
		if !ok {
			t.Fatal("missing key")
		}
		return k
	}
	if key("a\x00b", "c") == key("a", "b\x00c") {
		t.Fatal("ambiguous tuple")
	}
	if _, ok := namedUniqueKey("", map[string]any{"a": nil, "b": ""}, cols); ok {
		t.Fatal("null participates in unique constraint")
	}
}

func TestOutgoingEdgeBatch(t *testing.T) {
	db := conflictScaleDB(t, 0)
	s, err := db.NewSQLSession(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	query := func(sql string) *SearchResults {
		t.Helper()
		r, err := s.Query(sql)
		if err != nil {
			t.Fatal(err)
		}
		return r
	}
	query("CREATE GRAPH TABLE srcs (id TEXT PRIMARY KEY)")
	query("CREATE GRAPH TABLE dsts (id TEXT PRIMARY KEY)")
	query("CREATE EDGE TYPE IF NOT EXISTS BATCH_TEST")
	query("INSERT INTO srcs (id) VALUES ('s')")
	query("INSERT INTO dsts (id) VALUES ('a'),('b')")
	const match = "MATCH (d:dsts)<-[:BATCH_TEST]-(s:srcs) RETURN d.id AS dst"
	batch := func(ids ...string) error { return s.AddOutgoingEdges("srcs", "s", "BATCH_TEST", "dsts", ids) }
	checkBatch(t, query, batch, match)
}
func checkBatch(t *testing.T, query func(string) *SearchResults, batch func(...string) error, match string) {
	t.Helper()
	if batch("a") == nil {
		t.Fatal("missing epoch accepted")
	}
	query("BEGIN EPOCH TRANSACTION")
	if batch("a", "missing") == nil || len(query(match).Results) != 0 {
		t.Fatal("bad batch left a prefix")
	}
	if err := batch("a", "b"); err != nil {
		t.Fatal(err)
	}
	query("ROLLBACK")
	if len(query(match).Results) != 0 {
		t.Fatal("rolled-back edges visible")
	}
	query("BEGIN EPOCH TRANSACTION")
	if err := batch("a", "b"); err != nil {
		t.Fatal(err)
	}
	query("COMMIT")
	if len(query(match).Results) != 2 {
		t.Fatal("missing incoming edges")
	}
}

func TestHNSWCandidateIsolation(t *testing.T) {
	ctx := context.Background()
	path := t.TempDir() + "/hnsw.libravdb"
	db, err := Open(WithStoragePath(path))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { db.Close() }()
	col, err := db.CreateCollection(ctx, "vectors", WithDimension(8), WithHNSW(8, 32, 16))
	if err != nil {
		t.Fatal(err)
	}
	rows := make([]VectorEntry, 128)
	for i := range rows {
		rows[i] = VectorEntry{ID: fmt.Sprint(i), Vector: []float32{1, float32(i), 1, 2, 3, 4, 5, 6}}
	}
	if err := col.InsertBatch(ctx, rows); err != nil {
		t.Fatal(err)
	}
	verifyHNSWFailedCommit(t, col)
	exerciseHNSW(t, db, col)
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	db, err = Open(WithStoragePath(path))
	if err != nil {
		t.Fatal(err)
	}
	col, err = db.GetCollection("vectors")
	if err != nil {
		t.Fatal(err)
	}
	verifyHNSW(t, col)
}

func exerciseHNSW(t *testing.T, db *Database, col *Collection) {
	t.Helper()
	ctx := context.Background()
	err := db.WithTx(ctx, func(tx Tx) error {
		if err := tx.Delete(ctx, "vectors", "0"); err != nil {
			return err
		}
		return fmt.Errorf("intentional rollback")
	})
	if err == nil || col.GetIndex().Size() != 128 {
		t.Fatal("aborted delete published")
	}
	if err := col.Delete(ctx, "0"); err != nil {
		t.Fatal(err)
	}
	err = db.WithTx(ctx, func(tx Tx) error { return tx.Insert(ctx, "vectors", "new", []float32{0, 0, 0, 0, 0, 0, 0, 1}, nil) })
	if err != nil {
		t.Fatal(err)
	}
	verifyHNSW(t, col)
}

func verifyHNSW(t *testing.T, col *Collection) {
	t.Helper()
	ctx := context.Background()
	if col.GetIndex().Size() != 128 {
		t.Fatal("wrong index size", col.GetIndex().Size())
	}
	if _, err := col.Get(ctx, "0"); err == nil {
		t.Fatal("deleted row visible")
	}
	result, err := col.Search(ctx, []float32{0, 0, 0, 0, 0, 0, 0, 1}, 16)
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Results) == 0 || result.Results[0].ID != "new" {
		t.Fatal("missing nearest insert")
	}
	for _, row := range result.Results {
		if row.ID == "0" {
			t.Fatal("deleted node returned")
		}
	}
}

func verifyHNSWFailedCommit(t *testing.T, col *Collection) {
	t.Helper()
	before := col.GetIndex()
	called := false
	singlefile.SetTestCommitFailpoint(func() error { called = true; return fmt.Errorf("injected WAL failure") })
	defer singlefile.ClearTestCommitFailpoint()
	if err := col.Delete(context.Background(), "0"); err == nil || !called {
		t.Fatal("expected WAL failure", err)
	}
	if col.GetIndex() != before || before.Size() != 128 {
		t.Fatal("failed write replaced index")
	}
	if _, err := col.Get(context.Background(), "0"); err != nil {
		t.Fatal(err)
	}
}

// Detect a silent fallback to the full rebuild, even if search still passes.
func TestDetachedHNSWDoesNotShareLinks(t *testing.T) {
	db := conflictScaleDB(t, 0)
	ctx := context.Background()
	col, err := db.CreateCollection(ctx, "points", WithDimension(3), WithHNSW(8, 32, 16))
	if err != nil {
		t.Fatal(err)
	}
	rows := make([]VectorEntry, 64)
	for i := range rows {
		rows[i] = VectorEntry{ID: fmt.Sprint(i), Vector: []float32{float32(i), 1, 2}}
	}
	if err := col.InsertBatch(ctx, rows); err != nil {
		t.Fatal(err)
	}
	col.mu.Lock()
	defer col.mu.Unlock()
	base, err := col.storage.Get(ctx, "0")
	if err != nil {
		t.Fatal(err)
	}
	state := txCollectionState{collection: col, flat: &flatTxCollectionState{entries: []flatTxEntry{{id: "0", base: base, slot: &flatTxSlot{}}}}}
	candidate := state.copyHNSW(ctx)
	if candidate == nil {
		t.Fatal("unexpected full rebuild")
	}
	defer candidate.Close()
	if candidate.Size() != 63 || col.index.Size() != 64 {
		t.Fatal("live index mutated during preparation")
	}
}

func TestHNSWVectorValidation(t *testing.T) {
	for _, v := range [][]float32{{0, 0, 0}, {1, 0, 0}, {2, 3, 4}, {-0.005, 0.006, 100}} {
		normalized := vectorForIndex(CosineDistance, v)
		if !matchesIndexVector(CosineDistance, v, normalized) {
			t.Fatal("normalization mismatch", v)
		}
		other := append([]float32(nil), normalized...)
		other[0] += 1
		if matchesIndexVector(CosineDistance, v, other) {
			t.Fatal("stale vector accepted", v)
		}
	}
}
