package libravdb

import (
	"context"
	"strconv"
	"strings"
	"testing"
)

func reuseSession(tb testing.TB) (*SQLSession, GraphEdgeBatch) {
	db := conflictScaleDB(tb, 0)
	b, _ := benchEdgeRows(128)
	for _, q := range []string{
		"CREATE GRAPH TABLE bench_graph (id TEXT PRIMARY KEY)",
		"CREATE EDGE TYPE IF NOT EXISTS BENCH_EDGE",
		"INSERT INTO bench_graph (id) VALUES ('root'),('" + strings.Join(b.Targets, "'),('") + "')",
	} {
		conflictSQL(tb, db, q)
	}
	s, err := db.NewSQLSession(context.Background())
	if err != nil {
		tb.Fatal(err)
	}
	tb.Cleanup(func() { s.Close() })
	return s, b
}

func BenchmarkEdgeEpochLifecycle(b *testing.B) {
	s, edges := reuseSession(b)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := s.Exec("BEGIN EPOCH TRANSACTION"); err != nil {
			b.Fatal(err)
		}
		if err := s.AddGraphEdges(edges); err != nil {
			b.Fatal(err)
		}
		if err := s.Exec("ROLLBACK"); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkVectorWriteStage(b *testing.B) {
	db := conflictScaleDB(b, 0)
	ctx := context.Background()
	_, err := db.CreateCollection(ctx, "vecstage", WithDimension(128), WithFlat())
	if err != nil {
		b.Fatal(err)
	}
	var ids [128]string
	for i := range ids {
		ids[i] = strconv.Itoa(i)
	}
	v := make([]float32, 128)
	for _, mode := range []string{"insert", "upsert"} {
		b.Run(mode, func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				tx, err := db.BeginTx(ctx)
				if err != nil {
					b.Fatal(err)
				}
				for _, id := range ids {
					if mode == "insert" {
						err = tx.Insert(ctx, "vecstage", id, v, nil)
					} else {
						err = tx.Upsert(ctx, "vecstage", id, v, nil)
					}
					if err != nil {
						b.Fatal(err)
					}
				}
				if err = tx.Rollback(ctx); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkVectorBatchWrite(b *testing.B) {
	db := conflictScaleDB(b, 0)
	ctx := context.Background()
	col, err := db.CreateCollection(ctx, "vecbatch", WithDimension(128), WithFlat())
	if err != nil {
		b.Fatal(err)
	}
	entries := make([]VectorEntry, 128)
	for i := range entries {
		entries[i] = VectorEntry{Vector: make([]float32, 128), Metadata: map[string]any{"number": i}}
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		for j := range entries {
			entries[j].ID = strconv.Itoa(i*128 + j)
		}
		if err := col.InsertBatch(ctx, entries); err != nil {
			b.Fatal(err)
		}
	}
}

func TestSessionGraphReuse(t *testing.T) {
	s, b := reuseSession(t)
	edgeSQL(t, s, "BEGIN EPOCH TRANSACTION")
	if err := s.AddGraphEdges(b); err != nil {
		t.Fatal(err)
	}
	first := s.epoch.graphs["bench_graph"]
	id := first.ID
	rows, _, _ := first.StagedOps()
	edgeSQL(t, s, "ROLLBACK")
	if rows[0].Collection != "" || rows[127].Src != 0 {
		t.Fatal("retained rolled back rows")
	}
	edgeSQL(t, s, "BEGIN EPOCH TRANSACTION")
	tx, err := s.epoch.GraphTxn("bench_graph")
	if err != nil {
		t.Fatal(err)
	}
	if tx != first || tx.ID == id || tx.StagedLen() != 0 {
		t.Fatal("expected fresh identity and empty reusable transaction")
	}
	b.Properties = make([][]byte, len(b.Targets))
	b.Properties[0] = []byte(`{"v":7}`)
	if err := s.AddGraphEdges(b); err != nil {
		t.Fatal(err)
	}
	reused, _, _ := tx.StagedOps()
	if &rows[0] != &reused[0] {
		t.Fatal("add array was not reused")
	}
	edgeSQL(t, s, "COMMIT")
	if rows[0].Properties != nil || rows[0].Collection != "" {
		t.Fatal("retained committed properties")
	}
	edgeSQL(t, s, "BEGIN EPOCH TRANSACTION")
	edgeSQL(t, s, "SAVEPOINT empty")
	b.Properties = nil
	if err := s.AddGraphEdges(b); err != nil {
		t.Fatal(err)
	}
	edgeSQL(t, s, "ROLLBACK TO SAVEPOINT empty")
	if err := s.AddGraphEdges(b); err != nil {
		t.Fatal(err)
	}
	edgeSQL(t, s, "ROLLBACK")
	result := edgeSQL(t, s, "MATCH (a:bench_graph)-[e:BENCH_EDGE]->(b:bench_graph) RETURN b.id AS dst, e.v AS v")
	if len(result.Results) != 128 {
		t.Fatalf("got %d committed edges", len(result.Results))
	}
	for _, r := range result.Results {
		if r.Metadata["dst"] == "0" && r.Metadata["v"] == nil {
			t.Fatal("lost committed property")
		}
	}
}

func TestVectorStageBlockOwnership(t *testing.T) {
	db := conflictScaleDB(t, 0)
	ctx := context.Background()
	col, err := db.CreateCollection(ctx, "blocks", WithDimension(3), WithFlat())
	if err != nil {
		t.Fatal(err)
	}
	tx, err := db.BeginTx(ctx)
	if err != nil {
		t.Fatal(err)
	}
	v := []float32{0, 1, 2}
	for i := 0; i < 64; i++ {
		v[0] = float32(i + 1)
		if i%2 == 0 {
			err = tx.Insert(ctx, "blocks", strconv.Itoa(i), v, nil)
		} else {
			err = tx.Upsert(ctx, "blocks", strconv.Itoa(i), v, nil)
		}
		if err != nil {
			t.Fatal(err)
		}
	}
	clear(v)
	if err := tx.Commit(ctx); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 64; i++ {
		r, err := col.Get(ctx, strconv.Itoa(i))
		if err != nil || r.Vector[0] != float32(i+1) {
			t.Fatalf("row %d: %v %v", i, r.Vector, err)
		}
	}
}

// Subtract an empty epoch on the same warmed session. This also catches
// regressions that merely shift work from staging to rollback.
func TestSessionEdgeStageAllocations(t *testing.T) {
	s, b := reuseSession(t)
	run := func(add bool) {
		if err := s.Exec("BEGIN EPOCH TRANSACTION"); err != nil {
			t.Fatal(err)
		}
		if add {
			if err := s.AddGraphEdges(b); err != nil {
				t.Fatal(err)
			}
		}
		if err := s.Exec("ROLLBACK"); err != nil {
			t.Fatal(err)
		}
	}
	run(true)
	empty := testing.AllocsPerRun(25, func() { run(false) })
	batch := testing.AllocsPerRun(25, func() { run(true) })
	if batch > empty {
		t.Fatalf("batch allocated %.0f more objects than empty epoch", batch-empty)
	}
}
