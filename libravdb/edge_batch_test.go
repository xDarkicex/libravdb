package libravdb

import (
	"context"
	"strconv"
	"strings"
	"testing"
)

const edgeInsert = "INSERT INTO GRAPH_EDGES (source_table,source,type,target_table,target,properties) VALUES "
const edgeMatch = "MATCH (a:batch_a)-[e:BATCH_REL]->(b:batch_b) RETURN b.id AS dst, e.note AS note"

func edgeSession(t *testing.T) *SQLSession {
	t.Helper()
	db := openTempDB(t, "edge_soa")
	t.Cleanup(func() { db.Close() })
	s, err := db.NewSQLSession(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { s.Close() })
	for _, sql := range []string{
		"CREATE GRAPH TABLE batch_a (id TEXT PRIMARY KEY)",
		"CREATE GRAPH TABLE batch_b (id TEXT PRIMARY KEY)",
		"CREATE EDGE TYPE IF NOT EXISTS BATCH_REL",
		"CREATE EDGE TYPE IF NOT EXISTS BATCH_BACK",
		"INSERT INTO batch_a (id) VALUES ('x'),('shared')",
		"INSERT INTO batch_b (id) VALUES ('y'),('z'),('shared')",
	} {
		edgeSQL(t, s, sql)
	}
	return s
}

func edgeSQL(t *testing.T, s *SQLSession, sql string) *SearchResults {
	t.Helper()
	r, err := s.Query(sql)
	if err != nil {
		t.Fatalf("%s: %v", sql, err)
	}
	return r
}

func TestMultiGraphEdgesAtomic(t *testing.T) {
	s := edgeSession(t)
	const first = "INSERT INTO GRAPH_EDGES VALUES ('x','BATCH_REL','y')"
	for _, tail := range []string{",", ",('x','BATCH_REL','absent')", ",('x','BATCH_REL','shared')", ",('x','BATCH_REL','z','[]')", ",('x','BATCH_REL',NULL)", " ('x','BATCH_REL','z')", ",('x','BATCH_REL','z',)"} {
		if _, err := s.Query(first + tail); err == nil {
			t.Fatalf("accepted %s", tail)
		}
	}
	if len(edgeSQL(t, s, edgeMatch).Results) != 0 {
		t.Fatal("bad batch left edges")
	}
	if r := edgeSQL(t, s, first+",('x','BATCH_REL','z');"); r.Total != 2 {
		t.Fatalf("affected %d", r.Total)
	}
	if len(edgeSQL(t, s, edgeMatch).Results) != 2 {
		t.Fatal("lost tuple")
	}
}

func TestMultiGraphEdgesOrdered(t *testing.T) {
	s := edgeSession(t)
	edgeSQL(t, s, "BEGIN EPOCH TRANSACTION")
	const rows = "('batch_a','x','BATCH_REL','batch_b','y',$p),('batch_b','shared','BATCH_BACK','batch_a','shared','{}'),($a,'x','BATCH_REL','batch_b','z','{}')"
	r, err := s.QueryWithParams(edgeInsert+rows, QueryParams{"a": "batch_a", "p": `{"note":"a,b)"}`})
	if err != nil || r.Total != 3 {
		t.Fatalf("result %+v error %v", r, err)
	}
	assertBatchOrder(t, s)
	edgeSQL(t, s, "SAVEPOINT keep")
	edgeSQL(t, s, "INSERT INTO GRAPH_EDGES VALUES ('y','BATCH_BACK','x')")
	edgeSQL(t, s, "ROLLBACK TO SAVEPOINT keep")
	assertBatchOrder(t, s)
	edgeSQL(t, s, "COMMIT")
	if len(edgeSQL(t, s, edgeMatch).Results) != 2 {
		t.Fatal("forward edges lost")
	}
	if len(edgeSQL(t, s, "MATCH (b:batch_b)-[:BATCH_BACK]->(a:batch_a) RETURN a.id AS dst").Results) != 1 {
		t.Fatal("reverse edge count")
	}
}

func assertBatchOrder(t *testing.T, s *SQLSession) {
	t.Helper()
	tx, err := s.epoch.GraphTxn("batch_b")
	if err != nil {
		t.Fatal(err)
	}
	ops := tx.OrderedStagedOps()
	if len(ops) != 3 {
		t.Fatalf("ops=%+v", ops)
	}
	for i, name := range []string{"batch_a", "batch_b", "batch_a"} {
		if ops[i].Collection != name {
			t.Fatalf("operation %d: %+v", i, ops[i])
		}
	}
}

func TestNativeGraphEdgesScratch(t *testing.T) {
	s := edgeSession(t)
	edgeSQL(t, s, "BEGIN EPOCH TRANSACTION")
	b := GraphEdgeBatch{SourceTables: []string{"batch_a", "batch_a"}, Sources: []string{"x", "x"}, Kinds: []string{"BATCH_REL", "BATCH_REL"}, TargetTables: []string{"batch_b", "batch_b"}, Targets: []string{"y", "z"}, Properties: [][]byte{nil, []byte("[]")}}
	if s.AddGraphEdges(b) == nil {
		t.Fatal("accepted bad properties")
	}
	w := &s.epoch.edgeScratch
	if len(w.nodes) != 0 || len(w.kinds) != 0 || len(w.rows) != 0 {
		t.Fatal("failed batch retained endpoint, kind or row scratch")
	}
	base := &w.rows[:cap(w.rows)][0]
	b.Properties = nil
	if err := s.AddGraphEdges(b); err != nil {
		t.Fatal(err)
	}
	if len(w.nodes) != 0 || len(w.kinds) != 0 || len(w.rows) != 0 || base != &w.rows[:cap(w.rows)][0] || base.Collection != "" {
		t.Fatal("scratch retained data or not reused")
	}
	b.Kinds = b.Kinds[:1]
	if s.AddGraphEdges(b) == nil {
		t.Fatal("accepted mismatched lengths")
	}
	if len(edgeSQL(t, s, edgeMatch).Results) != 2 {
		t.Fatal("prior batch changed")
	}
	edgeSQL(t, s, "ROLLBACK")
	if len(edgeSQL(t, s, edgeMatch).Results) != 0 {
		t.Fatal("rollback failed")
	}
}

func TestGraphEdgeBatchCacheScope(t *testing.T) {
	s := edgeSession(t)
	edgeSQL(t, s, "BEGIN EPOCH TRANSACTION")
	edgeSQL(t, s, "SAVEPOINT empty")
	edgeSQL(t, s, "INSERT INTO batch_b (id) VALUES ('new')")
	b := GraphEdgeBatch{
		SourceTables: []string{"batch_a", "batch_b", "batch_a"}, Sources: []string{"shared", "new", "shared"},
		Kinds:        []string{"BATCH_REL", "BATCH_BACK", "BATCH_REL"},
		TargetTables: []string{"batch_b", "batch_a", "batch_b"}, Targets: []string{"new", "shared", "shared"},
	}
	ctx := s.epoch.Context(context.Background())
	w := edgeScratch{nodes: make(map[endpointKey]edgeEndpoint), kinds: make(map[string]uint8)}
	if err := w.prepare(ctx, s.db, edgeInput{GraphEdgeBatch: b}); err != nil {
		t.Fatal(err)
	}
	if len(w.nodes) != 3 || len(w.kinds) != 2 || w.rows[0].Src == w.rows[2].Tgt {
		t.Fatal("cache conflated owners or failed to reuse endpoints")
	}
	if err := s.AddGraphEdges(b); err != nil {
		t.Fatal(err)
	}
	edgeSQL(t, s, "ROLLBACK TO SAVEPOINT empty")
	if s.AddGraphEdges(b) == nil {
		t.Fatal("stale provisional ID after rollback")
	}
	edgeSQL(t, s, "ROLLBACK")
}

func TestGraphEdgeBatchBoundaries(t *testing.T) {
	s := edgeSession(t)
	const row = "('batch_a','x','BATCH_REL','batch_b','y','{}')"
	for _, sql := range []string{
		edgeInsert + row + "; " + edgeInsert + row,
		edgeInsert + "('batch_a','x','BATCH_REL','batch_b','y'),('batch_a','x','BATCH_REL','batch_b','z','{}','{}')",
		edgeInsert + row + ",('batch_a','x','BATCH_REL','batch_b','z',$missing)",
		edgeInsert + row + ",('batch_a','x','UNKNOWN_BATCH_KIND','batch_b','z','{}')",
	} {
		if _, err := s.Query(sql); err == nil {
			t.Fatalf("accepted %s", sql)
		}
	}
	if len(edgeSQL(t, s, edgeMatch).Results) != 0 {
		t.Fatal("malformed statement left edges")
	}
}

func BenchmarkGraphEdgeIngest(b *testing.B) {
	db := conflictScaleDB(b, 0)
	const n = 128
	batch, rows := benchEdgeRows(n)
	s, err := db.NewSQLSession(context.Background())
	if err != nil {
		b.Fatal(err)
	}
	defer s.Close()
	for _, sql := range []string{
		"CREATE GRAPH TABLE bench_graph (id TEXT PRIMARY KEY)",
		"CREATE EDGE TYPE IF NOT EXISTS BENCH_EDGE",
		"INSERT INTO bench_graph (id) VALUES ('root'),('" + strings.Join(batch.Targets, "'),('") + "')",
	} {
		conflictSQL(b, db, sql)
	}
	const insert = "INSERT INTO GRAPH_EDGES (source_table,source,type,target_table,target) VALUES "
	multi := insert + strings.Join(rows, ",")
	b.Run("singleSQL", func(b *testing.B) {
		benchEdgeStage(b, s, func() error {
			for _, row := range rows {
				if err := s.Exec(insert + row); err != nil {
					return err
				}
			}
			return nil
		})
	})
	statements := make([]string, len(rows))
	for i, row := range rows {
		statements[i] = insert + row
	}
	b.Run("prebuiltSingleSQL", func(b *testing.B) {
		benchEdgeStage(b, s, func() error {
			for _, sql := range statements {
				if err := s.Exec(sql); err != nil {
					return err
				}
			}
			return nil
		})
	})
	b.Run("multiSQL", func(b *testing.B) { benchEdgeStage(b, s, func() error { return s.Exec(multi) }) })
	b.Run("native", func(b *testing.B) { benchEdgeStage(b, s, func() error { return s.AddGraphEdges(batch) }) })
}

func benchEdgeRows(n int) (GraphEdgeBatch, []string) {
	var batch GraphEdgeBatch
	rows := make([]string, n)
	for i := range rows {
		id := strconv.Itoa(i)
		batch.SourceTables = append(batch.SourceTables, "bench_graph")
		batch.TargetTables = append(batch.TargetTables, "bench_graph")
		batch.Sources = append(batch.Sources, "root")
		batch.Targets = append(batch.Targets, id)
		batch.Kinds = append(batch.Kinds, "BENCH_EDGE")
		rows[i] = "('bench_graph','root','BENCH_EDGE','bench_graph','" + id + "')"
	}
	return batch, rows
}

func benchEdgeStage(b *testing.B, s *SQLSession, stage func() error) {
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		b.StopTimer()
		if err := s.Exec("BEGIN EPOCH TRANSACTION"); err != nil {
			b.Fatal(err)
		}
		b.StartTimer()
		if err := stage(); err != nil {
			b.Fatal(err)
		}
		b.StopTimer()
		if err := s.Exec("ROLLBACK"); err != nil {
			b.Fatal(err)
		}
	}
}

func TestLiteralGraphEdgesSession(t *testing.T) {
	s := edgeSession(t)
	const row = `('batch_a','x','BATCH_REL','batch_b','y','{"note":"a,b)"}')`
	const bare = "INSERT INTO GRAPH_EDGES (source_table,source,type,target_table,target) VALUES ('batch_a','x','BATCH_REL','batch_b','z')"
	edgeSQL(t, s, "BEGIN EPOCH TRANSACTION")
	s.db.ResetSQLStats()
	if err := s.Exec(edgeInsert + row); err != nil {
		t.Fatal(err)
	}
	edgeSQL(t, s, "SAVEPOINT one")
	if r := edgeSQL(t, s, bare+";"); r.Total != 1 {
		t.Fatal(r.Total)
	}
	if _, err := s.Query(edgeInsert + row + "," + strings.Replace(row, "'y'", "'missing'", 1)); err == nil {
		t.Fatal("accepted missing target")
	}
	stats := s.db.SQLStats()
	if stats.Queries != 3 || stats.RowsReturned != 2 || stats.Errors != 1 {
		t.Fatalf("metrics %+v", stats)
	}
	tx, err := s.epoch.GraphTxn("batch_a")
	if err != nil {
		t.Fatal(err)
	}
	ops := tx.OrderedStagedOps()
	if len(ops) != 2 || len(ops[0].Properties) == 0 || ops[1].Properties != nil {
		t.Fatalf("unexpected operations %+v", ops)
	}
	edgeSQL(t, s, "ROLLBACK TO SAVEPOINT one")
	edgeSQL(t, s, "COMMIT")
	r := edgeSQL(t, s, edgeMatch)
	if len(r.Results) != 1 || r.Results[0].Metadata["note"] != "a,b)" {
		t.Fatalf("committed %+v", r.Results)
	}
}

func TestLiteralGraphEdgesFallback(t *testing.T) {
	s := edgeSession(t)
	edgeSQL(t, s, "BEGIN EPOCH TRANSACTION")
	const row = `('batch_a','x','BATCH_REL','batch_b','y','{"note":"O''Brien"}')`
	for _, suffix := range []string{",", ",('batch_a')", "; SELECT 1"} {
		if err := s.Exec(edgeInsert + strings.Replace(row, "O''Brien", "simple", 1) + suffix); err == nil {
			t.Fatalf("accepted %q", suffix)
		}
	}
	if err := s.Exec(edgeInsert + row); err != nil {
		t.Fatal(err)
	}
	edgeSQL(t, s, "COMMIT")
	r := edgeSQL(t, s, edgeMatch)
	if len(r.Results) != 1 || r.Results[0].Metadata["note"] != "O'Brien" {
		t.Fatalf("fallback %+v", r.Results)
	}
}

func BenchmarkGraphPropertyBatch(b *testing.B) {
	db := conflictScaleDB(b, 0)
	const n = 4096
	batch, _ := benchEdgeRows(n)
	s, err := db.NewSQLSession(context.Background())
	if err != nil {
		b.Fatal(err)
	}
	defer s.Close()
	conflictSQL(b, db, "CREATE GRAPH TABLE bench_graph (id TEXT PRIMARY KEY)")
	conflictSQL(b, db, "CREATE EDGE TYPE IF NOT EXISTS BENCH_EDGE")
	for i := 0; i < n; i += 256 {
		conflictSQL(b, db, "INSERT INTO bench_graph (id) VALUES ('"+strings.Join(batch.Targets[i:i+256], "'),('")+"')")
	}
	for i := range batch.Targets {
		batch.Sources[i] = batch.Targets[i/8]
		batch.Properties = append(batch.Properties, []byte(`{"sites":[{"line":42,"site":"s19384","ord":`+strconv.Itoa(i)+`}]}`))
	}
	b.Run("stage", func(b *testing.B) { benchEdgeStage(b, s, func() error { return s.AddGraphEdges(batch) }) })
}
