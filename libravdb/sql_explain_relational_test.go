package libravdb

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"testing"

	"github.com/xDarkicex/libravdb/internal/catalog"
)

func analyzeSQL(t testing.TB, db *Database, q string, params QueryParams) SQLExplainPlan {
	t.Helper()
	r, err := db.QueryWithParams(t.Context(), "EXPLAIN ANALYZE "+q, params)
	if err != nil {
		t.Fatalf("%s: %v", q, err)
	}
	if r.Total != 1 || len(r.Results) != 1 || len(r.Columns) != 1 || r.Columns[0] != SQLExplainColumn || len(r.ColumnTypes) != 1 || r.ColumnTypes[0] != catalog.TypeJSONB {
		t.Fatalf("bad shape for %s: %+v", q, r)
	}
	p, ok := r.Results[0].Metadata[SQLExplainColumn].(SQLExplainPlan)
	if !ok || p.ActualRows != p.RowsReturned || p.ExecutionTimeNanos != uint64(r.Took) {
		t.Fatalf("%s: %+v", q, p)
	}
	return p
}

func TestExplainRelational(t *testing.T) {
	db := pageFixture(t)
	for _, tc := range []struct {
		q, strategy          string
		rows, examined, hits uint64
	}{
		{"SELECT id FROM sym", "table_scan", 6, 6, 0},
		{"SELECT COUNT(*) FROM sym", "metadata_count", 1, 0, 0},
		{"SELECT id FROM sym WHERE name='A'", "table_scan", 2, 6, 0},
		{"SELECT id FROM sym WHERE id IN ('a','b','a')", "primary_key_lookup", 2, 2, 2},
		{"SELECT id FROM sym WHERE id='b' AND kind='y'", "primary_key_lookup", 0, 1, 1},
		{"SELECT id FROM sym WHERE kind='x' LIMIT 0", "empty_page", 0, 0, 0},
		{"SELECT kind,COUNT(*) AS n FROM sym GROUP BY kind", "aggregate", 2, 6, 0},
		{"SELECT a.id FROM sym a JOIN sym b ON a.id=b.id", "join", 6, 12, 0},
		{"SELECT id FROM sym ORDER BY RANDOM() LIMIT 2", "random_sample", 2, 6, 0},
		{"SELECT upper(name) AS label FROM sym WHERE id='a'", "primary_key_lookup", 1, 1, 1},
		{"WITH t AS (SELECT id FROM sym) SELECT id FROM t LIMIT 1", "cte", 1, 6, 0},
		{"SELECT id FROM sym WHERE name=';';", "table_scan", 0, 6, 0},
	} {
		t.Run(tc.q, func(t *testing.T) {
			db.ResetSQLStats()
			p := analyzeSQL(t, db, tc.q, nil)
			if p.Strategy != tc.strategy || p.RowsReturned != tc.rows || p.RowsExamined != tc.examined || p.IndexHits != tc.hits {
				t.Fatalf("got %+v want %+v", p, tc)
			}
			stats := db.SQLStats()
			if stats.Queries != 1 || stats.RowsExamined != p.RowsExamined || stats.RowsReturned != p.RowsReturned || stats.IndexHits != p.IndexHits {
				t.Fatalf("stats=%+v plan=%+v", stats, p)
			}
		})
	}
	p := analyzeSQL(t, db, "SELECT id FROM sym WHERE kind='x' ORDER BY name,line LIMIT 2 OFFSET 1", nil)
	if p.Collection != "sym" || p.Sort != "bounded_top_k" || p.PredicateRejections != 3 || p.ActualRows != 2 {
		t.Fatal(p)
	}
}

func TestExplainPreparedAndSnapshot(t *testing.T) {
	db := pageFixture(t)
	stmt := prepareForTest(t, db, "EXPLAIN ANALYZE SELECT id FROM sym WHERE id=$id LIMIT $n")
	for i, n := range []int{1, 0, 1} {
		r, err := stmt.Execute(t.Context(), QueryParams{"id": "b", "n": n})
		if err != nil {
			t.Fatal(err)
		}
		p := r.Results[0].Metadata[SQLExplainColumn].(SQLExplainPlan)
		if p.PlanReused != (i > 0) || p.RowsReturned != uint64(n) || p.IndexHits != uint64(n) || (n == 1 && p.Index != "PRIMARY") {
			t.Fatal(p)
		}
	}
	lsn, err := db.LatestCommitLSN(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	exec(t, db, "DELETE FROM sym WHERE id='a'")
	p := analyzeSQL(t, db, "SELECT id FROM sym AS OF LSN $lsn WHERE kind='x'", QueryParams{"lsn": int64(lsn)})
	if p.SnapshotLSN != lsn || p.RowsExamined != 6 || p.RowsReturned != 3 {
		t.Fatal(p)
	}
}

func TestExplainReadOnly(t *testing.T) {
	db := pageFixture(t)
	for _, q := range []string{"EXPLAIN ANALYZE DELETE FROM sym", "EXPLAIN ANALYZE SELECT id FROM sym; DELETE FROM sym", "EXPLAIN ANALYZE SELECT id FROM sym; SELECT id FROM sym", "EXPLAIN ANALYZE SELECT missing FROM sym", "EXPLAIN ANALYZE SELECT id FROM sym WHERE id=$id", "EXPLAIN SELECT id FROM sym"} {
		if _, err := db.Query(t.Context(), q); err == nil {
			t.Errorf("accepted %s", q)
		}
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := db.Query(ctx, "EXPLAIN ANALYZE SELECT id FROM sym WHERE kind='x'"); !errors.Is(err, context.Canceled) {
		t.Errorf("cancel: %v", err)
	}
	if p := analyzeSQL(t, db, "SELECT id FROM sym", nil); p.ActualRows != 6 {
		t.Fatal(p)
	}
}

func TestExplainRanking(t *testing.T) {
	db, v := hybridCorpus(t, 100, 8)
	params := QueryParams{"q": "common", "v": v}
	p := analyzeSQL(t, db, "SELECT id,BM25('words',$q) AS score FROM articles LIMIT 1", params)
	if p.Strategy != "bm25" || p.Index != "words" || p.RowsExamined != 100 || p.IndexHits != 1 || p.Ranking == nil || p.Ranking.BM25Candidates != 100 || p.Ranking.PostingsExamined != 100 {
		t.Fatalf("%+v %+v", p, p.Ranking)
	}
	for _, filter := range []bool{false, true} {
		q := hybridSelect
		n := uint64(100)
		if filter {
			q += " WHERE kind='doc'"
			n = 25
		}
		p = analyzeSQL(t, db, q+hybridOrder+" LIMIT 2", params)
		r := p.Ranking
		if p.Strategy != "reciprocal_rank_fusion" || p.RowsReturned != 2 || p.Index != "words" || r == nil || r.Mode != "exact" || r.TimeNanos > p.ExecutionTimeNanos || r.PostingsExamined != 100 || r.BM25Candidates != n || r.VectorCandidates != n || r.VectorDistances != n || r.BufferBytes == 0 {
			t.Fatalf("%+v %+v", p, r)
		}
		data, err := json.Marshal(p)
		if err != nil {
			t.Fatal(err)
		}
		var value map[string]any
		if err := json.Unmarshal(data, &value); err != nil || value["rows_returned"] != float64(2) || value["ranking"] == nil {
			t.Fatal(string(data), err)
		}
	}
}

func TestExplainConcurrent(t *testing.T) {
	db := pageFixture(t)
	errs := make(chan error, 16)
	for i := 0; i < cap(errs); i++ {
		go func() {
			n := i % 2
			r, err := db.QueryWithParams(t.Context(), "EXPLAIN ANALYZE SELECT id FROM sym WHERE id=$id LIMIT $n", QueryParams{"id": "a", "n": n})
			if err == nil {
				p := r.Results[0].Metadata[SQLExplainColumn].(SQLExplainPlan)
				if p.RowsExamined != uint64(n) || p.RowsReturned != uint64(n) {
					err = fmt.Errorf("mixed counters: %+v", p)
				}
			}
			errs <- err
		}()
	}
	for range cap(errs) {
		if err := <-errs; err != nil {
			t.Error(err)
		}
	}
}

func BenchmarkSQLExplain(b *testing.B) {
	db, v := hybridCorpus(b, 10000, 128)
	points := bmFixture(b, 10000, "plain")
	params := QueryParams{"q": "login", "v": v, "id": "1"}
	if p := analyzeSQL(b, points, "SELECT id FROM nodes WHERE id=$id", params); p.Strategy != "primary_key_lookup" || p.RowsExamined != 1 {
		b.Fatal(p)
	}
	for _, tc := range []struct {
		name, q string
		n       int
	}{
		{"Point", "SELECT id FROM nodes WHERE id=$id", 1},
		{"Scan", "SELECT id FROM articles WHERE kind='doc' ORDER BY title,id LIMIT 10", 10},
		{"Hybrid", hybridSelect + hybridOrder + " LIMIT 10", 10},
	} {
		target := db
		if tc.name == "Point" {
			target = points
		}
		for _, analyze := range []bool{false, true} {
			name, q := tc.name+"/Query", tc.q
			if analyze {
				name, q = tc.name+"/Analyze", "EXPLAIN ANALYZE "+q
			}
			b.Run(name, func(b *testing.B) {
				b.ReportAllocs()
				for b.Loop() {
					r, err := target.QueryWithParams(b.Context(), q, params)
					if err != nil {
						b.Fatal(err)
					}
					n := r.Total
					if analyze {
						n = int(r.Results[0].Metadata[SQLExplainColumn].(SQLExplainPlan).ActualRows)
					}
					if n != tc.n {
						b.Fatal(n)
					}
				}
			})
		}
	}
}

func TestExplainCacheIsolation(t *testing.T) {
	db := pageFixture(t)
	const q = "SELECT id AS pk, name AS label FROM sym WHERE id=$id"
	params := QueryParams{"id": "a"}
	r, err := db.QueryWithParams(t.Context(), q, params)
	if err != nil {
		t.Fatal(err)
	}
	r.Columns[1] = "changed"
	p := analyzeSQL(t, db, q, params)
	if !p.PlanReused || p.Strategy != "primary_key_lookup" {
		t.Fatal(p)
	}
	r, err = db.QueryWithParams(t.Context(), q, QueryParams{"id": "b"})
	if err != nil || len(r.Columns) != 2 || r.Columns[1] != "label" || r.Total != 1 || r.Results[0].Metadata["label"] != "A" {
		t.Fatalf("cached projection: %+v %v", r, err)
	}
}

func TestExplainEpochAndVector(t *testing.T) {
	db, v := hybridCorpus(t, 100, 8)
	p := analyzeSQL(t, db, "SELECT id FROM articles ORDER BY embedding <-> $v LIMIT 2", QueryParams{"v": v})
	if p.ActualRows != 2 || (p.Strategy != "vector_scan" && p.Strategy != "vector_index_rescore") || p.RowsExamined < 2 {
		t.Fatal(p)
	}
	s, err := db.NewSQLSession(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	if err := s.Exec("BEGIN EPOCH TRANSACTION"); err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := s.Exec("ROLLBACK"); err != nil {
			t.Error(err)
		}
	}()
	r, err := s.QueryWithParams("EXPLAIN ANALYZE "+hybridSelect+hybridOrder+" LIMIT 2", QueryParams{"v": v, "q": "common"})
	if err != nil {
		t.Fatal(err)
	}
	p = r.Results[0].Metadata[SQLExplainColumn].(SQLExplainPlan)
	if p.ActualRows != 2 || p.Ranking == nil || p.Ranking.VectorDistances != 100 || p.Ranking.BM25Candidates != 100 || p.Ranking.BufferBytes != 0 {
		t.Fatalf("epoch: %+v %+v", p, p.Ranking)
	}
}
