package libravdb

import (
	"errors"
	"fmt"
	"path/filepath"
	"sort"
	"strings"
	"testing"
	"time"
)

var expansionClock = func() int64 { return time.Now().UnixNano() }

func expansionDB(t testing.TB) *Database {
	t.Helper()
	db, err := Open(WithCypherMultiPathMatch(1000000), WithStoragePath(filepath.Join(t.TempDir(), "social.lvdb")), WithDurability(DurabilitySynchronous))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := db.Close(); err != nil {
			t.Error(err)
		}
	})
	var edges []string
	for i := range 128 {
		for j := range 6 {
			edges = append(edges, fmt.Sprintf("('u%d','Friend','u%d')", i, (i*7+j+1)%128))
		}
	}
	for _, s := range []string{"CREATE GRAPH TABLE User (id TEXT PRIMARY KEY, age INT)", "CREATE EDGE TYPE Friend"} {
		if _, err := db.Query(t.Context(), s); err != nil {
			t.Fatal(err)
		}
	}
	col, err := db.GetCollection("User")
	if err != nil {
		t.Fatal(err)
	}
	for i := range 128 {
		if err := col.Insert(t.Context(), fmt.Sprintf("u%d", i), nil, map[string]any{"age": int64(i % 36)}); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := db.Query(t.Context(), "INSERT INTO GRAPH_EDGES VALUES "+strings.Join(edges, ",")); err != nil {
		t.Fatal(err)
	}
	return db
}
func expansionQuery(h int, filter bool) string {
	if h == 0 {
		return "MATCH (n:User {id: $id}) RETURN n"
	}
	s := "MATCH (s:User {id: $id})" + strings.Repeat("-->()", h-1) + "-->(n:User)"
	if filter {
		s += " WHERE n.age >= 18"
	}
	s += " RETURN "
	if h > 1 {
		s += "DISTINCT "
	}
	return s + "n.id LIMIT 100"
}

// Mirrors FalkorDB/benchmark c7865793 read templates on a deterministic cyclic graph.
// SQL writes are local synchronous insert controls, not MERGE equivalents.
func BenchmarkFalkor(b *testing.B) {
	db := expansionDB(b)
	run := func(b *testing.B, s string) {
		b.ReportAllocs()
		samples := make([]int64, b.N)
		b.ResetTimer()
		for i := range b.N {
			params := QueryParams{"id": fmt.Sprintf("u%d", i%128)}
			start := expansionClock()
			_, err := db.QueryWithParams(b.Context(), s, params)
			samples[i] = expansionClock() - start
			if err != nil {
				b.Fatal(err)
			}
		}
		b.StopTimer()
		sort.Slice(samples, func(i, j int) bool { return samples[i] < samples[j] })
		for _, p := range []int{50, 95, 99} {
			b.ReportMetric(float64(samples[(b.N*p-1)/100])/1000, fmt.Sprintf("p%d-us", p))
		}
	}
	b.Run("vertex", func(b *testing.B) { run(b, expansionQuery(0, false)) })
	for h := 1; h <= 4; h++ {
		for _, f := range []bool{false, true} {
			b.Run(fmt.Sprintf("hop%d_filter%t", h, f), func(b *testing.B) { run(b, expansionQuery(h, f)) })
		}
	}
	chain := strings.Split(expansionQuery(4, false), " RETURN")[0]
	b.Run("count", func(b *testing.B) { run(b, chain+" RETURN count(*) AS total") })
	b.Run("multi_source", func(b *testing.B) {
		run(b, "MATCH (s:User)-->()-->()-->(n:User) RETURN DISTINCT n.id LIMIT 100")
	})
	b.Run("historical", func(b *testing.B) {
		db := expansionDB(b)
		lsn, err := db.LatestCommitLSN(b.Context())
		if err != nil {
			b.Fatal(err)
		}
		if _, err := db.Query(b.Context(), "INSERT INTO GRAPH_EDGES VALUES ('u0','Friend','u0')"); err != nil {
			b.Fatal(err)
		}
		s := expansionQuery(4, true)
		b.ReportAllocs()
		b.ResetTimer()
		for i := range b.N {
			if _, err := db.QueryAtLSN(b.Context(), lsn, s, QueryParams{"id": fmt.Sprintf("u%d", i%128)}, nil); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("parallel", func(b *testing.B) {
		b.ReportAllocs()
		b.RunParallel(func(pb *testing.PB) {
			i := 0
			for pb.Next() {
				i++
				if _, err := db.QueryWithParams(b.Context(), expansionQuery(i%5, false), QueryParams{"id": fmt.Sprintf("u%d", i%128)}); err != nil {
					b.Error(err)
					return
				}
			}
		})
	})
	for _, which := range []string{"vertex_write", "edge_write", "combined_write"} {
		b.Run(which, func(b *testing.B) {
			db := expansionDB(b)
			if _, err := db.Query(b.Context(), "CREATE EDGE TYPE NewLink"); err != nil {
				b.Fatal(err)
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := range b.N {
				s := fmt.Sprintf("INSERT INTO User (id,age) VALUES ('w%d',20)", i)
				if which == "edge_write" {
					s = fmt.Sprintf("INSERT INTO GRAPH_EDGES VALUES ('u%d','NewLink','u%d')", i/128, i%128)
				}
				if _, err := db.Query(b.Context(), s); err != nil {
					b.Fatal(err)
				}
				if which == "combined_write" {
					if _, err := db.Query(b.Context(), fmt.Sprintf("INSERT INTO GRAPH_EDGES VALUES ('u0','Friend','w%d')", i)); err != nil {
						b.Fatal(err)
					}
				}
			}
		})
	}
}

// Enumerate trails independently. The final vertex may repeat, a relationship may not.
func TestExpansionWorkload(t *testing.T) {
	db := expansionDB(t)
	for _, seed := range []int{0, 7, 19, 63, 127} {
		for h := 1; h <= 4; h++ {
			for _, filter := range []bool{false, true} {
				want := map[string]bool{}
				used := [128][6]bool{}
				count := 0
				var walk func(int, int)
				walk = func(v, left int) {
					if left == 0 {
						if !filter || v%36 >= 18 {
							want[fmt.Sprintf("u%d", v)] = true
							count++
						}
						return
					}
					for j := range 6 {
						if !used[v][j] {
							used[v][j] = true
							walk((v*7+j+1)%128, left-1)
							used[v][j] = false
						}
					}
				}
				walk(seed, h)
				sql := expansionQuery(h, filter)
				params := QueryParams{"id": fmt.Sprintf("u%d", seed)}
				r, err := db.QueryWithParams(t.Context(), sql, params)
				if err != nil {
					t.Fatal(err)
				}
				if len(r.Results) != min(100, len(want)) {
					t.Fatalf("%s seed=%d got %d want %d", sql, seed, len(r.Results), min(100, len(want)))
				}
				for _, row := range r.Results {
					id := fmt.Sprint(row.Metadata["id"])
					if !want[id] {
						t.Fatalf("duplicate or invalid %s", id)
					}
					delete(want, id)
				}
				r, err = db.QueryWithParams(t.Context(), strings.Split(sql, " RETURN")[0]+" RETURN count(*) AS total", params)
				if err != nil || len(r.Results) != 1 || fmt.Sprint(r.Results[0].Metadata["total"]) != fmt.Sprint(count) {
					t.Fatalf("%s want %d: %v %v", sql, count, r, err)
				}
			}
		}
	}
}

func TestFusedReference(t *testing.T) {
	db := expansionDB(t)
	ctx := t.Context()
	lsn, err := db.LatestCommitLSN(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = db.Query(ctx, "INSERT INTO GRAPH_EDGES VALUES ('u0','Friend','u0'), ('u0','Friend','u100')"); err != nil {
		t.Fatal(err)
	}
	for _, tail := range []string{" RETURN DISTINCT n.id SKIP 5 LIMIT 7", " RETURN count(*) AS total", " WHERE n.age >= 18 RETURN count(*) AS total", " WHERE n.age >= 18 RETURN DISTINCT n.id", " RETURN n.id LIMIT 20", " RETURN count(DISTINCT n.id) AS total", " WHERE n.age > 100 RETURN count(*) AS total"} {
		sql := "MATCH (s:User {id:'u0'})-->()-->()-->()-->(n:User)" + tail
		for _, snapshot := range []uint64{0, lsn} {
			query := func(sql string) string {
				var r *SearchResults
				var err error
				if snapshot == 0 {
					r, err = db.Query(ctx, sql)
				} else {
					r, err = db.QueryAtLSN(ctx, snapshot, sql, nil, nil)
				}
				if err != nil {
					t.Fatalf("%s: %v", sql, err)
				}
				var out strings.Builder
				for _, x := range r.Results {
					fmt.Fprintln(&out, x.ID, x.Metadata)
				}
				return out.String()
			}
			// Naming the intermediate forces the general relationship tracker.
			if got, want := query(sql), query(strings.Replace(sql, "()", "(z)", 1)); got != want {
				t.Fatalf("snapshot=%d %s got %.150s want %.150s", snapshot, sql, got, want)
			}
		}
	}
}

func TestFusedBudgetAfterLimit(t *testing.T) {
	db := expansionDB(t)
	db.config.cypherMultiPathWork = 2000
	for _, sql := range []string{
		"MATCH (s:User {id:'u0'})-->()-->()-->()-->(n:User) RETURN DISTINCT n.id LIMIT 1",
		"MATCH (s:User {id:'u0'})-->()-->()-->()-->(n:User) WHERE n.age >= 18 RETURN count(*) AS total",
	} {
		r, err := db.Query(t.Context(), sql)
		if r != nil || !errors.Is(err, ErrCypherMultiPathWorkBudget) {
			t.Fatalf("expected no results and exhausted budget, got %v %v", r, err)
		}
	}
}
