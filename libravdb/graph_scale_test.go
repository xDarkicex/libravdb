package libravdb

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"testing"
)

func scaleSize(t testing.TB) int {
	if os.Getenv("LIBRA_SCALE_N") == "" {
		return 10000
	}
	n, err := strconv.Atoi(os.Getenv("LIBRA_SCALE_N"))
	if err != nil || n < 128 || n > 1000000 {
		t.Fatal("LIBRA_SCALE_N must be 128..1000000")
	}
	return n
}

func seedScale(t testing.TB, db *Database, n int) {
	t.Helper()
	query := func(sql string) {
		if _, err := db.Query(t.Context(), sql); err != nil {
			t.Fatal(err)
		}
	}
	query("CREATE GRAPH TABLE User (id TEXT PRIMARY KEY, age INT)")
	query("CREATE EDGE TYPE Friend")
	c, err := db.GetCollection("User")
	if err != nil {
		t.Fatal(err)
	}
	for base := 0; base < n; base += 4096 {
		rows := make([]VectorEntry, min(n-base, 4096))
		for j := range rows {
			i := base + j
			rows[j] = VectorEntry{ID: fmt.Sprintf("u%d", i), Metadata: map[string]any{"age": int64(i % 36)}}
		}
		if err := c.InsertBatch(t.Context(), rows); err != nil {
			t.Fatal(err)
		}
	}
	for base := 0; base < n; base += 512 {
		var s strings.Builder
		s.WriteString("INSERT INTO GRAPH_EDGES VALUES ")
		for i := base; i < min(base+512, n); i++ {
			for j := 1; j <= 6; j++ {
				if i != base || j != 1 {
					s.WriteByte(',')
				}
				fmt.Fprintf(&s, "('u%d','Friend','u%d')", i, (i*7+j)%n)
			}
		}
		query(s.String())
	}
}

func scaleDB(t testing.TB, n int) *Database {
	dir := os.Getenv("LIBRA_SCALE_DIR")
	if dir == "" {
		dir = t.TempDir()
	}
	path := filepath.Join(dir, fmt.Sprintf("social-%d.lvdb", n))
	_, err := os.Stat(path)
	create := os.IsNotExist(err)
	db, err := Open(WithCypherMultiPathMatch(n+1000000), WithStoragePath(path), WithDurability(DurabilitySynchronous))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := db.Close(); err != nil {
			t.Error(err)
		}
	})
	if create {
		seedScale(t, db, n)
	}
	return db
}

// Any 100 distinct valid endpoints are legal without ORDER BY.
func checkScale(t testing.TB, r *SearchResults, n, seed, h int, filter bool) {
	t.Helper()
	checkScaleEdges(t, r, n, seed, h, filter, nil, 100)
}

func checkScaleEdges(t testing.TB, r *SearchResults, n, seed, h int, filter bool, added map[int]bool, limit int) {
	t.Helper()
	if h == 0 {
		if len(r.Results) != 1 || r.Results[0].ID != fmt.Sprintf("u%d", seed) {
			t.Fatal("point read mismatch")
		}
		return
	}
	want := map[string]bool{}
	var path [4][2]int
	var visit func(int, int)
	visit = func(v, d int) {
		if d == h {
			if !filter || v%36 >= 18 {
				want[fmt.Sprintf("u%d", v)] = true
			}
			return
		}
		degree := 6
		if added[v] {
			degree++
		}
	next:
		for j := 1; j <= degree; j++ {
			w := (7*v + j) % n
			e := [2]int{v, w}
			for _, prior := range path[:d] {
				if prior == e {
					continue next
				}
			}
			path[d] = e
			visit(w, d+1)
		}
	}
	visit(seed, 0)
	if len(r.Results) != min(limit, len(want)) {
		t.Fatalf("n=%d seed=%d h=%d filter=%t got %d want %d", n, seed, h, filter, len(r.Results), min(limit, len(want)))
	}
	for _, x := range r.Results {
		id := fmt.Sprint(x.Metadata["id"])
		if !want[id] {
			t.Fatalf("invalid endpoint %s", id)
		}
		delete(want, id)
	}
}

// Run separately so validation does not affect the timed query distribution.
func TestGraphScaleSeeds(t *testing.T) {
	if os.Getenv("LIBRA_SCALE_N") == "" {
		t.Skip("set LIBRA_SCALE_N for the large matched fixture")
	}
	n := scaleSize(t)
	db := scaleDB(t, n)
	iterations := 100
	if n == 100000 {
		iterations = 30
	}
	first := 0
	if os.Getenv("FOUR_HOP_ONLY") == "1" {
		first, iterations = 4, 1000
		if os.Getenv("LIBRA_SCALE_LONG") == "1" {
			iterations = 10000
		}
	}
	for h := first; h <= 4; h++ {
		for _, filter := range []bool{false, true} {
			if h == 0 && filter {
				continue
			}
			sql := expansionQuery(h, filter)
			for i := range iterations {
				seed := i * 7919 % n
				r, err := db.QueryWithParams(t.Context(), sql, QueryParams{"id": fmt.Sprintf("u%d", seed)})
				if err != nil {
					t.Fatal(err)
				}
				checkScale(t, r, n, seed, h, filter)
			}
		}
	}
}

func BenchmarkGraphScale(b *testing.B) {
	n := scaleSize(b)
	db := scaleDB(b, n)
	for h := 0; h <= 4; h++ {
		for _, filter := range []bool{false, true} {
			if h == 0 && filter {
				continue
			}
			b.Run(fmt.Sprintf("n%d_h%d_filter%t", n, h, filter), func(b *testing.B) {
				s := expansionQuery(h, filter)
				ctx := b.Context()
				for _, seed := range []int{0, 19, n - 1} {
					r, err := db.QueryWithParams(ctx, s, QueryParams{"id": fmt.Sprintf("u%d", seed)})
					if err != nil {
						b.Fatal(err)
					}
					checkScale(b, r, n, seed, h, filter)
				}
				samples := make([]int64, b.N)
				b.ReportAllocs()
				b.ResetTimer()
				for i := range b.N {
					params := QueryParams{"id": fmt.Sprintf("u%d", int64(i)*7919%int64(n))}
					start := expansionClock()
					_, err := db.QueryWithParams(ctx, s, params)
					samples[i] = expansionClock() - start
					if err != nil {
						b.Fatal(err)
					}
				}
				b.StopTimer()
				sort.Slice(samples, func(i, j int) bool { return samples[i] < samples[j] })
				if b.N >= 1000 {
					b.ReportMetric(float64(samples[(b.N*999-1)/1000])/1000, "p99.9-us")
				}
				for _, p := range []int{50, 95, 99} {
					b.ReportMetric(float64(samples[(b.N*p-1)/100])/1000, fmt.Sprintf("p%d-us", p))
				}
			})
		}
	}
}
