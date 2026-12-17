package libravdb

import (
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
)

// Alternating committed edge inserts and filtered four-hop reads. Each
// insert adds a seventh edge to a distinct third-hop source of the next read.
func TestGraphMixedScale(t *testing.T) {
	if os.Getenv("LIBRA_MIXED") != "1" {
		t.Skip("opt-in mixed scale benchmark")
	}
	const n = 100000
	const rounds = 1000
	dir := t.TempDir()
	name := "social-100000.lvdb"
	data, err := os.ReadFile(filepath.Join(os.Getenv("LIBRA_SCALE_DIR"), name))
	if err != nil {
		t.Fatal(err)
	}
	if err = os.WriteFile(filepath.Join(dir, name), data, 0600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("LIBRA_SCALE_DIR", dir)
	db := scaleDB(t, n)
	ctx := t.Context()
	sql := expansionQuery(4, true)
	for i := range 16 {
		if _, err := db.QueryWithParams(ctx, sql, QueryParams{"id": fmt.Sprintf("u%d", i)}); err != nil {
			t.Fatal(err)
		}
	}
	var times [3][rounds]int64
	var bytes, allocs [3]uint64
	var results [rounds]*SearchResults
	var before, after runtime.MemStats
	measureHeap := os.Getenv("LIBRA_MIXED_TIMING_ONLY") != "1"
	for i := range rounds {
		seed, k := i%16, i/16
		src := 343*seed + 49*(k/36+1) + 7*(k/6%6+1) + k%6 + 1
		stmt := fmt.Sprintf("INSERT INTO GRAPH_EDGES VALUES ('u%d','Friend','u%d')", src, (7*src+7)%n)
		params := QueryParams{"id": fmt.Sprintf("u%d", seed)}
		for op := range 2 {
			if measureHeap {
				runtime.ReadMemStats(&before)
			}
			start := expansionClock()
			if op == 0 {
				_, err = db.Query(ctx, stmt)
			} else {
				results[i], err = db.QueryWithParams(ctx, sql, params)
			}
			times[op][i] = expansionClock() - start
			if measureHeap {
				runtime.ReadMemStats(&after)
			}
			if err != nil {
				t.Fatalf("round %d op %d: %v", i, op, err)
			}
			bytes[op] += after.TotalAlloc - before.TotalAlloc
			allocs[op] += after.Mallocs - before.Mallocs
		}
		times[2][i] = times[0][i] + times[1][i]
	}
	bytes[2] = bytes[0] + bytes[1]
	allocs[2] = allocs[0] + allocs[1]
	// Preserve the insertion/read pairing before sorting. Emit only after
	// timing so repeated runs can be pooled without rounding percentiles.
	if os.Getenv("LIBRA_MIXED_SAMPLES") == "1" {
		for i := range rounds {
			fmt.Printf("SAMPLE_NS %d %d\n", times[0][i], times[1][i])
		}
	}
	for op, label := range []string{"insert", "read", "pair"} {
		s := times[op][:]
		slices.Sort(s)
		if !measureHeap {
			fmt.Printf("TIME %s %.3f %.3f %.3f %.3f\n", label, float64(s[499])/1000, float64(s[949])/1000, float64(s[989])/1000, float64(s[998])/1000)
			continue
		}
		fmt.Printf("MIX %s %.3f %.3f %.3f %.3f %.1f %.2f\n", label, float64(s[499])/1000, float64(s[949])/1000, float64(s[989])/1000, float64(s[998])/1000, float64(bytes[op])/rounds, float64(allocs[op])/rounds)
	}
	added := map[int]bool{}
	for i, r := range results {
		seed, k := i%16, i/16
		added[343*seed+49*(k/36+1)+7*(k/6%6+1)+k%6+1] = true
		checkScaleEdges(t, r, n, seed, 4, true, added, 100)
	}
	// LIMIT can conceal missing insertions. Verify every final endpoint
	// without either the filter or the limit, outside the timed interval.
	for seed := range 16 {
		r, err := db.QueryWithParams(ctx, strings.TrimSuffix(expansionQuery(4, false), " LIMIT 100"), QueryParams{"id": fmt.Sprintf("u%d", seed)})
		if err != nil {
			t.Fatal(err)
		}
		checkScaleEdges(t, r, n, seed, 4, false, added, n)
	}
}
