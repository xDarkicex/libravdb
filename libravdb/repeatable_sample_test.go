package libravdb

import (
	"context"
	"errors"
	"fmt"
	"math"
	"reflect"
	"strings"
	"sync"
	"testing"
)

func sampleIDs(r *SearchResults) string {
	var ids strings.Builder
	for _, row := range r.Results {
		ids.WriteString(row.ID)
	}
	return ids.String()
}

func TestRepeatableSample(t *testing.T) {
	db := scalarFixture(t)
	ctx := t.Context()
	for _, tc := range []struct{ q, want string }{
		{"ORDER BY RANDOM(0)", "bcad"},
		{"ORDER BY RANDOM(42)", "bdac"},
		{"ORDER BY RANDOM(42) DESC", "cadb"},
		{"ORDER BY RANDOM(42) LIMIT 1", "b"},
		{"ORDER BY RANDOM(42) LIMIT 2 OFFSET 1", "da"},
		{"ORDER BY RANDOM(42) LIMIT 0", ""},
		{"ORDER BY RANDOM(42) OFFSET 2", "ac"},
		{"ORDER BY RANDOM(9223372036854775807)", "adbc"},
		{"WHERE kind='X' ORDER BY RANDOM(42)", "ba"},
		{"WHERE LOWER(kind)='x' ORDER BY RANDOM(42)", "ba"},
		{"WHERE kind='Y' OR kind='Z' ORDER BY RANDOM(42)", "dc"},
	} {
		r, err := db.Query(ctx, "SELECT id FROM symbols "+tc.q)
		if err != nil || sampleIDs(r) != tc.want || r.Total != len(tc.want) {
			t.Errorf("%s: %v %v", tc.q, r, err)
		}
	}
	r, err := db.Query(ctx, "SELECT DISTINCT kind FROM symbols ORDER BY RANDOM(42)")
	if err != nil || sampleIDs(r) != "dac" {
		t.Fatalf("distinct %v %v", r, err)
	}
	r, err = db.Query(ctx, "SELECT DISTINCT LOWER(kind) AS k FROM symbols ORDER BY RANDOM(42)")
	if err != nil || sampleIDs(r) != "dac" {
		t.Fatalf("scalar distinct %v %v", r, err)
	}
	for _, s := range []string{"1.5", "-1", "'42'", "kind", "$missing", "NULL", "9223372036854775808", "18446744073709551616", "1,2"} {
		if _, err := db.Query(ctx, "SELECT id FROM symbols ORDER BY RANDOM("+s+") LIMIT 1"); err == nil {
			t.Errorf("accepted %s", s)
		}
	}
	plan := analyzeSQL(t, db, "SELECT id FROM symbols ORDER BY RANDOM(0) LIMIT 2", nil)
	if plan.Strategy != "repeatable_sample" || plan.RowsExamined != 4 {
		t.Fatal(plan)
	}
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := db.Query(canceled, "SELECT id FROM symbols ORDER BY RANDOM(0) LIMIT 1"); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}

func TestRepeatableSamplePrepared(t *testing.T) {
	db := scalarFixture(t)
	stmt := prepareForTest(t, db, "SELECT name FROM symbols ORDER BY RANDOM($seed) LIMIT $k OFFSET $off")
	db.ResetSQLStats()
	for _, tc := range []struct {
		seed   any
		k, off int
		want   string
	}{
		{0, 2, 0, "bc"}, {42, 2, 0, "bd"}, {1, 2, 1, "cb"}, {float64(42), 3, 0, "bda"}, {int64(math.MaxInt64), math.MaxInt, 1, "dbc"}, {1, 2, math.MaxInt, ""},
	} {
		r, err := stmt.Execute(t.Context(), QueryParams{"seed": tc.seed, "k": tc.k, "off": tc.off})
		if err != nil || sampleIDs(r) != tc.want {
			t.Fatalf("%v: %v %v", tc, r, err)
		}
	}
	if stats := db.SQLStats(); stats.PlanCacheHits < 5 {
		t.Fatal(stats)
	}
	for _, bad := range []any{nil, -1, 1.5, "42", true, math.Inf(1), float64(1 << 53)} {
		if _, err := stmt.Execute(t.Context(), QueryParams{"seed": bad, "k": 1, "off": 0}); err == nil {
			t.Fatalf("accepted %v", bad)
		}
	}
	var wg sync.WaitGroup
	for seed, want := range map[int]string{0: "bc", 1: "ac", 42: "bd"} {
		wg.Go(func() {
			for range 20 {
				r, err := stmt.Execute(t.Context(), QueryParams{"seed": seed, "k": 2, "off": 0})
				if err != nil || sampleIDs(r) != want {
					t.Errorf("seed %d: %v %v", seed, r, err)
					return
				}
			}
		})
	}
	wg.Wait()
}

func TestRepeatableSamplePersistence(t *testing.T) {
	ctx := t.Context()
	path := t.TempDir() + "/seed.db"
	db := bmOpen(t, path)
	exec(t, db, "CREATE TABLE items (id TEXT PRIMARY KEY, label TEXT)")
	exec(t, db, "INSERT INTO items (id,label) VALUES ('d','four'),('c','three'),('b','two'),('a','one')")
	check := func(snapshot, want string) {
		r, err := db.Query(ctx, "SELECT id,label FROM items "+snapshot+" ORDER BY RANDOM(42) LIMIT 3")
		if err != nil || sampleIDs(r) != want {
			t.Fatalf("%s: %v %v", snapshot, r, err)
		}
	}
	check("", "bda")
	lsn, err := db.LatestCommitLSN(ctx)
	if err != nil {
		t.Fatal(err)
	}
	exec(t, db, "DELETE FROM items WHERE id='b'")
	check("", "dac")
	check(fmt.Sprintf("AS OF LSN %d", lsn), "bda")
	exec(t, db, "INSERT INTO items (id,label) VALUES ('b','updated')")
	if err := db.Vacuum(ctx); err != nil {
		t.Fatal(err)
	}
	check("", "bda")
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	db = bmOpen(t, path)
	check("", "bda")
}

func TestRepeatableSamplePages(t *testing.T) {
	db, _ := hybridCorpus(t, 257, 4)
	for _, direction := range []string{"ASC", "DESC"} {
		sql := "SELECT id,title FROM articles WHERE kind='code' ORDER BY RANDOM($1) " + direction
		for _, seed := range []int{0, 1, 42, 77} {
			params := QueryParams{"1": seed}
			all, err := db.QueryWithParams(t.Context(), sql, params)
			if err != nil || all.Total != 192 {
				t.Fatalf("full order: %v %v", all, err)
			}
			for _, start := range []int{0, 1, 8, 100, 189, 192} {
				page, err := db.QueryWithParams(t.Context(), fmt.Sprintf("%s LIMIT 7 OFFSET %d", sql, start), params)
				if err != nil || page.Total != min(7, 192-start) || (page.Total > 0 && !reflect.DeepEqual(page.Results, all.Results[start:start+page.Total])) {
					t.Fatalf("seed %d %s offset %d: %v %v", seed, direction, start, page, err)
				}
			}
		}
	}
}

func TestRepeatableSampleEpoch(t *testing.T) {
	db := scalarFixture(t)
	s, err := db.NewSQLSession(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	for _, q := range []string{"BEGIN EPOCH TRANSACTION", "DELETE FROM symbols WHERE id='b'", "INSERT INTO symbols (id,name,kind,n) VALUES ('x','new','X',7)"} {
		if err := s.Exec(q); err != nil {
			t.Fatal(err)
		}
	}
	const sql = "SELECT id FROM symbols ORDER BY RANDOM(42)"
	r, err := s.Query(sql)
	checkSample(t, r, err, 4, "acdx")
	again, err := s.Query(sql)
	if err != nil || sampleIDs(again) != sampleIDs(r) {
		t.Fatal(again, err)
	}
	live, err := db.Query(t.Context(), sql)
	if err != nil || sampleIDs(live) != "bdac" {
		t.Fatal(live, err)
	}
}
