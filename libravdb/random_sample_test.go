package libravdb

import (
	"context"
	"errors"
	"math"
	"strings"
	"sync"
	"testing"
)

// Enumerate all 3*4 equiprobable draw sequences for k=2,n=4. Every
// unordered pair must occur twice. No statistical thresholds or test seed.
func TestRandomReservoirUniform(t *testing.T) {
	counts := map[int]int{}
	for a := range 3 {
		for b := range 4 {
			slots := [2]int{}
			draw := func(n int) int {
				switch n {
				case 3:
					return a
				case 4:
					return b
				}
				t.Fatalf("draw(%d)", n)
				return 0
			}
			for i := 1; i <= 4; i++ {
				if j := reservoirSlot(i, 2, draw); j < 2 {
					slots[j] = 1 << i
				}
			}
			counts[slots[0]|slots[1]]++
		}
	}
	if len(counts) != 6 {
		t.Fatal(counts)
	}
	for _, n := range counts {
		if n != 2 {
			t.Fatal(counts)
		}
	}
}

func checkSample(t *testing.T, r *SearchResults, err error, n int, allowed string) {
	t.Helper()
	if err != nil || r.Total != n || len(r.Results) != n {
		t.Fatalf("want %d from %s, got %+v %v", n, allowed, r, err)
	}
	seen := map[string]bool{}
	for _, row := range r.Results {
		if len(row.ID) != 1 || !strings.Contains(allowed, row.ID) || seen[row.ID] {
			t.Fatalf("unexpected or duplicate row %v", row)
		}
		seen[row.ID] = true
	}
}

func TestRandomSample(t *testing.T) {
	db := scalarFixture(t)
	ctx := t.Context()
	for _, tc := range []struct {
		suffix string
		n      int
		ids    string
	}{
		{"ORDER BY RANDOM()", 4, "abcd"},
		{"ORDER BY random() DESC LIMIT 0", 0, ""},
		{"WHERE kind='X' ORDER BY random() LIMIT 20", 2, "ab"},
		{"WHERE kind='X' OR kind='Y' ORDER BY random() LIMIT 2", 2, "abc"},
		{"WHERE kind='missing' ORDER BY random() LIMIT 1", 0, ""},
		{"WHERE lower(name)='login' ORDER BY RANDOM() LIMIT 1", 1, "b"},
		{"ORDER BY RANDOM() LIMIT 3 OFFSET 2", 2, "abcd"},
	} {
		t.Run(tc.suffix, func(t *testing.T) {
			r, err := db.Query(ctx, "SELECT id,name FROM symbols "+tc.suffix)
			checkSample(t, r, err, tc.n, tc.ids)
		})
	}
	r, err := db.Query(ctx, "SELECT DISTINCT kind FROM symbols ORDER BY RANDOM() LIMIT 4")
	if err != nil || r.Total != 3 {
		t.Fatalf("distinct: %v %v", r, err)
	}
	for _, q := range []string{"SELECT id FROM symbols ORDER BY random(1,2) LIMIT 1", "SELECT random(1) AS v FROM symbols", "SELECT id FROM symbols ORDER BY random() LIMIT $missing"} {
		if _, err := db.Query(ctx, q); err == nil {
			t.Errorf("accepted %s", q)
		}
	}
	for _, clause := range []string{"LIMIT $k", "LIMIT 2 OFFSET $k"} {
		if _, err := db.QueryWithParams(ctx, "SELECT id FROM symbols WHERE lower(name)='login' ORDER BY random() "+clause, QueryParams{"k": -1}); err == nil {
			t.Errorf("accepted invalid %s", clause)
		}
	}
	ctx, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := db.Query(ctx, "SELECT id FROM symbols ORDER BY random() LIMIT 1"); !errors.Is(err, context.Canceled) {
		t.Errorf("cancellation: %v", err)
	}
}

func TestRandomSamplePrepared(t *testing.T) {
	db := scalarFixture(t)
	stmt := prepareForTest(t, db, "SELECT name, n FROM symbols WHERE kind=$kind ORDER BY RANDOM() LIMIT $k OFFSET $off")
	db.ResetSQLStats()
	for _, tc := range []struct {
		kind      string
		k, off, n int
		ids       string
	}{
		{"X", 1, 0, 1, "ab"}, {"Y", 2, 0, 1, "c"}, {"X", 0, 0, 0, ""}, {"X", math.MaxInt, 1, 1, "ab"}, {"X", 2, math.MaxInt, 0, ""},
	} {
		r, err := stmt.Execute(t.Context(), QueryParams{"kind": tc.kind, "k": tc.k, "off": tc.off})
		checkSample(t, r, err, tc.n, tc.ids)
		for _, row := range r.Results {
			if row.Metadata["name"] == nil || row.Metadata["n"] == nil || row.Metadata["kind"] != nil {
				t.Fatal(row)
			}
		}
	}
	if stats := db.SQLStats(); stats.PlanCacheHits != 4 {
		t.Fatalf("cache hits: %v", stats)
	}
	for _, k := range []any{-1, 1.5, nil} {
		if _, err := stmt.Execute(t.Context(), QueryParams{"kind": "X", "k": k, "off": 0}); err == nil {
			t.Errorf("accepted limit %v", k)
		}
	}
}

func TestRandomSampleVisibility(t *testing.T) {
	db := scalarFixture(t)
	ctx := t.Context()
	lsn, err := db.LatestCommitLSN(ctx)
	if err != nil {
		t.Fatal(err)
	}
	exec(t, db, "DELETE FROM symbols WHERE id='a'")
	r, err := db.QueryWithParams(ctx, "SELECT id FROM symbols AS OF LSN $lsn WHERE kind='X' ORDER BY RANDOM() LIMIT 5", QueryParams{"lsn": int64(lsn)})
	checkSample(t, r, err, 2, "ab")
	s, err := db.NewSQLSession(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	for _, q := range []string{"BEGIN EPOCH TRANSACTION", "INSERT INTO symbols (id,name,kind,n) VALUES ('e','epoch','X',42)", "DELETE FROM symbols WHERE id='b'"} {
		if err := s.Exec(q); err != nil {
			t.Fatal(err)
		}
	}
	const sql = "SELECT id FROM symbols WHERE kind='X' ORDER BY RANDOM() LIMIT 5"
	r, err = s.Query(sql)
	checkSample(t, r, err, 1, "e")
	r, err = db.Query(ctx, sql)
	checkSample(t, r, err, 1, "b")
}

func TestRandomScalar(t *testing.T) {
	db := scalarFixture(t)
	single, err := db.Query(t.Context(), "SELECT RANDOM() AS draw")
	if err != nil || single.Total != 1 || single.Results[0].Metadata["draw"] == nil {
		t.Fatalf("scalar: %v %v", single, err)
	}
	r, err := db.Query(t.Context(), "SELECT id, RANDOM() AS draw FROM symbols")
	checkSample(t, r, err, 4, "abcd")
	for _, row := range r.Results {
		x, ok := row.Metadata["draw"].(float64)
		if !ok || x < 0 || x >= 1 {
			t.Fatal(row)
		}
	}
}

func TestRandomSampleConcurrent(t *testing.T) {
	db := scalarFixture(t)
	stmt := prepareForTest(t, db, "SELECT id FROM symbols WHERE kind=$kind ORDER BY RANDOM() LIMIT 1")
	var wg sync.WaitGroup
	for i := range 8 {
		wg.Go(func() {
			kind, allowed := "X", "ab"
			if i%2 == 1 {
				kind, allowed = "Y", "c"
			}
			for range 40 {
				r, err := stmt.Execute(t.Context(), QueryParams{"kind": kind})
				if err != nil || r.Total != 1 || len(r.Results) != 1 || len(r.Results[0].ID) != 1 || !strings.Contains(allowed, r.Results[0].ID) {
					t.Errorf("sample for %s: %v %v", kind, r, err)
					return
				}
			}
		})
	}
	wg.Wait()
}
