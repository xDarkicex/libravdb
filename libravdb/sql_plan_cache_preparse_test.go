package libravdb

import (
	"context"
	"fmt"
	"sync"
	"testing"
)

// openPreParseProbeDB creates a small two-workspace table used by the
// pre-parse plan-cache probe tests. The shape mirrors the relay inbox
// queries: a single table, AND-connected scalar predicates, identifier-only
// projections, and $named parameters.
func openPreParseProbeDB(t *testing.T, name string) *Database {
	t.Helper()
	ctx := context.Background()
	db, err := Open(WithStoragePath(":memory:"+name), WithMetrics(false))
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	t.Cleanup(func() { _ = db.Close() })

	if _, err := db.Query(ctx, `CREATE TABLE probe_rows (id TEXT PRIMARY KEY, ws TEXT, name TEXT)`); err != nil {
		t.Fatalf("CREATE TABLE: %v", err)
	}
	if _, err := db.Query(ctx,
		`INSERT INTO probe_rows (id, ws, name) VALUES
		 ('a','w1','Alice'), ('b','w1','Bob'), ('c','w2','Carol')`); err != nil {
		t.Fatalf("INSERT: %v", err)
	}
	db.ResetSQLStats()
	return db
}

const preParseProbeQuery = `SELECT id, name FROM probe_rows WHERE id = $id AND ws = $ws`

func TestPreParseCacheUsesExactSQLText(t *testing.T) {
	ctx := context.Background()
	db := openPreParseProbeDB(t, "preparse-exact-text")
	params := QueryParams{"id": "a", "ws": "w1"}
	if _, err := db.QueryWithParams(ctx, preParseProbeQuery, params); err != nil {
		t.Fatal(err)
	}
	if _, err := db.QueryWithParams(ctx, preParseProbeQuery+";;;;", params); err == nil {
		t.Fatal("cached statement accepted invalid trailing semicolons")
	}
	res, err := db.QueryWithParams(ctx, "  "+preParseProbeQuery, QueryParams{"id": "c", "ws": "w2"})
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Results) != 1 || res.Results[0].Metadata["name"] != "Carol" {
		t.Fatalf("whitespace variant returned %#v, want Carol", res.Results)
	}
	if stats := db.SQLStats(); stats.PlanCacheHits != 0 || stats.PlanCacheMisses != 2 {
		t.Fatalf("distinct SQL texts share cache: hits=%d misses=%d, want 0 and 2", stats.PlanCacheHits, stats.PlanCacheMisses)
	}
}

// TestPreParseProbeRebindsParameters is the core correctness property of the
// pre-parse probe: a cache hit must still rebind every parameter slot, so the
// same SQL text with different parameters must return different rows.
func TestPreParseProbeRebindsParameters(t *testing.T) {
	ctx := context.Background()
	db := openPreParseProbeDB(t, "preparse-rebind")

	cases := []struct {
		id   string
		ws   string
		want string
	}{
		{"a", "w1", "Alice"},
		{"b", "w1", "Bob"},
		{"c", "w2", "Carol"},
	}
	// Run the whole cycle twice so the second pass exercises the probe on an
	// already-populated cache entry.
	for pass := 0; pass < 2; pass++ {
		for _, tc := range cases {
			res, err := db.QueryWithParams(ctx, preParseProbeQuery, QueryParams{"id": tc.id, "ws": tc.ws})
			if err != nil {
				t.Fatalf("pass %d params %v: %v", pass, tc, err)
			}
			if len(res.Results) != 1 {
				t.Fatalf("pass %d params %v: got %d rows, want 1", pass, tc, len(res.Results))
			}
			if got := res.Results[0].Metadata["name"]; got != tc.want {
				t.Fatalf("pass %d params %v: name=%v, want %v", pass, tc, got, tc.want)
			}
		}
	}

	// A workspace mismatch must not leak a row from another workspace, which
	// would happen if the probe returned a plan bound to stale parameters.
	res, err := db.QueryWithParams(ctx, preParseProbeQuery, QueryParams{"id": "a", "ws": "w2"})
	if err != nil {
		t.Fatalf("cross-workspace SELECT: %v", err)
	}
	if len(res.Results) != 0 {
		t.Fatalf("cross-workspace SELECT returned %d rows, want 0", len(res.Results))
	}

	stats := db.SQLStats()
	// 6 executions populate one plan then reuse it; the 7th is a distinct
	// parameter binding that still reuses the same cached plan.
	if stats.PlanCacheMisses != 1 {
		t.Fatalf("stats=%+v, want exactly 1 plan cache miss", stats)
	}
	if stats.PlanCacheHits != 6 {
		t.Fatalf("stats=%+v, want 6 plan cache hits", stats)
	}
}

// TestPreParseProbePreservesCatalogInvalidation verifies that a catalog change
// still invalidates a cached plan reached through the pre-parse probe. The
// probe reads the catalog generation itself, so a stale entry must never be
// executed.
func TestPreParseProbePreservesCatalogInvalidation(t *testing.T) {
	ctx := context.Background()
	db := openPreParseProbeDB(t, "preparse-catalog")

	params := QueryParams{"id": "a", "ws": "w1"}
	for i := 0; i < 2; i++ {
		if _, err := db.QueryWithParams(ctx, preParseProbeQuery, params); err != nil {
			t.Fatalf("warm SELECT %d: %v", i, err)
		}
	}
	if stats := db.SQLStats(); stats.PlanCacheMisses != 1 || stats.PlanCacheHits != 1 {
		t.Fatalf("warm stats=%+v, want miss=1 hit=1", stats)
	}

	if _, err := db.Query(ctx, `ALTER TABLE probe_rows ADD COLUMN status TEXT`); err != nil {
		t.Fatalf("ALTER TABLE: %v", err)
	}

	res, err := db.QueryWithParams(ctx, preParseProbeQuery, params)
	if err != nil {
		t.Fatalf("SELECT after ALTER TABLE: %v", err)
	}
	if len(res.Results) != 1 || res.Results[0].Metadata["name"] != "Alice" {
		t.Fatalf("SELECT after ALTER TABLE result=%#v", res.Results)
	}
	stats := db.SQLStats()
	if stats.PlanCacheMisses != 2 || stats.PlanCacheHits != 1 {
		t.Fatalf("post-invalidation stats=%+v, want miss=2 hit=1", stats)
	}
}

// TestPreParseProbeLeavesSpecialFormsAlone ensures the probe never short
// circuits a statement that must take a special-form route. None of these are
// ever stored in the plan cache, so the probe must miss and the ordinary
// dispatch must still run on every execution.
func TestPreParseProbeLeavesSpecialFormsAlone(t *testing.T) {
	ctx := context.Background()
	db := openPreParseProbeDB(t, "preparse-special")

	queries := []string{
		`SELECT LIBRAVDB_SQL_STATS()`,
		`SELECT LIBRAVDB_LATEST_COMMIT_LSN()`,
		`WITH t AS (SELECT id, name FROM probe_rows) SELECT id, name FROM t`,
		`SELECT id, ROW_NUMBER() OVER (ORDER BY id) FROM probe_rows`,
	}
	for _, query := range queries {
		// Execute twice: the second run is where a wrongly-cached plan would
		// surface as a hijacked result.
		for pass := 0; pass < 2; pass++ {
			if _, err := db.Query(ctx, query); err != nil {
				t.Fatalf("pass %d %q: %v", pass, query, err)
			}
		}
	}

	// EXPLAIN is the first special-form route after parsing and only supports
	// graph queries. Reaching that specific error proves the probe did not
	// hijack the statement and return a cached relational plan instead.
	for pass := 0; pass < 2; pass++ {
		if _, err := db.Query(ctx, `EXPLAIN ANALYZE SELECT id, name FROM probe_rows WHERE id = 'a'`); err == nil {
			t.Fatalf("EXPLAIN pass %d: expected the explain route to reject a relational query", pass)
		}
	}

	// A join is not cache-eligible and must keep executing through the binder.
	join := `SELECT p.id FROM probe_rows p JOIN probe_rows q ON p.id = q.id`
	for pass := 0; pass < 2; pass++ {
		res, err := db.Query(ctx, join)
		if err != nil {
			t.Fatalf("join pass %d: %v", pass, err)
		}
		if len(res.Results) != 3 {
			t.Fatalf("join pass %d: got %d rows, want 3", pass, len(res.Results))
		}
	}

	if stats := db.SQLStats(); stats.PlanCacheHits != 0 {
		t.Fatalf("stats=%+v, want 0 plan cache hits for non-cacheable statements", stats)
	}
}

// TestPreParseProbeConcurrentCallers exercises the probe under concurrent
// execution with distinct parameter bindings. Run with -race: each caller must
// observe only its own row, which fails if a hit handed out a plan whose
// predicate slots were rebound by another goroutine.
func TestPreParseProbeConcurrentCallers(t *testing.T) {
	ctx := context.Background()
	db := openPreParseProbeDB(t, "preparse-concurrent")

	// Warm the cache so every goroutine below takes the probe hit path.
	if _, err := db.QueryWithParams(ctx, preParseProbeQuery, QueryParams{"id": "a", "ws": "w1"}); err != nil {
		t.Fatalf("warm SELECT: %v", err)
	}

	const workers = 16
	const iterations = 25
	var wg sync.WaitGroup
	errCh := make(chan error, workers*iterations)
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(worker int) {
			defer wg.Done()
			for i := 0; i < iterations; i++ {
				want := "Alice"
				id := "a"
				switch worker % 3 {
				case 1:
					want, id = "Bob", "b"
				case 2:
					want, id = "Carol", "c"
				}
				ws := "w1"
				if id == "c" {
					ws = "w2"
				}
				res, err := db.QueryWithParams(ctx, preParseProbeQuery, QueryParams{"id": id, "ws": ws})
				if err != nil {
					errCh <- fmt.Errorf("worker %d iter %d: %w", worker, i, err)
					return
				}
				if len(res.Results) != 1 || res.Results[0].Metadata["name"] != want {
					errCh <- fmt.Errorf("worker %d iter %d id=%s: got %#v, want name=%s", worker, i, id, res.Results, want)
					return
				}
			}
		}(w)
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatal(err)
	}
}
