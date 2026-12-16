package libravdb

import (
	"context"
	"fmt"
	"path/filepath"
	"sync"
	"testing"
)

func TestWithGraphConfig_RejectsNegativeValues(t *testing.T) {
	cases := []struct {
		name string
		cfg  GraphConfig
	}{
		{"negative_bitset_pool", GraphConfig{BitsetPoolSize: -1}},
		{"negative_frontier_pool", GraphConfig{FrontierPoolSize: -2}},
		{"negative_edge_slots", GraphConfig{EdgeSlots: -1}},
		{"negative_page_slots", GraphConfig{PageSlots: -1}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			dbPath := filepath.Join(t.TempDir(), "test.libravdb")
			db, err := Open(WithStoragePath(dbPath), WithGraphConfig(tc.cfg))
			if err == nil {
				_ = db.Close()
				t.Fatalf("Open succeeded with invalid GraphConfig %+v, want error", tc.cfg)
			}
		})
	}
}

func TestSQL_GraphJoinHighConcurrencyAndConfigPlumbing(t *testing.T) {
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "graph_concurrency.libravdb")

	// Use a small per-segment pool size (4) to prove both WithGraphConfig
	// plumbing and elastic off-heap segment growth under 48 concurrent JOIN MATCH
	// queries (12x the per-segment capacity).
	graphCfg := GraphConfig{
		BitsetPoolSize:   4,
		FrontierPoolSize: 4,
	}
	db, err := Open(WithStoragePath(dbPath), WithGraphConfig(graphCfg))
	if err != nil {
		t.Fatalf("Open: %v", err)
	}

	setup := []string{
		"CREATE GRAPH TABLE conc_projects (id TEXT PRIMARY KEY, slug TEXT NOT NULL)",
		"CREATE EDGE TYPE CONC_DEPENDS_ON",
		"INSERT INTO conc_projects (id, slug) VALUES ('p1', 'alpha'), ('p2', 'beta'), ('p3', 'gamma'), ('p4', 'delta')",
		"INSERT INTO GRAPH_EDGES VALUES ('p1', 'CONC_DEPENDS_ON', 'p2')",
		"INSERT INTO GRAPH_EDGES VALUES ('p2', 'CONC_DEPENDS_ON', 'p3')",
		"INSERT INTO GRAPH_EDGES VALUES ('p3', 'CONC_DEPENDS_ON', 'p4')",
	}
	for _, q := range setup {
		if _, err := db.Query(ctx, q); err != nil {
			_ = db.Close()
			t.Fatalf("setup %q: %v", q, err)
		}
	}

	runBurst := func(t *testing.T, db *Database, workers, iters int) {
		t.Helper()
		var wg sync.WaitGroup
		errCh := make(chan error, workers*iters)
		start := make(chan struct{})

		for w := 0; w < workers; w++ {
			wg.Add(1)
			go func(id int) {
				defer wg.Done()
				<-start
				for i := 0; i < iters; i++ {
					var query string
					var wantRows int
					if (id+i)%2 == 0 {
						query = "SELECT tgt.slug FROM conc_projects src JOIN MATCH (src)-[:CONC_DEPENDS_ON]->(tgt) WHERE src.id = 'p1'"
						wantRows = 1
					} else {
						query = "SELECT tgt.slug FROM conc_projects src JOIN MATCH (src)-[:CONC_DEPENDS_ON*1..3]->(tgt) WHERE src.id = 'p1'"
						wantRows = 3
					}
					res, qerr := db.Query(ctx, query)
					if qerr != nil {
						errCh <- fmt.Errorf("worker %d iter %d: %w", id, i, qerr)
						return
					}
					// A stale second Put can clear another query's leased buffers.
					// Check the actual endpoints as well as cardinality.
					expected := map[string]string{"p1|p2": "beta"}
					if wantRows == 3 {
						expected["p1|p3"] = "gamma"
						expected["p1|p4"] = "delta"
					}
					for _, row := range res.Results {
						slug, ok := expected[row.ID]
						if !ok || row.Metadata["slug"] != slug {
							errCh <- fmt.Errorf("worker %d iter %d: unexpected endpoint %q (%v)", id, i, row.ID, row.Metadata)
							return
						}
						delete(expected, row.ID)
					}
					if len(res.Results) != wantRows {
						errCh <- fmt.Errorf("worker %d iter %d: rows=%d, want %d", id, i, len(res.Results), wantRows)
						return
					}
				}
			}(w)
		}
		close(start)
		wg.Wait()
		close(errCh)

		for qerr := range errCh {
			t.Fatalf("concurrent JOIN MATCH failed: %v", qerr)
		}
	}

	runBurst(t, db, 48, 5)

	// Confirm the pool grew off-heap cleanly without heap fallbacks and that
	// sequential queries succeed after the burst (no leaked leases).
	col, err := db.GetCollection("conc_projects")
	if err != nil {
		_ = db.Close()
		t.Fatalf("GetCollection: %v", err)
	}
	stats := col.GetGraph().Stats()
	if stats.BitsetFallbacks != 0 || stats.FrontierFallbacks != 0 {
		_ = db.Close()
		t.Fatalf("expected 0 heap fallbacks, got bitset=%d frontier=%d", stats.BitsetFallbacks, stats.FrontierFallbacks)
	}
	if stats.BitsetPoolSegments < 1 || stats.FrontierPoolSegments < 1 {
		_ = db.Close()
		t.Fatalf("expected segment counts >= 1, got bitset=%d frontier=%d", stats.BitsetPoolSegments, stats.FrontierPoolSegments)
	}

	for i := 0; i < 16; i++ {
		res, err := db.Query(ctx, "SELECT tgt.slug FROM conc_projects src JOIN MATCH (src)-[:CONC_DEPENDS_ON]->(tgt) WHERE src.id = 'p2'")
		if err != nil {
			_ = db.Close()
			t.Fatalf("post-burst sequential query %d: %v", i, err)
		}
		if len(res.Results) != 1 || res.Results[0].Metadata["slug"] != "gamma" {
			_ = db.Close()
			t.Fatalf("post-burst sequential query %d = %#v, want gamma", i, res.Results)
		}
	}

	if err := db.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}

	// Reopen with WithGraphConfig and confirm concurrent queries continue working.
	db2, err := Open(WithStoragePath(dbPath), WithGraphConfig(graphCfg))
	if err != nil {
		t.Fatalf("reopen Open: %v", err)
	}
	defer db2.Close()

	runBurst(t, db2, 32, 3)
}
