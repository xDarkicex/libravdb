package libravdb

import (
	"context"
	"path/filepath"
	"testing"
)

func openScopedTemporalGraphFixture(t *testing.T) (*Database, uint64) {
	t.Helper()
	ctx := context.Background()
	db, err := Open(WithStoragePath(filepath.Join(t.TempDir(), "scoped.libravdb")), WithMetrics(false))
	if err != nil {
		t.Fatalf("open db: %v", err)
	}
	t.Cleanup(func() { _ = db.Close() })

	mustExecSQL(t, db, `CREATE GRAPH TABLE causal_nodes (id TEXT PRIMARY KEY, workspace_id TEXT)`)
	mustExecSQL(t, db, `CREATE EDGE TYPE REPLIES_TO`)

	nodes := [][2]string{
		{"a1", "ws-a"},
		{"a2", "ws-a"},
		{"a3", "ws-a"},
		{"a4", "ws-a"},
		{"a5", "ws-a"},
		{"b_foreign", "ws-b"},
		{"b_blank", ""},
	}
	for _, n := range nodes {
		mustExecSQLParams(t, db, `INSERT INTO causal_nodes (id, workspace_id) VALUES ($id, $ws)`,
			QueryParams{"id": n[0], "ws": n[1]})
	}
	edges := [][2]string{
		{"a1", "b_foreign"},
		{"b_foreign", "a2"},
		{"a1", "b_blank"},
		{"b_blank", "a3"},
		{"a1", "a4"},
		{"a4", "a5"},
	}
	for _, e := range edges {
		mustExecSQLParams(t, db, `INSERT INTO GRAPH_EDGES (source, type, target) VALUES ($s, 'REPLIES_TO', $t)`,
			QueryParams{"s": e[0], "t": e[1]})
	}
	lsn, err := db.LatestCommitLSN(ctx)
	if err != nil {
		t.Fatalf("LatestCommitLSN: %v", err)
	}
	return db, lsn
}

func mustExecSQL(t *testing.T, db *Database, sql string) {
	t.Helper()
	if _, err := db.Query(context.Background(), sql); err != nil {
		t.Fatalf("exec %q: %v", sql, err)
	}
}

func mustExecSQLParams(t *testing.T, db *Database, sql string, params QueryParams) {
	t.Helper()
	if _, err := db.QueryWithParams(context.Background(), sql, params); err != nil {
		t.Fatalf("exec %q: %v", sql, err)
	}
}

func TestQueryAtLSNGraphTraversalFilterIsolatesIntermediateVertices(t *testing.T) {
	ctx := context.Background()
	db, lsn := openScopedTemporalGraphFixture(t)

	// 1. Unscoped QueryAtLSN (nil filter) preserves unrestricted native Cypher traversal.
	unscoped, err := db.QueryAtLSN(ctx, lsn,
		`MATCH p = shortestPath((a)-[:REPLIES_TO*1..3]->(b)) WHERE a.workspace_id = 'ws-a' AND b.workspace_id = 'ws-a' RETURN p`,
		nil, nil)
	if err != nil {
		t.Fatalf("unscoped shortestPath: %v", err)
	}
	assertPathEndpoints(t, unscoped.Results, map[string]bool{
		"a1->a2": true,
		"a1->a3": true,
		"a1->a4": true,
		"a1->a5": true,
		"a4->a5": true,
	})

	// 2. Scoped QueryAtLSN (per-query GraphTraversalFilter) blocks foreign & blank intermediates.
	cfg := DefaultSessionConfig()
	cfg.GraphTraversalFilter = func(_ string, rec *Record) bool {
		if rec == nil {
			return false
		}
		ws, ok := rec.Metadata["workspace_id"].(string)
		return ok && ws == "ws-a"
	}
	scopedPaths, err := db.QueryAtLSN(ctx, lsn,
		`MATCH p = shortestPath((a)-[:REPLIES_TO*1..3]->(b)) WHERE a.workspace_id = 'ws-a' AND b.workspace_id = 'ws-a' RETURN p`,
		nil, &cfg)
	if err != nil {
		t.Fatalf("scoped shortestPath: %v", err)
	}
	assertPathEndpoints(t, scopedPaths.Results, map[string]bool{
		"a1->a4": true,
		"a1->a5": true,
		"a4->a5": true,
	})
	assertPathDetails(t, scopedPaths.Results)

	// 3. Variable-length MATCH without shortestPath also blocks intermediate connectivity oracle.
	scopedMultiHop, err := db.QueryAtLSN(ctx, lsn,
		`MATCH (a)-[:REPLIES_TO*1..3]->(b) WHERE a.workspace_id = 'ws-a' AND b.workspace_id = 'ws-a' RETURN a.id AS src, b.id AS dst`,
		nil, &cfg)
	if err != nil {
		t.Fatalf("scoped multi-hop MATCH: %v", err)
	}
	assertSourceDestPairs(t, scopedMultiHop.Results, map[string]bool{
		"a1->a4": true,
		"a1->a5": true,
		"a4->a5": true,
	})
}

func assertPathEndpoints(t *testing.T, rows []*SearchResult, want map[string]bool) {
	t.Helper()
	got := make(map[string]bool, len(rows))
	for _, row := range rows {
		gp, ok := row.Metadata["p"].(GraphPath)
		if !ok || len(gp.Nodes) < 2 {
			t.Fatalf("invalid GraphPath in row %#v", row.Metadata)
		}
		key := gp.Nodes[0] + "->" + gp.Nodes[len(gp.Nodes)-1]
		got[key] = true
	}
	if len(got) != len(want) {
		t.Fatalf("path endpoints = %v, want %v", got, want)
	}
	for k := range want {
		if !got[k] {
			t.Fatalf("missing expected path %q in %v", k, got)
		}
	}
}

func assertPathDetails(t *testing.T, rows []*SearchResult) {
	t.Helper()
	foundTwoHop := false
	for _, row := range rows {
		gp := row.Metadata["p"].(GraphPath)
		assertNoDisallowedNodes(t, gp)
		if isExpectedTwoHopPath(gp) {
			foundTwoHop = true
			assertTwoHopEdgeMetadata(t, gp)
		}
	}
	if !foundTwoHop {
		t.Fatalf("expected two-hop workspace-local path a1 -> a4 -> a5")
	}
}

func assertNoDisallowedNodes(t *testing.T, gp GraphPath) {
	t.Helper()
	for _, n := range gp.Nodes {
		if n == "b_foreign" || n == "b_blank" {
			t.Fatalf("disallowed intermediate node %q leaked in path %+v", n, gp)
		}
	}
}

func isExpectedTwoHopPath(gp GraphPath) bool {
	return len(gp.Nodes) == 3 && gp.Nodes[0] == "a1" && gp.Nodes[1] == "a4" && gp.Nodes[2] == "a5"
}

func assertTwoHopEdgeMetadata(t *testing.T, gp GraphPath) {
	t.Helper()
	if len(gp.EdgeTypes) != 2 || gp.EdgeTypes[0] != "REPLIES_TO" || gp.EdgeTypes[1] != "REPLIES_TO" {
		t.Fatalf("unexpected edge types in path: %+v", gp)
	}
	if len(gp.EdgeWeights) != 2 {
		t.Fatalf("unexpected edge weights in path: %+v", gp)
	}
}

func assertSourceDestPairs(t *testing.T, rows []*SearchResult, want map[string]bool) {
	t.Helper()
	got := make(map[string]bool, len(rows))
	for _, row := range rows {
		src, _ := row.Metadata["src"].(string)
		dst, _ := row.Metadata["dst"].(string)
		got[src+"->"+dst] = true
	}
	if len(got) != len(want) {
		t.Fatalf("multi-hop pairs = %v, want %v", got, want)
	}
	for k := range want {
		if !got[k] {
			t.Fatalf("missing expected multi-hop pair %q in %v", k, got)
		}
	}
}
