package libravdb

import (
	"context"
	"testing"
)

func TestSQLTableLevelNamedCompositeUniqueConstraint(t *testing.T) {
	ctx := context.Background()
	db := openTempDB(t, "named_composite_unique")
	defer db.Close()

	ddl := `CREATE TABLE agents (
		id TEXT PRIMARY KEY,
		workspace_id TEXT NOT NULL,
		handle TEXT NOT NULL,
		CONSTRAINT agents_ws_handle_uniq UNIQUE (workspace_id, handle)
	)`
	if _, err := db.Query(ctx, ddl); err != nil {
		t.Fatalf("CREATE TABLE with named composite UNIQUE failed: %v", err)
	}
	if _, err := db.Query(ctx, `INSERT INTO agents (id, workspace_id, handle) VALUES ('a1', 'ws1', 'alice')`); err != nil {
		t.Fatalf("first insert failed: %v", err)
	}
	if _, err := db.Query(ctx, `INSERT INTO agents (id, workspace_id, handle) VALUES ('a2', 'ws2', 'alice')`); err != nil {
		t.Fatalf("same handle in different workspace should succeed, got: %v", err)
	}
	_, dupErr := db.Query(ctx, `INSERT INTO agents (id, workspace_id, handle) VALUES ('a3', 'ws1', 'alice')`)
	if dupErr == nil {
		t.Fatalf("expected UNIQUE violation for duplicate (ws1, alice), got nil")
	}
	if sqlErr := AsSQLError(dupErr); sqlErr == nil || sqlErr.Code != SQLErrorIntegrity {
		t.Errorf("AsSQLError = %+v, want %s", sqlErr, SQLErrorIntegrity)
	}
}

func TestSQLKeywordEdgeTypeParamPropertiesAndPipeOrMatch(t *testing.T) {
	ctx := context.Background()
	db := openTempDB(t, "graph_keyword_param_pipe")
	defer db.Close()

	for _, stmt := range []string{
		`CREATE GRAPH TABLE msgs (id TEXT PRIMARY KEY, body TEXT NOT NULL)`,
		`CREATE EDGE TYPE REFERENCES`,
		`CREATE EDGE TYPE DISPUTES`,
		`CREATE EDGE TYPE SUPPORTS`,
		`INSERT INTO msgs (id, body) VALUES ('m1', 'one')`,
		`INSERT INTO msgs (id, body) VALUES ('m2', 'two')`,
		`INSERT INTO msgs (id, body) VALUES ('m3', 'three')`,
	} {
		if _, err := db.Query(ctx, stmt); err != nil {
			t.Fatalf("setup %q failed: %v", stmt, err)
		}
	}

	if _, err := db.QueryWithParams(ctx,
		`INSERT INTO GRAPH_EDGES (source, type, target, properties) VALUES ($src, $typ, $dst, $props)`,
		QueryParams{"src": "m1", "typ": "REFERENCES", "dst": "m2", "props": `{"declared":true}`},
	); err != nil {
		t.Fatalf("parameterized GRAPH_EDGES insert failed: %v", err)
	}
	if _, err := db.QueryWithParams(ctx,
		`INSERT INTO GRAPH_EDGES (source, type, target, properties) VALUES ($src, $typ, $dst, $props)`,
		QueryParams{"src": "m1", "typ": "DISPUTES", "dst": "m3", "props": `{"reason":"conflict"}`},
	); err != nil {
		t.Fatalf("second parameterized GRAPH_EDGES insert failed: %v", err)
	}

	res, err := db.Query(ctx, `MATCH (a)-[:REFERENCES|DISPUTES|SUPPORTS]->(b) RETURN a.id AS src, b.id AS tgt`)
	if err != nil {
		t.Fatalf("pipe-OR MATCH failed: %v", err)
	}
	if got := len(res.Results); got != 2 {
		t.Fatalf("pipe-OR MATCH rows = %d, want 2 (%+v)", got, res.Results)
	}
}
