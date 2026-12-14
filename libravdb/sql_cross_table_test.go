package libravdb

import (
	"context"
	"strings"
	"testing"
)

func TestSQLCrossTableEdges(t *testing.T) {
	ctx := context.Background()
	path := t.TempDir() + "/graph.db"
	open := func() *Database {
		db, err := Open(WithStoragePath(path), WithMetrics(false))
		if err != nil {
			t.Fatal(err)
		}
		return db
	}
	db := open()
	defer func() { db.Close() }()
	run := func(sql string) *SearchResults {
		r, err := db.Query(ctx, sql)
		if err != nil {
			t.Fatalf("%s: %v", sql, err)
		}
		return r
	}
	schema := func() {
		run("CREATE TABLE IF NOT EXISTS ordinary (id TEXT PRIMARY KEY)")
		run("create graph table if not exists pcf_runs (id TEXT PRIMARY KEY, label TEXT)")
		run("CREATE GRAPH TABLE IF NOT EXISTS pcf_documents (id TEXT PRIMARY KEY, title TEXT)")
		run("CREATE EDGE TYPE IF NOT EXISTS PCF_CONTAINS")
	}
	schema()
	schema()
	run("INSERT INTO pcf_runs (id,label) VALUES ('1','run')")
	run("INSERT INTO pcf_documents (id,title) VALUES ('1','doc')")
	if _, err := db.Query(ctx, "INSERT INTO GRAPH_EDGES VALUES ('1','PCF_CONTAINS','1')"); err == nil || !strings.Contains(err.Error(), "ambiguous") {
		t.Fatalf("ambiguous IDs: %v", err)
	}
	const insert = "INSERT INTO GRAPH_EDGES (source_table,source,type,target_table,target,properties) VALUES ($st,$src,'PCF_CONTAINS','pcf_documents',$dst,$props)"
	params := QueryParams{"st": "pcf_runs", "src": "1", "dst": "1", "props": map[string]any{"note": "O'Brien"}}
	if _, err := db.QueryWithParams(ctx, insert, params); err != nil {
		t.Fatal(err)
	}
	const match = "MATCH (r:pcf_runs)-[e:PCF_CONTAINS]->(d:pcf_documents) RETURN r.label AS run_name, d.title AS doc_title, e.note AS note"
	check := func() {
		r := run(match)
		if len(r.Results) != 1 {
			t.Fatalf("rows=%+v", r)
		}
		m := r.Results[0].Metadata
		if m["run_name"] != "run" || m["doc_title"] != "doc" || m["note"] != "O'Brien" {
			t.Fatalf("result=%+v", m)
		}
		if r := run("MATCH (r:pcf_documents)-[:PCF_CONTAINS]->(d:pcf_runs) RETURN d.id"); len(r.Results) != 0 {
			t.Fatal("wrong owners matched")
		}
	}
	check()
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	db = open()
	schema()
	check()
}

func TestQualifiedGraphEdgeSession(t *testing.T) {
	db := openTempDB(t, "qualified_edge_session")
	defer db.Close()
	session, err := db.NewSQLSession(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	defer session.Close()
	query := func(sql string) *SearchResults {
		r, err := session.Query(sql)
		if err != nil {
			t.Fatalf("%s: %v", sql, err)
		}
		return r
	}
	query("CREATE GRAPH TABLE IF NOT EXISTS left_rows (id TEXT PRIMARY KEY)")
	query("CREATE GRAPH TABLE IF NOT EXISTS right_rows (id TEXT PRIMARY KEY)")
	query("CREATE EDGE TYPE IF NOT EXISTS SESSION_REL")
	query("CREATE EDGE TYPE IF NOT EXISTS SESSION_REL UNDIRECTED")
	if _, err := session.Query("CREATE GRAPH TABLE left_rows (id TEXT PRIMARY KEY)"); err == nil {
		t.Fatal("ordinary duplicate table creation succeeded")
	}
	if _, err := session.Query("CREATE EDGE TYPE SESSION_REL UNDIRECTED"); err == nil {
		t.Fatal("direction changed on repeated creation")
	}
	query("INSERT INTO left_rows (id) VALUES ('left')")
	query("INSERT INTO right_rows (id) VALUES ('right')")
	for _, sql := range []string{
		"INSERT INTO GRAPH_EDGES (source_table,source,type,target) VALUES ('left_rows','left','SESSION_REL','right')",
		"INSERT INTO GRAPH_EDGES (source_table,source,type,target_table,target) VALUES ('right_rows','left','SESSION_REL','left_rows','right')",
		"INSERT INTO GRAPH_EDGES (source,type,target,properties) VALUES ('left','SESSION_REL','right',$props)",
	} {
		if _, err := session.Query(sql); err == nil {
			t.Fatalf("invalid edge accepted: %s", sql)
		}
	}
	const match = "MATCH (a:left_rows)-[:SESSION_REL]->(b:right_rows) RETURN a.id AS src, b.id AS dst"
	query("BEGIN EPOCH TRANSACTION")
	query("INSERT INTO GRAPH_EDGES (source,type,target,source_table,target_table) VALUES ('left','SESSION_REL','right','left_rows','right_rows')")
	if r := query(match); len(r.Results) != 1 {
		t.Fatalf("missing staged edge %+v", r)
	}
	query("ROLLBACK")
	if r := query(match); len(r.Results) != 0 {
		t.Fatal("rolled back edge visible")
	}
	query("INSERT INTO GRAPH_EDGES VALUES ('left','SESSION_REL','right')")
	if r := query(match); len(r.Results) != 1 || r.Results[0].Metadata["dst"] != "right" {
		t.Fatalf("unique bare endpoints %+v", r)
	}
}
