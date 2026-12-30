package libravdb

import (
	"reflect"
	"testing"
)

func TestTableAnchorSharedGraph(t *testing.T) {
	db, _ := indexedDocuments(t)
	ctx := t.Context()
	for _, sql := range []string{
		"CREATE GRAPH TABLE docs (id TEXT PRIMARY KEY, title TEXT)",
		"INSERT INTO docs (id,title) VALUES ('a','first'),('b','other')",
		"INSERT INTO GRAPH_EDGES (source_table,source,type,target_table,target) VALUES ('docs','a','DOC_LINK','entities','a')",
		"INSERT INTO GRAPH_EDGES (source_table,source,type,target_table,target) VALUES ('docs','a','DOC_LINK','entities','b')",
		"INSERT INTO GRAPH_EDGES (source_table,source,type,target_table,target) VALUES ('docs','a','DOC_LINK','docs','b')",
	} {
		documentQuery(t, db, sql)
	}
	const match = "MATCH (d:docs)-[:DOC_LINK]->(e:entities) WHERE d.id = $doc AND e.kind = $kind RETURN e.id AS id,d.title AS title"
	params := QueryParams{"doc": "a", "kind": "note"}
	lsn, err := db.LatestCommitLSN(ctx)
	if err != nil {
		t.Fatal(err)
	}
	for _, test := range []struct{ doc, kind, id string }{{"a", "note", "b"}, {"a", "cell", "a"}, {"a", "absent", ""}, {"missing", "note", ""}} {
		args := QueryParams{"doc": test.doc, "kind": test.kind}
		r, err := db.QueryWithParams(ctx, match, args)
		if err != nil {
			t.Fatal(err)
		}
		want, err := db.QueryAtLSN(ctx, lsn, match, args, nil)
		if err != nil || !reflect.DeepEqual(r.Results, want.Results) {
			t.Fatalf("snapshot mismatch %v: %+v vs %+v (%v)", args, r, want, err)
		}
		if test.id != "" && (len(r.Results) != 1 || r.Results[0].Metadata["id"] != test.id) {
			t.Fatalf("wrong target for %+v: %+v", args, r)
		}
	}
	ep, err := db.BeginEpochTx(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := ep.Rollback(ctx); err != nil {
			t.Error(err)
		}
	}()
	if err = ep.Update(ctx, "entities", "b", nil, map[string]any{"kind": "modified"}); err != nil {
		t.Fatal(err)
	}
	r, err := db.QueryWithParams(ep.Context(ctx), match, params)
	if err != nil || len(r.Results) != 0 {
		t.Fatalf("overlay ignored: %+v %v", r, err)
	}
}

func TestTableAnchorBothDirections(t *testing.T) {
	db, _ := indexedDocuments(t)
	for _, test := range []struct{ sql, id string }{
		{"MATCH (x:entities)-[:DOC_LINK]->(y:entities) WHERE y.id = 'b' RETURN x.id AS id", "a"},
		{"MATCH (x:entities)<-[:DOC_LINK]-(y:entities) WHERE y.id = 'a' RETURN x.id AS id", "b"},
		{"MATCH (x:entities)-[:DOC_LINK]->(y:entities) WHERE x.kind = 'cell' AND y.kind = 'note' RETURN y.id AS id", "b"},
		{"MATCH (x:entities)-[:DOC_LINK]->(y:entities) WHERE x.kind = 'note' AND y.kind = 'cell' RETURN y.id AS id", "d"},
	} {
		for range 2 {
			r := documentQuery(t, db, test.sql)
			if len(r.Results) != 1 || r.Results[0].Metadata["id"] != test.id {
				t.Fatalf("%s: %+v", test.sql, r)
			}
		}
	}
}
