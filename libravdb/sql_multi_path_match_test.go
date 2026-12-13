package libravdb

import (
	"context"
	"encoding/json"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/xDarkicex/lexer/parser"
)

func TestSQLMultiPathMatchReportsUnsupportedSource(t *testing.T) {
	var doc parser.QueryDoc
	if _, ok := any(&doc).(interface{ HasMultiPathMatchSource() bool }); !ok {
		t.Skip("lexer dependency predates grouped MATCH parsing")
	}
	db, err := Open(WithStoragePath(filepath.Join(t.TempDir(), "match.libravdb")))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = db.Close() })

	for _, query := range []string{
		"MATCH (a), (b)-->(c) RETURN c",
		"MATCH (a) MATCH (b) RETURN b",
	} {
		t.Run(query, func(t *testing.T) {
			_, err := db.Query(context.Background(), query)
			if err == nil || !strings.Contains(err.Error(), "multi-path source unsupported") {
				t.Fatalf("got %v, want multi-path source unsupported", err)
			}
		})
	}
}

func seedMultiPathMatch(t *testing.T, workBudget int) *Database {
	t.Helper()
	if !lexerSupportsCypherMultiPath() {
		t.Skip("lexer dependency predates grouped MATCH execution")
	}
	db, err := Open(WithStoragePath(filepath.Join(t.TempDir(), "match.libravdb")), WithCypherMultiPathMatch(workBudget))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = db.Close() })
	ctx := context.Background()
	for _, sql := range []string{
		"CREATE GRAPH TABLE mp_vertices (id TEXT PRIMARY KEY, label TEXT NOT NULL)",
		"CREATE EDGE TYPE MULTIPATH_LINK",
		"INSERT INTO mp_vertices (id, label) VALUES ('a', 'first'), ('b', 'other'), ('c', 'other')",
		"INSERT INTO GRAPH_EDGES VALUES ('a', 'MULTIPATH_LINK', 'b')",
		"INSERT INTO GRAPH_EDGES VALUES ('a', 'MULTIPATH_LINK', 'c')",
		"INSERT INTO GRAPH_EDGES VALUES ('b', 'MULTIPATH_LINK', 'a')",
		"INSERT INTO GRAPH_EDGES VALUES ('b', 'MULTIPATH_LINK', 'c')",
		"INSERT INTO GRAPH_EDGES VALUES ('c', 'MULTIPATH_LINK', 'a')",
	} {
		if _, err := db.Query(ctx, sql); err != nil {
			t.Fatalf("%s: %v", sql, err)
		}
	}
	return db
}

func TestSQLFixedMultiPathMatch(t *testing.T) {
	db := seedMultiPathMatch(t, 10000)
	ctx := context.Background()
	for _, tc := range []struct {
		name, sql string
		want      []string
	}{
		{"shared aliases", "MATCH (a {id: 'a'})-[:MULTIPATH_LINK]->(b), (b)-[:MULTIPATH_LINK]->(c) WHERE c.id <> a.id RETURN b.id AS b, c.id AS c ORDER BY b", []string{"b/c"}},
		{"disjoint product", "MATCH (a {id: 'a'}), (c) RETURN a.id AS b, c.id AS c ORDER BY c", []string{"a/a", "a/b", "a/c"}},
		{"distinct paths to same terminal", "MATCH (a {id: 'a'})-[:MULTIPATH_LINK]->(b)-[:MULTIPATH_LINK]->(c {id: 'a'}), (x {id: 'c'}) RETURN b.id AS b, c.id AS c ORDER BY b", []string{"b/a", "c/a"}},
		{"relationship reuse", "MATCH (a {id: 'a'})-[:MULTIPATH_LINK]->(b {id: 'b'}), (b)<-[:MULTIPATH_LINK]-(a) RETURN a.id AS b, b.id AS c", nil},
		{"named relationship reuse", "MATCH (a)-[r:MULTIPATH_LINK]->(b), (a)-[r:MULTIPATH_LINK]->(b) RETURN a.id AS b, b.id AS c", nil},
		{"opposite directed edges are distinct", "MATCH (a {id: 'a'})-[:MULTIPATH_LINK]->(b {id: 'b'}), (b)-[:MULTIPATH_LINK]->(a) RETURN a.id AS b, b.id AS c", []string{"a/b"}},
		{"empty cross product", "MATCH (a {id: 'absent'}), (b) RETURN a.id AS b, b.id AS c", nil},
		{"pagination", "MATCH (a {id: 'a'}), (c) RETURN a.id AS b, c.id AS c ORDER BY c OFFSET 1 LIMIT 1", []string{"a/b"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			results, err := db.Query(ctx, tc.sql)
			if err != nil {
				t.Fatal(err)
			}
			var got []string
			for _, row := range results.Results {
				b, bok := row.Metadata["b"].(string)
				c, cok := row.Metadata["c"].(string)
				if !bok || !cok {
					t.Fatalf("missing aliases in %#v", row.Metadata)
				}
				got = append(got, b+"/"+c)
			}
			if !slices.Equal(got, tc.want) {
				t.Fatalf("rows = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestSQLMultiPathMatchUnsupportedShapes(t *testing.T) {
	db := seedMultiPathMatch(t, 10000)
	ctx := context.Background()
	for _, sql := range []string{
		"MATCH (a) MATCH (b) RETURN b",
		"MATCH (a), p = shortestPath((b)-->(c)) RETURN p",
		"MATCH (a), (b)-[r*1..3]->(c) RETURN c",
		"MATCH (a), (b)-[r*0..0]->(c) RETURN c",
		"MATCH (a), (b) WITH a RETURN a",
		"MATCH (a), (b) RETURN missing.id",
		"MATCH (a), (b) MERGE (a)-[:MULTIPATH_LINK]->(b)",
	} {
		if _, err := db.Query(ctx, sql); err == nil || !strings.Contains(err.Error(), "multi-path source unsupported") {
			t.Errorf("%q: got %v, want unsupported source error", sql, err)
		}
	}
}

func TestSQLMultiPathMatchWorkBudget(t *testing.T) {
	db := seedMultiPathMatch(t, 10)
	if _, err := db.Query(context.Background(), "MATCH (a), (b), (c) RETURN a"); err == nil || !strings.Contains(err.Error(), "work budget exceeded") {
		t.Fatalf("got %v, want work budget error", err)
	}
}

func TestSQLMultiPathMatchSinglePathPlansStayStable(t *testing.T) {
	ctx := context.Background()
	plain := seedMultiPathMatch(t, 0)
	optedIn := seedMultiPathMatch(t, 10000)
	for _, query := range []string{
		"MATCH (a {id: 'a'})-[:MULTIPATH_LINK]->(b) RETURN b.id AS target",
		"EXPLAIN ANALYZE SELECT b.id AS target FROM mp_vertices a JOIN MATCH (a)-[:MULTIPATH_LINK]->(b) WHERE a.id = 'a'",
	} {
		run := func(db *Database) string {
			t.Helper()
			result, err := db.Query(ctx, query)
			if err != nil {
				t.Fatal(err)
			}
			result.Took = 0
			if strings.HasPrefix(query, "EXPLAIN") {
				metadata := result.Results[0].Metadata
				plan := metadata[sqlExplainColumn].(SQLExplainPlan)
				plan.ExecutionTimeNanos = 0
				metadata[sqlExplainColumn] = plan
			} else {
				slices.SortFunc(result.Results, func(a, b *SearchResult) int { return strings.Compare(a.ID, b.ID) })
			}
			body, err := json.Marshal(result)
			if err != nil {
				t.Fatal(err)
			}
			return string(body)
		}
		if before, after := run(plain), run(optedIn); before != after {
			t.Errorf("%q changed with the feature enabled:\n%s\n%s", query, before, after)
		}
	}
}

func TestSQLMultiPathMatchRespectsTraversalFilter(t *testing.T) {
	db := seedMultiPathMatch(t, 10000)
	config := DefaultSessionConfig()
	config.GraphTraversalFilter = func(collection string, record *Record) bool {
		return collection == "mp_vertices" && record.ID != "b"
	}
	results, err := db.QueryWithBoundParamsAndSessionConfig(context.Background(),
		"MATCH (a {id: 'a'})-[:MULTIPATH_LINK]->(b)-[:MULTIPATH_LINK]->(c {id: 'a'}), (x {id: 'c'}) RETURN b.id AS middle", nil, &config)
	if err != nil {
		t.Fatal(err)
	}
	if len(results.Results) != 1 || results.Results[0].Metadata["middle"] != "c" {
		t.Fatalf("unexpected scoped rows: %+v", results.Results)
	}
}
