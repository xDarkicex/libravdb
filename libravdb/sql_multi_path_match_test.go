package libravdb

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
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

	queries := []string{
		"MATCH (a), (b)-->(c) RETURN c",
		"MATCH (a) MATCH (b) RETURN b",
	}
	if _, ok := any(&doc).(cypherMatchClauseSource); ok {
		queries = append(queries, "MATCH (a) WITH a MATCH (a), (b) RETURN b")
	}
	for _, query := range queries {
		t.Run(query, func(t *testing.T) {
			_, err := db.Query(context.Background(), query)
			if err == nil || !strings.Contains(err.Error(), "multi-path source unsupported") {
				t.Fatalf("got %v, want multi-path source unsupported", err)
			}
		})
	}
}

func seedMultiPathMatch(t testing.TB, workBudget int) *Database {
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
		"MATCH (a), p = shortestPath((b)-->(c)-->(d)) RETURN p",
		"MATCH (a), (b)-[r*3..1]->(c) RETURN c",
		"MATCH (a), (b)-[r*1..3]->(c) MATCH (b)-[r*1..3]->(d) RETURN d",
	} {
		if _, err := db.Query(ctx, sql); err == nil || !strings.Contains(err.Error(), "multi-path source unsupported") {
			t.Errorf("%q: got %v, want unsupported source error", sql, err)
		}
	}
}

func TestSQLMultiPathMatchWorkBudget(t *testing.T) {
	db := seedMultiPathMatch(t, 10)
	result, err := db.Query(context.Background(), "MATCH (a), (b), (c) RETURN a")
	if result != nil || !errors.Is(err, ErrCypherMultiPathWorkBudget) || AsSQLError(err).SQLState != "54000" {
		t.Fatalf("got result=%+v err=%v, want typed work budget error and no output", result, err)
	}
}

func TestSQLMultiPathMatchSinglePathPlansStayStable(t *testing.T) {
	ctx := context.Background()
	plain := seedMultiPathMatch(t, 0)
	optedIn := seedMultiPathMatch(t, 10000)
	for _, query := range []string{
		"MATCH (a {id: 'a'})-[:MULTIPATH_LINK]->(b) RETURN b.id AS target",
		"MATCH (a {id: 'a'})-[:MULTIPATH_LINK]->(b) WHERE b.id = 'c' RETURN b.id AS target",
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
	queries := []string{
		"MATCH (a {id: 'a'})-[:MULTIPATH_LINK]->(b)-[:MULTIPATH_LINK]->(c {id: 'a'}), (x {id: 'c'}) RETURN b.id AS middle",
	}
	if _, ok := any(&parser.QueryDoc{}).(cypherMatchClauseSource); ok {
		queries = append(queries, "MATCH (a {id: 'a'}) MATCH (a)-[:MULTIPATH_LINK]->(b)-[:MULTIPATH_LINK]->(c {id: 'a'}) RETURN b.id AS middle")
	}
	for _, query := range queries {
		results, err := db.QueryWithBoundParamsAndSessionConfig(context.Background(), query, nil, &config)
		if err != nil {
			t.Fatalf("%s: %v", query, err)
		}
		if len(results.Results) != 1 || results.Results[0].Metadata["middle"] != "c" {
			t.Fatalf("%s: unexpected scoped rows: %+v", query, results.Results)
		}
	}
}

type cypherClauseFixture struct {
	name, query string
	want        []string
}

// The same fixtures are suitable for Neo4j with mp_vertices represented by
// nodes carrying the same id values and directed MULTIPATH_LINK edges.
var cypherClauseFixtures = []cypherClauseFixture{
	{"shared vertex and per-clause WHERE", "MATCH (a)-[:MULTIPATH_LINK]->(b) WHERE a.id = 'a' AND b.id = 'b' MATCH (b)-[:MULTIPATH_LINK]->(c) WHERE c.id = 'c' RETURN b.id AS b, c.id AS c", []string{"b/c"}},
	{"bound relationship reused in reverse", "MATCH (a {id:'a'})-[r:MULTIPATH_LINK]->(b {id:'b'}) MATCH (b)<-[r]-(a) RETURN b.id AS b, a.id AS c", []string{"b/a"}},
	{"bound relationship cannot rebind", "MATCH (a {id:'a'})-[r:MULTIPATH_LINK]->(b {id:'b'}) MATCH (b)-[r]->(c) RETURN b.id AS b, c.id AS c", nil},
	{"missing relationship property is null", "MATCH (a {id:'a'})-[r:MULTIPATH_LINK]->(b {id:'b'}) WHERE r.id IS NULL MATCH (b) RETURN a.id AS b, b.id AS c", []string{"a/b"}},
	{"anonymous relationship reused across clauses", "MATCH (a {id:'a'})-[:MULTIPATH_LINK]->(b {id:'b'}) MATCH (b)<-[:MULTIPATH_LINK]-(a) RETURN b.id AS b, a.id AS c", []string{"b/a"}},
	{"anonymous relationship still unique within a clause", "MATCH (a {id:'a'})-[:MULTIPATH_LINK]->(b {id:'b'}) MATCH (a)-[:MULTIPATH_LINK]->(b), (b)<-[:MULTIPATH_LINK]-(a) RETURN b.id AS b, a.id AS c", nil},
	{"empty first clause", "MATCH (a) WHERE a.id = 'absent' MATCH (b) RETURN a.id AS b, b.id AS c", nil},
	{"grouped WITH keeps renamed nodes, relationships and scalars", "MATCH (a {id:'a'})-[r:MULTIPATH_LINK]->(b {id:'b'}) WITH a AS origin, b, r AS prior, b.id AS key MATCH (b)<-[prior]-(origin), (b)-[:MULTIPATH_LINK]->(c) WHERE c.id = 'c' RETURN key AS b, c.id AS c", []string{"b/c"}},
	{"chained WITH and pagination", "MATCH (a {id:'a'}) WITH a AS origin WITH origin AS x MATCH (x)-[:MULTIPATH_LINK]->(c), (y {id:'a'}) RETURN y.id AS b, c.id AS c ORDER BY c SKIP 1 LIMIT 1", []string{"a/c"}},
}

func requireCypherMatchClauses(t testing.TB) {
	t.Helper()
	if _, ok := any(&parser.QueryDoc{}).(cypherMatchClauseSource); !ok {
		t.Skip("lexer dependency predates MATCH clause predicates and grouped WITH")
	}
}

func TestSQLReleasedLexerGroupedMatchCapability(t *testing.T) {
	src := []byte("MATCH (a) WHERE a.id = 'a' MATCH (b) WITH a MATCH (a), (c) RETURN c")
	var doc parser.QueryDoc
	if err := parser.Parse(src, &doc); err != nil {
		t.Fatal(err)
	}
	source, ok := any(&doc).(cypherMatchClauseSource)
	if !ok {
		t.Fatal("lexer dependency must support grouped MATCH clause predicates and grouped MATCH after WITH")
	}
	stmt := doc.SelectStmts[0]
	_, ends, wheres := source.MultiPathMatchClauses(stmt.FromTable)
	_, withEnds, _ := source.MultiPathMatchClauses(source.MultiPathMatchAfterWith(stmt.PipeWithStart))
	if !slices.Equal(ends, []int{1, 2}) || len(wheres) != 2 || wheres[0].Kind == parser.NodeKindUnknown || !slices.Equal(withEnds, []int{2}) {
		t.Fatalf("clause shape: ends=%v wheres=%v grouped after WITH=%v", ends, wheres, withEnds)
	}
}

func TestSQLMultiPathNamedAndShortest(t *testing.T) {
	db := seedMultiPathMatch(t, 10000)
	for _, tc := range []struct {
		name, sql string
		nodes     []string
	}{
		{"named multiple hops", "MATCH p = (a {id:'a'})-[:MULTIPATH_LINK]->(b {id:'b'})-[:MULTIPATH_LINK]->(c {id:'c'}), (c)-[:MULTIPATH_LINK]->(a) RETURN p AS path", []string{"a", "b", "c"}},
		{"renamed through WITH", "MATCH p = (a {id:'a'})-[:MULTIPATH_LINK]->(b {id:'b'}), (c {id:'c'}) WITH p AS saved, c MATCH (c), (d {id:'a'}) RETURN saved AS path", []string{"a", "b"}},
		{"shortest mixed with shared edge", "MATCH (a {id:'a'})-[:MULTIPATH_LINK]->(c {id:'c'}), p = shortestPath((a)-[:MULTIPATH_LINK*1..4]->(c)) RETURN p AS path", []string{"a", "c"}},
		{"shortest before anchor in query text", "MATCH p = shortestPath((a {id:'a'})-[:MULTIPATH_LINK*1..4]->(c)), (c {id:'c'}) RETURN p AS path", []string{"a", "c"}},
		{"shortest after WITH", "MATCH (a {id:'a'}) WITH a MATCH (c {id:'c'}), p = shortestPath((c)-[:MULTIPATH_LINK*1..4]->(a)) RETURN p AS path", []string{"c", "a"}},
		{"zero hop shortest", "MATCH (a {id:'a'}), p = shortestPath((a)-[:MULTIPATH_LINK*0..0]->(b)) RETURN p AS path", []string{"a"}},
		{"two hop shortest with a relationship alias", "MATCH (a {id:'c'}), p = shortestPath((a)-[r:MULTIPATH_LINK*1..4]->(b {id:'b'})) RETURN p AS path", []string{"c", "a", "b"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			result, err := db.Query(context.Background(), tc.sql)
			if err != nil {
				t.Fatal(err)
			}
			if len(result.Results) != 1 {
				t.Fatalf("expected exactly one result, got %+v", result.Results)
			}
			value, ok := result.Results[0].Metadata["path"].(GraphPath)
			if !ok || !slices.Equal(value.Nodes, tc.nodes) || len(value.EdgeTypes) != len(tc.nodes)-1 || len(value.EdgeWeights) != len(value.EdgeTypes) {
				t.Fatalf("path = %#v, expected nodes %v", result.Results[0].Metadata["path"], tc.nodes)
			}
		})
	}
	_, err := db.Query(context.Background(), "MATCH p = (a)-->(b), (c) WITH a MATCH (a), (d) RETURN p")
	if err == nil || AsSQLError(err).Code != SQLErrorUndefinedColumn {
		t.Fatalf("dropped path alias should be out of scope: %v", err)
	}
	if _, err := db.Query(context.Background(), "MATCH (a {id:'a'}), p=shortestPath((a)-[:MULTIPATH_LINK*0..4]->(a)) RETURN p"); err == nil {
		t.Fatal("shortestPath accepted the same bound vertex at both endpoints")
	}
	out, err := db.Query(context.Background(), "MATCH (a {id:'c'}), p=shortestPath((a)-[r:MULTIPATH_LINK*1..4]->(b {id:'b'})) RETURN r")
	if err != nil || out == nil || len(out.Results) != 1 {
		t.Fatalf("shortest relationships: result=%+v err=%v", out, err)
	}
	relationships, ok := out.Results[0].Metadata["r"].([]map[string]interface{})
	if !ok || len(relationships) != 2 || relationships[0]["target_id"] != relationships[1]["source_id"] {
		t.Fatalf("shortest relationships out of order: %#v", out.Results[0].Metadata["r"])
	}
}

func TestSQLMultiPathMatchClausePipeline(t *testing.T) {
	requireCypherMatchClauses(t)
	db := seedMultiPathMatch(t, 10000)
	for _, tc := range cypherClauseFixtures {
		t.Run(tc.name, func(t *testing.T) {
			results, err := db.Query(context.Background(), tc.query)
			if err != nil {
				t.Fatal(err)
			}
			var got []string
			for _, row := range results.Results {
				got = append(got, fmt.Sprintf("%s/%s", row.Metadata["b"], row.Metadata["c"]))
			}
			slices.Sort(got)
			if !slices.Equal(got, tc.want) {
				t.Fatalf("rows = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestSQLMultiPathMatchClauseScope(t *testing.T) {
	requireCypherMatchClauses(t)
	db := seedMultiPathMatch(t, 10000)
	for _, sql := range []string{
		"MATCH (a) WHERE b.id = 'b' MATCH (b) RETURN b",
		"MATCH (a)-[:MULTIPATH_LINK]->(b) WITH a MATCH (a), (c) WHERE b.id = c.id RETURN c",
		"MATCH (a)-[:MULTIPATH_LINK]->(b) WITH a MATCH (a), (c) RETURN b.id",
	} {
		_, err := db.Query(context.Background(), sql)
		if err == nil || AsSQLError(err).Code != SQLErrorUndefinedColumn || !strings.Contains(err.Error(), "is not in scope") {
			t.Errorf("%q: got %v, want bind scope error", sql, err)
		}
	}
}

func TestSQLMultiPathMatchEmptyClauseSkipsLaterWork(t *testing.T) {
	requireCypherMatchClauses(t)
	db := seedMultiPathMatch(t, 6)
	result, err := db.Query(context.Background(), "MATCH (a) WHERE a.id = 'absent' MATCH (b), (c) RETURN a")
	if err != nil || result == nil || len(result.Results) != 0 {
		t.Fatalf("got %+v, err=%v, want an empty result within budget", result, err)
	}
}

func TestSQLMultiPathMatchClauseBudget(t *testing.T) {
	requireCypherMatchClauses(t)
	db := seedMultiPathMatch(t, 10)
	result, err := db.Query(context.Background(), "MATCH (a) MATCH (b), (c) RETURN a")
	if result != nil || !errors.Is(err, ErrCypherMultiPathWorkBudget) {
		t.Fatalf("got result=%+v err=%v, want shared budget error and no rows", result, err)
	}
}

func TestSQLMultiPathWideProductBudgetAndFilterPushdown(t *testing.T) {
	ctx := context.Background()
	db := seedMultiPathMatch(t, 12)
	query := "MATCH (a), (b), (c), (d), (e), (f), (g), (h) "
	result, err := db.Query(ctx, query+"RETURN a.id")
	if result != nil || !errors.Is(err, ErrCypherMultiPathWorkBudget) {
		t.Fatalf("wide product: result=%+v err=%v, want work-budget failure and no output", result, err)
	}
	result, err = db.Query(ctx, query+"WHERE a.id = 'missing' AND h.id = 'b' RETURN a.id")
	if err != nil || result == nil || len(result.Results) != 0 {
		t.Fatalf("pushed predicate: result=%+v err=%v, want empty result within budget", result, err)
	}
}

func TestSQLMultiPathMergeFailureLeavesStorageUnchanged(t *testing.T) {
	ctx := context.Background()
	db := seedMultiPathMatch(t, 15)
	_, err := db.Query(ctx, "MATCH (a), (b), (c) MERGE (a)-[:MULTIPATH_LINK]->(z {id:'absent', label:'other'})")
	if !errors.Is(err, ErrCypherMultiPathWorkBudget) {
		t.Fatalf("got %v, want grouped MERGE prefix work-budget error", err)
	}
	result, err := db.Query(ctx, "SELECT id FROM mp_vertices WHERE id = 'absent'")
	if err != nil || result == nil || len(result.Results) != 0 {
		t.Fatalf("grouped MERGE changed storage: %+v, err=%v", result, err)
	}
}

func TestSQLMultiPathQuantifiedRelationships(t *testing.T) {
	db := seedMultiPathMatch(t, 10000)
	for _, tc := range []struct {
		sql   string
		nodes [][]string
	}{
		{"MATCH p = (a {id:'a'})-[:MULTIPATH_LINK*1..2]->(b {id:'c'}), (c {id:'a'}) RETURN p", [][]string{{"a", "b", "c"}, {"a", "c"}}},
		{"MATCH p = (a {id:'a'})-[:MULTIPATH_LINK*2..2]-(b {id:'a'}), (c {id:'a'}) RETURN p", [][]string{{"a", "b", "a"}, {"a", "b", "a"}, {"a", "c", "a"}, {"a", "c", "a"}}},
		{"MATCH p = (a {id:'a'})-[:MULTIPATH_LINK*0..0]->(b), (c {id:'a'}) RETURN p", [][]string{{"a"}}},
		{"MATCH (a {id:'a'})-[:MULTIPATH_LINK]->(b {id:'b'}), p = (b)<-[:MULTIPATH_LINK*1..1]-(a) RETURN p", nil},
		{"MATCH (a {id:'a'})-[:MULTIPATH_LINK]->(b {id:'b'}) MATCH p = (b)<-[:MULTIPATH_LINK*1..1]-(a) RETURN p", [][]string{{"b", "a"}}},
	} {
		result, err := db.Query(context.Background(), tc.sql)
		if err != nil {
			t.Fatalf("%s: %v", tc.sql, err)
		}
		got := make([]string, 0, len(result.Results))
		for _, row := range result.Results {
			p, ok := row.Metadata["p"].(GraphPath)
			if !ok {
				t.Fatalf("%s: unexpected path %#v", tc.sql, row.Metadata)
			}
			got = append(got, strings.Join(p.Nodes, "/"))
		}
		want := make([]string, 0, len(tc.nodes))
		for _, nodes := range tc.nodes {
			want = append(want, strings.Join(nodes, "/"))
		}
		slices.Sort(got)
		if !slices.Equal(got, want) {
			t.Fatalf("%s: got %v, want %v", tc.sql, got, want)
		}
	}
}

func TestSQLMultiPathUnboundedQuantifiers(t *testing.T) {
	db := seedMultiPathMatch(t, 10000)
	const star = "MATCH p = (a {id:'a'})-[:MULTIPATH_LINK*]->(b {id:'a'}), (c {id:'a'}) RETURN p"
	queries := []string{"MATCH p = (a {id:'a'})-[:MULTIPATH_LINK]->+(b {id:'a'}), (c {id:'a'}) RETURN p"}
	if _, ok := any(&parser.Edge{}).(interface{ CypherMinHops() uint16 }); ok {
		queries = append(queries, star)
	} else if _, err := db.Query(context.Background(), star); err == nil || !strings.Contains(err.Error(), "unbounded star requires lexer support") {
		t.Fatalf("lexer without bracket-star bounds: %v", err)
	}
	for _, query := range queries {
		out, err := db.Query(context.Background(), query)
		if err != nil || len(out.Results) == 0 {
			t.Fatalf("%s: expected nonempty trails, result=%+v err=%v", query, out, err)
		}
		for _, result := range out.Results {
			path := result.Metadata["p"].(GraphPath)
			if len(path.Nodes) < 2 {
				t.Fatalf("%s: an unbounded one-or-more path took no hops: %+v", query, path)
			}
		}
	}
}

func TestSQLMultiPathWithBarriers(t *testing.T) {
	db := seedMultiPathMatch(t, 10000)
	for _, tc := range []struct {
		query, want string
	}{
		{"MATCH (a {id:'a'})-[:MULTIPATH_LINK]->(b), (c {id:'a'}) WITH a, b.id AS target ORDER BY target DESC SKIP 1 LIMIT 1 MATCH (a), (x {id:'a'}) RETURN target AS value", "b"},
		{"MATCH (a)-[:MULTIPATH_LINK]->(b), (c {id:'a'}) WITH a, count(*) AS n ORDER BY a.id DESC SKIP 1 LIMIT 1 MATCH (a), (x {id:'a'}) RETURN a.id AS value", "b"},
		{"MATCH (a {id:'absent'}), (b) WITH count(*) AS n MATCH (c {id:'a'}), (d {id:'b'}) RETURN n AS value", "0"},
		{"MATCH (a {id:'a'}), (b) WITH a, count(*) AS n WITH a, n ORDER BY n LIMIT 1 MATCH (a), p = shortestPath((a)-[:MULTIPATH_LINK*1..4]->(c {id:'b'})) RETURN n AS value", "3"},
	} {
		result, err := db.Query(context.Background(), tc.query)
		if err != nil || len(result.Results) != 1 || fmt.Sprint(result.Results[0].Metadata["value"]) != tc.want {
			t.Fatalf("%s: got %+v, err=%v, want %s", tc.query, result, err, tc.want)
		}
	}
	_, err := db.Query(context.Background(), "MATCH (a), (b) WITH a, count(*) AS n MATCH (a), (c) RETURN b.id")
	if err == nil || AsSQLError(err).Code != SQLErrorUndefinedColumn {
		t.Fatalf("aggregate WITH carried a dropped alias: %v", err)
	}
	if _, ok := any(&parser.QueryDoc{}).(interface{ MultiPathMatchOptional(parser.NodeRef) []bool }); ok {
		result, err := db.Query(context.Background(), "MATCH (a)-[:MULTIPATH_LINK]->(b), (c {id:'a'}) WITH a, count(*) AS n ORDER BY a.id DESC LIMIT 1 WHERE n = 2 MATCH (a), (x {id:'a'}) RETURN a.id AS value")
		if err != nil || len(result.Results) != 0 {
			t.Fatalf("WHERE after WITH pagination: result=%+v err=%v, want no rows", result, err)
		}
	}
}

func TestSQLMultiPathGroupedMerge(t *testing.T) {
	ctx := context.Background()
	db := seedMultiPathMatch(t, 10000)
	result, err := db.Query(ctx, "MATCH (a {id:'a'}), (b {id:'b'}) MATCH (b)-[:MULTIPATH_LINK]->(c {id:'c'}) MERGE (a)-[:MULTIPATH_LINK]->(z {id:'new', label:'other'}) RETURN z.id AS id")
	if err != nil || len(result.Results) != 1 || result.Results[0].Metadata["id"] != "new" {
		t.Fatalf("grouped MERGE: %+v, %v", result, err)
	}
	if _, ok := any(&parser.QueryDoc{}).(interface{ MultiPathMergeMatchWheres(int32) []parser.NodeRef }); ok {
		result, err := db.Query(ctx, "MATCH (a), (b {id:'b'}) WHERE a.id = 'a' MATCH (b)-[:MULTIPATH_LINK]->(c) WHERE c.id = 'c' MERGE (a)-[:MULTIPATH_LINK]->(z {id:'guarded', label:'other'}) RETURN z.id AS id")
		if err != nil || len(result.Results) != 1 || result.Results[0].Metadata["id"] != "guarded" {
			t.Fatalf("grouped MERGE with WHERE: %+v, %v", result, err)
		}
	}
	epoch, err := db.BeginEpochTx(ctx)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = epoch.Rollback(ctx) })
	txCtx := epoch.Context(ctx)
	if _, err := db.Query(txCtx, "MATCH (a {id:'a'}), (b {id:'b'}) MERGE (a)-[:UNREGISTERED_GROUPED_MERGE]->(z {id:'rollback', label:'other'})"); err == nil {
		t.Fatal("MERGE with an unregistered edge type succeeded")
	}
	result, err = db.Query(txCtx, "SELECT id FROM mp_vertices WHERE id = 'rollback'")
	if err != nil || len(result.Results) != 0 {
		t.Fatalf("grouped MERGE staged a partial write: %+v, %v", result, err)
	}
	off := seedMultiPathMatch(t, 0)
	_, err = off.Query(ctx, "MATCH (a {id:'a'}), (b {id:'b'}) MERGE (a)-[:MULTIPATH_LINK]->(z {id:'opted-out', label:'other'})")
	if err == nil || !strings.Contains(err.Error(), "multi-path source unsupported") {
		t.Fatalf("grouped MERGE without opt-in: %v", err)
	}
	result, err = off.Query(ctx, "SELECT id FROM mp_vertices WHERE id = 'opted-out'")
	if err != nil || len(result.Results) != 0 {
		t.Fatalf("grouped MERGE wrote with opt-in disabled: %+v, %v", result, err)
	}
}

func TestSQLMultiPathOptionalAndExplain(t *testing.T) {
	if _, ok := any(&parser.QueryDoc{}).(interface{ MultiPathMatchOptional(parser.NodeRef) []bool }); !ok {
		t.Fatal("the minimum lexer version must support OPTIONAL MATCH and native MATCH EXPLAIN")
	}
	ctx := context.Background()
	db := seedMultiPathMatch(t, 10000)
	for _, sql := range []string{
		"MATCH (a {id:'a'}) OPTIONAL MATCH (a)-[:MULTIPATH_LINK]->(b {id:'absent'}), (c {id:'c'}) RETURN b.id AS b, c.id AS c",
		"MATCH (a {id:'a'}) OPTIONAL MATCH (a)-[:MULTIPATH_LINK]->(b), (c {id:'c'}) WHERE b.id = 'absent' RETURN b.id AS b, c.id AS c",
		"MATCH (a {id:'a'}) OPTIONAL MATCH (a)-[:MULTIPATH_LINK]->(b {id:'absent'}), (c {id:'c'}) WITH b, c OPTIONAL MATCH (b), (c) RETURN b.id AS b, c.id AS c",
		"OPTIONAL MATCH (b {id:'absent'}), (c {id:'c'}) RETURN b.id AS b, c.id AS c",
	} {
		result, err := db.Query(ctx, sql)
		if err != nil || len(result.Results) != 1 || result.Results[0].Metadata["b"] != nil || result.Results[0].Metadata["c"] != nil {
			t.Fatalf("%s: got %+v err=%v, want one null-extended row", sql, result, err)
		}
	}
	optional := "MATCH (a {id:'a'}) OPTIONAL MATCH (a)-[:MULTIPATH_LINK]->(b {id:'b'}), (c {id:'c'}) RETURN b.id AS b, c.id AS c"
	result, err := db.Query(ctx, optional)
	if err != nil || len(result.Results) != 1 || result.Results[0].Metadata["b"] != "b" || result.Results[0].Metadata["c"] != "c" {
		t.Fatalf("successful optional group: result=%+v err=%v", result, err)
	}
	result, err = seedMultiPathMatch(t, 7).Query(ctx, optional)
	if result != nil || !errors.Is(err, ErrCypherMultiPathWorkBudget) {
		t.Fatalf("optional group treated budget exhaustion as a missing match: result=%+v err=%v", result, err)
	}
	for _, analyze := range []string{"", "ANALYZE "} {
		sql := "EXPLAIN " + analyze + "MATCH (a {id:'a'}), (b {id:'b'}) RETURN a.id AS id"
		for _, db := range []*Database{db, seedMultiPathMatch(t, 0)} {
			result, err := db.Query(ctx, sql)
			if db.config.cypherMultiPathWork == 0 {
				if err == nil || !strings.Contains(err.Error(), "multi-path source unsupported") {
					t.Fatalf("option disabled: result=%+v err=%v", result, err)
				}
				continue
			}
			if err != nil || len(result.Results) != 1 {
				t.Fatalf("%s: result=%+v err=%v", sql, result, err)
			}
			plan, ok := result.Results[0].Metadata[sqlExplainColumn].(SQLExplainPlan)
			if !ok || plan.Strategy != "graph_grouped_match" || (plan.ActualRows != 0) != (analyze != "") {
				t.Fatalf("%s: plan=%+v", sql, plan)
			}
		}
	}
}

func BenchmarkSQLMultiPathClausePipeline(b *testing.B) {
	requireCypherMatchClauses(b)
	db := seedMultiPathMatch(b, 100000)
	for _, tc := range []struct{ name, query string }{
		{"single_group", "MATCH (a {id:'a'})-[:MULTIPATH_LINK]->(b), (b)-[:MULTIPATH_LINK]->(c) RETURN c.id AS target"},
		{"consecutive", "MATCH (a {id:'a'})-[:MULTIPATH_LINK]->(b) MATCH (b)-[:MULTIPATH_LINK]->(c) RETURN c.id AS target"},
		{"group_after_with", "MATCH (a {id:'a'})-[:MULTIPATH_LINK]->(b) WITH a, b MATCH (b)-[:MULTIPATH_LINK]->(c), (a) RETURN c.id AS target"},
		{"wide_disjoint", "MATCH (a), (b), (c), (d), (e) RETURN a.id AS target"},
		{"wide_filtered", "MATCH (a), (b), (c), (d), (e) WHERE a.id = 'a' AND b.id = 'b' RETURN a.id AS target"},
	} {
		b.Run(tc.name, func(b *testing.B) {
			ctx := context.Background()
			b.ReportAllocs()
			for b.Loop() {
				if _, err := db.Query(ctx, tc.query); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
