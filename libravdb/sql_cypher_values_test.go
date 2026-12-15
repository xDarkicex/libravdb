package libravdb

import (
	"context"
	"errors"
	"reflect"
	"testing"

	"github.com/xDarkicex/lexer/parser"
)

func requireCypherValues(t *testing.T) {
	t.Helper()
	if _, ok := any(&parser.QueryDoc{}).(cypherExpressionSource); !ok {
		t.Skip("requires the lexer with native Cypher collection expressions")
	}
}

// These cases use the same facts as the Neo4j reference fixture. IDs are
// properties so results don't depend on either engine's storage identities.
var cypherValueFixtures = []struct {
	name, query string
	want        []interface{}
}{
	{"named path", "MATCH p = (a {id:'a'})-[:MULTIPATH_LINK]->(b {id:'b'}) RETURN {ids:[n IN nodes(p) | n.id], types:[r IN relationships(p) | type(r)], length:length(p)} AS value",
		[]interface{}{map[string]interface{}{"ids": []interface{}{"a", "b"}, "types": []interface{}{"MULTIPATH_LINK"}, "length": int64(1)}}},
	{"reverse shortest path through WITH", "MATCH p = shortestPath((a {id:'c'})<-[:MULTIPATH_LINK*1..4]-(b {id:'a'})), (b) WITH p AS saved RETURN {first:nodes(saved)[0].id, last:nodes(saved)[-1].id, length:length(saved)} AS value",
		[]interface{}{map[string]interface{}{"first": "c", "last": "a", "length": int64(1)}}},
	{"quantified path", "MATCH p=(a {id:'c'})-[:MULTIPATH_LINK*2..2]->(b {id:'b'}) RETURN [n IN nodes(p)[1..] | n.id] AS value",
		[]interface{}{[]interface{}{"a", "b"}}},
	{"unwind bound nodes", "MATCH p=(a {id:'a'})-[:MULTIPATH_LINK]->(b {id:'b'}) UNWIND nodes(p) AS n RETURN n.id AS value ORDER BY value",
		[]interface{}{"a", "b"}},
	{"unwind scopes and slices", "UNWIND [1,2,null,3][..-1] AS x WITH x AS y UNWIND [x IN [y,10] WHERE x IS NOT NULL | x + 1] AS z RETURN z AS value ORDER BY value",
		[]interface{}{int64(2), int64(3), int64(11), int64(11), int64(11)}},
	{"list and map access", "UNWIND [{nested:{value:[1,2]}}] AS m RETURN m.nested.value[99] AS value", []interface{}{nil}},
	{"optional bound-to-null chain", "MATCH (a {id:'a'}) OPTIONAL MATCH (a)-->(b {id:'missing'}) OPTIONAL MATCH (b)-->(c) WITH DISTINCT b, c OPTIONAL MATCH (a {id:'a'})-->(d {id:'b'}) RETURN {b:b.id, c:c.id, d:d.id, cmp:NOT (b.id = 'x'), flag:b.id = 'x' OR true} AS value",
		[]interface{}{map[string]interface{}{"b": nil, "c": nil, "d": "b", "cmp": nil, "flag": true}}},
	{"optional counts", "MATCH (a) OPTIONAL MATCH (a)-->(b {id:'c'}) WITH count(*) AS rows, count(b) AS found, collect(b.id) AS ids RETURN {rows:rows, found:found, ids:ids} AS value",
		[]interface{}{map[string]interface{}{"rows": int64(3), "found": int64(2), "ids": []interface{}{"c", "c"}}}},
	{"empty aggregate", "MATCH (a {id:'no'}) OPTIONAL MATCH (a)-->(b) WITH count(b) AS found, sum(b.rank) AS total, collect(b.id) AS ids RETURN {found:found,total:total,ids:ids} AS value",
		[]interface{}{map[string]interface{}{"found": int64(0), "total": int64(0), "ids": []interface{}{}}}},
	{"null sorting", "MATCH (a) OPTIONAL MATCH (a)-->(b {id:'c'}) RETURN b.id AS value ORDER BY value DESC", []interface{}{nil, "c", "c"}},
	{"null and distinct", "UNWIND [null, 'a', 'a', 'c', null] AS id OPTIONAL MATCH (a {id:'a'}) WHERE a.id = id WITH DISTINCT id, a ORDER BY id DESC RETURN {id:id, match:a.id} AS value",
		[]interface{}{map[string]interface{}{"id": nil, "match": nil}, map[string]interface{}{"id": "c", "match": nil}, map[string]interface{}{"id": "a", "match": "a"}}},
}

func TestSQLCypherValueFixtures(t *testing.T) {
	requireCypherValues(t)
	db := seedMultiPathMatch(t, 10000)
	for _, fixture := range cypherValueFixtures {
		t.Run(fixture.name, func(t *testing.T) {
			out, err := db.Query(context.Background(), fixture.query)
			if err != nil {
				t.Fatal(err)
			}
			var values []interface{}
			for _, row := range out.Results {
				values = append(values, row.Metadata["value"])
			}
			if !reflect.DeepEqual(values, fixture.want) {
				t.Fatalf("got %#v, want %#v", values, fixture.want)
			}
		})
	}
}

func TestSQLCypherPathNodesCanBindLaterPatterns(t *testing.T) {
	requireCypherValues(t)
	db := seedMultiPathMatch(t, 10000)
	for _, query := range []string{
		"MATCH p=(a {id:'a'})-[:MULTIPATH_LINK]->(b {id:'b'}) WITH nodes(p) AS ns UNWIND ns AS n MATCH (n)-[:MULTIPATH_LINK]->(c {id:'c'}) RETURN n.id AS id ORDER BY id",
		"MATCH p=(a {id:'a'})-[:MULTIPATH_LINK]->(b {id:'b'}) WITH nodes(p)[0] AS n, nodes(p)[1] AS other WITH DISTINCT n, other MATCH (n)-[:MULTIPATH_LINK]->(other) UNWIND [n.id, other.id] AS id RETURN id ORDER BY id",
	} {
		out, err := db.Query(context.Background(), query)
		if err != nil || out.Total != 2 || out.Results[0].Metadata["id"] != "a" || out.Results[1].Metadata["id"] != "b" {
			t.Fatalf("%s: %#v %v", query, out, err)
		}
	}
}

func TestSQLCypherUnwindScopeAndBudget(t *testing.T) {
	requireCypherValues(t)
	db := seedMultiPathMatch(t, 30)
	for _, query := range []string{
		"UNWIND [1] AS n WITH n AS saved RETURN n",
		"UNWIND [1] AS n UNWIND [2] AS n RETURN n",
		"UNWIND [x IN [1] | x] AS y RETURN x",
	} {
		_, err := db.Query(context.Background(), query)
		if err == nil || AsSQLError(err).Code != SQLErrorUndefinedColumn {
			t.Fatalf("%s: expected scope error, got %v", query, err)
		}
	}
	out, err := db.Query(context.Background(), "UNWIND [1,2,3,4,5,6] AS n OPTIONAL MATCH (a), (b) RETURN n")
	if out != nil || !errors.Is(err, ErrCypherMultiPathWorkBudget) {
		t.Fatalf("budget returned %#v, %v", out, err)
	}
}

func TestSQLCypherSharedGraphAndHistoricalSnapshot(t *testing.T) {
	db := seedMultiPathMatch(t, 10000)
	ctx := context.Background()
	mustExecSQL(t, db, "CREATE GRAPH TABLE mp_other (id TEXT PRIMARY KEY, label TEXT NOT NULL)")
	mustExecSQL(t, db, "INSERT INTO mp_other (id,label) VALUES ('right','across'), ('a','same record ID')")
	left, err := db.GetNodeID(ctx, "mp_vertices", "c")
	if err != nil {
		t.Fatal(err)
	}
	right, err := db.GetNodeID(ctx, "mp_other", "right")
	if err != nil {
		t.Fatal(err)
	}
	epoch, err := db.BeginEpochTx(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer rollbackTestEpoch(t, ctx, epoch)
	if err := epoch.AddGraphEdge("mp_vertices", left, right, 1, ResolveEdgeKind("MULTIPATH_LINK")); err != nil {
		t.Fatal(err)
	}
	if err := epoch.Commit(ctx); err != nil {
		t.Fatal(err)
	}
	lsn, err := db.LatestCommitLSN(ctx)
	if err != nil {
		t.Fatal(err)
	}
	sql := "MATCH (a {id:'c'}), (b {id:'right'}) WITH DISTINCT a,b MATCH (a)-[:MULTIPATH_LINK]->(b) RETURN b.label AS value"
	check := func(out *SearchResults, err error) {
		t.Helper()
		if err != nil || out.Total != 1 || out.Results[0].Metadata["value"] != "across" {
			t.Fatalf("shared graph value: %#v %v", out, err)
		}
	}
	check(db.Query(ctx, sql))
	mustExecSQL(t, db, "MATCH (r {id:'right'}) DETACH DELETE r")
	if out, err := db.Query(ctx, sql); err != nil || out.Total != 0 {
		t.Fatalf("deleted target remains visible: %#v %v", out, err)
	}
	check(db.QueryAtLSN(ctx, lsn, sql, nil, nil))
}

func TestSQLCypherGroupedShardedSnapshot(t *testing.T) {
	ctx := context.Background()
	db, err := Open(WithStoragePath(testDBPath(t)), WithCypherMultiPathMatch(10000))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	g, err := NewGraph(GraphConfig{})
	if err != nil {
		t.Fatal(err)
	}
	col, err := db.CreateCollection(ctx, "cypher_shards", WithDimension(1), WithFlat(), WithGraph(g), WithSharding(true))
	if err != nil {
		t.Fatal(err)
	}
	for _, id := range []string{"a", "b"} {
		if err := col.Insert(ctx, id, []float32{1}, map[string]interface{}{"tag": id}); err != nil {
			t.Fatal(err)
		}
	}
	mustExecSQL(t, db, "CREATE EDGE TYPE CYPHER_SHARD_EDGE")
	a, err := col.LookupNodeID(ctx, "a")
	if err != nil {
		t.Fatal(err)
	}
	b, err := col.LookupNodeID(ctx, "b")
	if err != nil {
		t.Fatal(err)
	}
	txn := g.BeginTxn()
	txn.SetCollection(col.getShard("a").name)
	if err := g.AddEdge(txn, a, b, 1, ResolveEdgeKind("CYPHER_SHARD_EDGE")); err != nil {
		t.Fatal(err)
	}
	if err := txn.Commit(ctx); err != nil {
		t.Fatal(err)
	}
	lsn, err := db.LatestCommitLSN(ctx)
	if err != nil {
		t.Fatal(err)
	}
	sql := "MATCH (a {id:'a'}), (b {id:'b'}) MATCH (a)-[:CYPHER_SHARD_EDGE]->(b) RETURN b.id AS id"
	for _, historical := range []bool{false, true} {
		var result *SearchResults
		if historical {
			result, err = db.QueryAtLSN(ctx, lsn, sql, nil, nil)
		} else {
			result, err = db.Query(ctx, sql)
		}
		if err != nil || result.Total != 1 || result.Results[0].Metadata["id"] != "b" {
			t.Fatalf("historical=%t result=%#v err=%v", historical, result, err)
		}
	}
}

func BenchmarkSQLCypherValuePipeline(b *testing.B) {
	if _, ok := any(&parser.QueryDoc{}).(cypherExpressionSource); !ok {
		b.Skip("requires the lexer with native Cypher collection expressions")
	}
	db := seedMultiPathMatch(b, 10000)
	ctx := context.Background()
	for _, bench := range []struct{ name, query string }{
		{"quantified_path_unwind", "MATCH p=(a {id:'a'})-[:MULTIPATH_LINK*1..3]->(b) WITH nodes(p) AS ns UNWIND ns AS n RETURN n.id AS id"},
		{"optional_chain", "MATCH (a) OPTIONAL MATCH (a)-->(b {id:'c'}) OPTIONAL MATCH (b)-->(c {id:'missing'}) WITH DISTINCT a,b,c RETURN count(b) AS matches, count(c) AS misses"},
		{"wide_quantified_group", "MATCH (a)-[:MULTIPATH_LINK*1..2]->(b),(c)-[:MULTIPATH_LINK*1..2]->(d),(e) WHERE e.id='a' RETURN a.id AS a,b.id AS b,c.id AS c,d.id AS d"},
	} {
		b.Run(bench.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				if _, err := db.Query(ctx, bench.query); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestSQLReleasedLexerStage4Capability(t *testing.T) {
	var doc parser.QueryDoc
	query := "UNWIND [1,2] AS value WITH value MATCH (n) SET n.note = value RETURN value"
	if err := parser.Parse([]byte(query), &doc); err != nil {
		t.Fatalf("the released lexer must parse Stage 4 grammar: %v", err)
	}
	expressions, hasExpressions := any(&doc).(cypherExpressionSource)
	writes, hasWrites := any(&doc).(interface {
		CypherPipelineWrite(int32) (int32, int32, []parser.NodeRef, bool)
	})
	if !hasExpressions || !hasWrites || len(doc.WithClauses) < 2 || len(doc.SelectStmts) == 0 {
		t.Fatal("the released lexer must expose Stage 4 write and UNWIND metadata")
	}
	expr, alias := expressions.CypherUnwind(0)
	_, count, _, _ := writes.CypherPipelineWrite(doc.SelectStmts[0].ID)
	if expr.Kind == parser.NodeKindUnknown || alias.Kind != parser.NodeKindIdentifier || count != 1 {
		t.Fatalf("Stage 4 metadata missing: expr=%v alias=%v assignments=%d", expr, alias, count)
	}
}
