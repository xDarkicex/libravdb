package libravdb

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/xDarkicex/lexer/parser"
)

const mixedCTEQuery = `WITH recent AS (
 SELECT pk, vec FROM docs AS OF LSN $lsn WHERE tenant = $t
)
MATCH (n {id: recent.pk})-[:STAGE5_LINK*1..2]->(m)
WHERE vector_distance(m.vec, recent.vec) < 0.3
RETURN recent.pk, m.id
ORDER BY m.id
LIMIT 50`

const mixedExistsQuery = `SELECT d.pk
FROM docs d AS OF TIMESTAMP $ts
WHERE EXISTS {
 MATCH (d)-[:STAGE5_LINK*1..2]->(x)
 WHERE x.tenant = d.tenant AND x.kind = 'invoice'
}
ORDER BY pk`

var mixedExistsAtLSN = strings.Replace(mixedExistsQuery, "AS OF TIMESTAMP $ts", "AS OF LSN $lsn", 1)

func requireGraphSubqueryLexer(t testing.TB) {
	t.Helper()
	if _, ok := any(&parser.QueryDoc{}).(graphSubquerySource); !ok {
		if os.Getenv("LIBRAVDB_REQUIRE_STAGE5_LEXER") == "1" {
			t.Fatal("the paired lexer must expose Stage 5 graph subquery metadata")
		}
		t.Skip("requires the lexer with relational MATCH and graph subquery blocks")
	}
}

func seedGraphParityFixture(t testing.TB, work int) (*Database, *TemporalSnapshot) {
	t.Helper()
	ctx := context.Background()
	db, err := Open(WithStoragePath(filepath.Join(t.TempDir(), "parity.libravdb")), WithCypherMultiPathMatch(work))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = db.Close() })
	for _, sql := range []string{
		"CREATE GRAPH TABLE docs (id TEXT PRIMARY KEY, pk TEXT, vec VECTOR(2), tenant TEXT, kind TEXT)",
		"CREATE EDGE TYPE STAGE5_LINK",
		"INSERT INTO docs (id, pk, vec, tenant, kind) VALUES ('a','a','[1,0]','local','anchor'), ('b','b','[1,0]','local','invoice'), ('c','c','[0,1]','foreign','invoice'), ('d','d','[1,0]','local','invoice')",
		"INSERT INTO GRAPH_EDGES VALUES ('a','STAGE5_LINK','b')",
		"INSERT INTO GRAPH_EDGES VALUES ('a','STAGE5_LINK','c')",
		"INSERT INTO GRAPH_EDGES VALUES ('b','STAGE5_LINK','d')",
	} {
		if _, err := db.Query(ctx, sql); err != nil {
			t.Fatalf("%s: %v", sql, err)
		}
	}
	lsn, err := db.LatestCommitLSN(ctx)
	if err != nil {
		t.Fatal(err)
	}
	snapshot, err := db.SnapshotAtLSN(ctx, lsn)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(snapshot.Close)
	return db, snapshot
}

func TestSQLGraphParityMixedSnapshot(t *testing.T) {
	requireGraphSubqueryLexer(t)
	db, snapshot := seedGraphParityFixture(t, 10000)
	ctx := context.Background()
	// One post-snapshot vector update, relationship deletion, and relationship insertion
	// catch independently resolved or live reads on either side of the graph operator.
	for _, sql := range []string{
		"UPDATE docs SET vec = '[0,1]', kind = 'updated' WHERE pk = 'b'",
		"MATCH (a {id:'b'})-[r:STAGE5_LINK]->(b {id:'d'}) DELETE r",
	} {
		mustExecSQL(t, db, sql)
	}
	deletedLSN, err := db.LatestCommitLSN(ctx)
	if err != nil {
		t.Fatal(err)
	}
	deleted, err := db.SnapshotAtLSN(ctx, deletedLSN)
	if err != nil {
		t.Fatal(err)
	}
	defer deleted.Close()
	mustExecSQL(t, db, "INSERT INTO GRAPH_EDGES VALUES ('d','STAGE5_LINK','b')")
	params := QueryParams{"lsn": snapshot.LSN, "ts": snapshot.Timestamp, "t": "local"}
	got, err := db.QueryWithParams(ctx, mixedCTEQuery, params)
	if err != nil {
		t.Fatal(err)
	}
	pairs := map[string]int{}
	for _, row := range got.Results {
		a, _ := row.Metadata["pk"].(string)
		b, _ := row.Metadata["id"].(string)
		pairs[a+"->"+b]++
	}
	if want := map[string]int{"a->b": 1, "a->d": 1, "b->d": 1}; !reflect.DeepEqual(pairs, want) {
		t.Fatalf("historical CTE + vector + graph: %v, want %v", pairs, want)
	}
	checkExists := func(query string, params QueryParams, want []string) {
		t.Helper()
		result, err := db.QueryWithParams(ctx, query, params)
		if err != nil {
			t.Fatal(err)
		}
		var ids []string
		for _, row := range result.Results {
			ids = append(ids, row.Metadata["pk"].(string))
		}
		if !reflect.DeepEqual(ids, want) {
			t.Fatalf("historical correlated EXISTS: %v, want %v, params %v", ids, want, params)
		}
	}
	// The original LSN always sees b -> d. Timestamp reads include all
	// commits on the same tick, including the deletion if it tied.
	want := []string{"a", "b"}
	checkExists(mixedExistsAtLSN, params, want)
	if deleted.Timestamp.Equal(snapshot.Timestamp) {
		want = nil
	}
	checkExists(mixedExistsQuery, params, want)
	checkExists(mixedExistsQuery, QueryParams{"ts": deleted.Timestamp}, nil)
	got, err = db.QueryWithParams(ctx, `SELECT d.pk, COUNT {
 MATCH (d)-[:STAGE5_LINK*1..2]->(x) WHERE x.tenant = d.tenant
} AS matches FROM docs d AS OF LSN $lsn ORDER BY pk`, params)
	if err != nil {
		t.Fatal(err)
	}
	counts := map[string]interface{}{}
	for _, row := range got.Results {
		counts[row.Metadata["pk"].(string)] = row.Metadata["matches"]
	}
	if want := (map[string]interface{}{"a": int64(2), "b": int64(1), "c": int64(0), "d": int64(0)}); !reflect.DeepEqual(counts, want) {
		t.Fatalf("historical correlated COUNT: %v, want %v", counts, want)
	}
}

func TestSQLGraphParitySharedBudget(t *testing.T) {
	requireGraphSubqueryLexer(t)
	db, snapshot := seedGraphParityFixture(t, 10)
	out, err := db.QueryWithParams(context.Background(), mixedCTEQuery, QueryParams{"lsn": snapshot.LSN, "t": "local"})
	if out != nil || !errors.Is(err, ErrCypherMultiPathWorkBudget) || AsSQLError(err).SQLState != "54000" {
		t.Fatalf("expected one fail-closed statement budget, got %#v %v", out, err)
	}
}

func BenchmarkSQLGraphParityMixedSnapshot(b *testing.B) {
	requireGraphSubqueryLexer(b)
	db, snapshot := seedGraphParityFixture(b, 10000)
	params := QueryParams{"lsn": snapshot.LSN, "t": "local"}
	b.ReportAllocs()
	for b.Loop() {
		result, err := db.QueryWithParams(context.Background(), mixedCTEQuery, params)
		if err != nil || result.Total != 3 {
			b.Fatalf("%#v %v", result, err)
		}
	}
}

func TestSQLGraphParityProjectionAndSubqueries(t *testing.T) {
	requireGraphSubqueryLexer(t)
	db, snapshot := seedGraphParityFixture(t, 10000)
	ctx := context.Background()
	params := QueryParams{"lsn": snapshot.LSN}
	for _, tc := range []struct {
		name, sql string
		want      []interface{}
	}{
		{"grouped SQL graph table", "SELECT m.id AS value FROM GRAPH_TABLE(docs MATCH (a {id:'a'})-[:STAGE5_LINK*1..2]->(m), (a)) WHERE m.tenant = 'local' ORDER BY value", []interface{}{"b", "d"}},
		{"grouped SQL join", "SELECT m.id AS value FROM docs d AS OF LSN $lsn JOIN MATCH (d)-[:STAGE5_LINK*1..2]->(m), (d) WHERE d.pk = 'a' AND m.tenant = 'local' ORDER BY value", []interface{}{"b", "d"}},
		{"optional SQL join", "SELECT m.id AS value FROM docs d AS OF LSN $lsn OPTIONAL MATCH (d)-[:STAGE5_LINK*1..2]->(m {id:'missing'}), (d) WHERE d.pk = 'a'", []interface{}{nil}},
		{"single SQL join in a mixed query", "SELECT m.id AS value FROM docs d AS OF LSN $lsn JOIN MATCH (d)-[:STAGE5_LINK]->(m) WHERE d.pk = 'a' AND EXISTS { MATCH (m)-[:STAGE5_LINK]->(tail) }", []interface{}{"b"}},
		{"optional SQL join cannot rebind a null", "SELECT COUNT { MATCH (m) } AS value FROM docs d AS OF LSN $lsn OPTIONAL MATCH (d)-[:STAGE5_LINK]->(m {id:'missing'}), (d) WHERE d.pk = 'a'", []interface{}{int64(0)}},
		{"optional SQL ON filter preserves null binding", "SELECT COUNT { MATCH (m) } AS value FROM docs d AS OF LSN $lsn OPTIONAL MATCH (d)-[:STAGE5_LINK]->(m), (d) ON m.id = 'missing' WHERE d.pk = 'a'", []interface{}{int64(0)}},
		{"optional SQL ordering", "SELECT m.id AS value FROM docs d AS OF LSN $lsn OPTIONAL MATCH (d)-[:STAGE5_LINK]->(m), (d) WHERE d.pk IN ('a','d') ORDER BY value", []interface{}{"b", "c", nil}},
		{"native exists", "MATCH (d {id:'a'}) RETURN EXISTS { MATCH (d)-[:STAGE5_LINK*1..2]->(m) WHERE m.id = 'd' } AS value", []interface{}{true}},
		{"native count optional", "MATCH (d {id:'d'}) RETURN COUNT { OPTIONAL MATCH (d)-[:STAGE5_LINK*1..2]->(m) } AS value", []interface{}{int64(1)}},
		{"native correlated CALL", "MATCH (d {id:'a'}) CALL { MATCH (d)-[:STAGE5_LINK*1..2]->(m) WHERE m.tenant = d.tenant RETURN m.id AS target } RETURN target AS value ORDER BY value", []interface{}{"b", "d"}},
		{"SQL correlated CALL", "SELECT r.target AS value FROM docs d AS OF LSN $lsn JOIN CALL { MATCH (d)-[:STAGE5_LINK*1..2]->(m) WHERE m.tenant = d.tenant RETURN m.id AS target } r ON true WHERE d.pk = 'a' ORDER BY value", []interface{}{"b", "d"}},
		{"graph union", "SELECT r.target AS value FROM CALL { MATCH (a {id:'b'}) RETURN a.id AS target UNION MATCH (a {id:'b'}) RETURN a.id AS target UNION ALL MATCH (a {id:'d'}) RETURN a.id AS target } r ORDER BY value", []interface{}{"b", "d"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			result, err := db.QueryWithParams(ctx, tc.sql, params)
			if err != nil {
				t.Fatal(err)
			}
			var got []interface{}
			for _, row := range result.Results {
				got = append(got, row.Metadata["value"])
			}
			if !reflect.DeepEqual(got, tc.want) {
				t.Fatalf("got %#v, want %#v", got, tc.want)
			}
		})
	}
}

func TestSQLGraphParityExplainSnapshot(t *testing.T) {
	requireGraphSubqueryLexer(t)
	db, snapshot := seedGraphParityFixture(t, 10000)
	for _, analyze := range []string{"", "ANALYZE "} {
		for _, query := range []string{mixedCTEQuery, mixedExistsQuery} {
			result, err := db.QueryWithParams(context.Background(), "EXPLAIN "+analyze+query, QueryParams{"lsn": snapshot.LSN, "ts": snapshot.Timestamp, "t": "local"})
			if err != nil {
				t.Fatal(err)
			}
			plan := result.Results[0].Metadata[SQLExplainColumn].(SQLExplainPlan)
			if plan.Strategy != "mixed_graph_read" || plan.SnapshotLSN != snapshot.LSN || len(plan.Stages) != 2 {
				t.Fatalf("plan: %+v", plan)
			}
			if analyze != "" && (plan.GraphExpansions == 0 || plan.ActualRows == 0 || len(plan.Stages[1].Children) == 0) {
				t.Fatalf("analyzed plan: %+v", plan)
			}
		}
	}
}

func TestSQLGraphParityCrossCollectionWrites(t *testing.T) {
	db, _ := seedGraphParityFixture(t, 10000)
	ctx := context.Background()
	path := db.config.StoragePath
	mustExecSQL(t, db, "CREATE GRAPH TABLE other_docs (id TEXT PRIMARY KEY, tenant TEXT)")
	mustExecSQL(t, db, "INSERT INTO other_docs (id,tenant) VALUES ('other','before')")
	match := "MATCH (a {id:'a'}), (b {id:'other'})"
	if _, err := db.Query(ctx, match+" SET a.tenant = 'partial', b.id = 'immutable'"); err == nil {
		t.Fatal("expected invalid identity write")
	}
	out, err := db.Query(ctx, "SELECT tenant FROM docs WHERE id = 'a'")
	if err != nil || out.Total != 1 || out.Results[0].Metadata["tenant"] != "local" {
		t.Fatalf("failed mixed write escaped rollback: %#v %v", out, err)
	}
	epoch, err := db.BeginEpochTx(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer rollbackTestEpoch(t, ctx, epoch)
	txCtx := epoch.Context(ctx)
	merge := match + " MERGE (b)-[r:STAGE5_LINK]->(a) ON CREATE SET a.tenant = 'left', b.tenant = 'right', r.note = 'cross'"
	if _, err := db.Query(txCtx, merge); err != nil {
		t.Fatal(err)
	}
	read := "MATCH (a {id:'a'})<-[r:STAGE5_LINK]-(b {id:'other'}), (a) RETURN a.tenant AS leftTenant, b.tenant AS rightTenant, r.note AS note"
	check := func(ctx context.Context) {
		t.Helper()
		out, err := db.Query(ctx, read)
		want := map[string]interface{}{"leftTenant": "left", "rightTenant": "right", "note": "cross"}
		if err != nil || out.Total != 1 || !reflect.DeepEqual(out.Results[0].Metadata, want) {
			t.Fatalf("cross-owner result: %#v %v", out, err)
		}
	}
	check(txCtx)
	if err := epoch.Commit(ctx); err != nil {
		t.Fatal(err)
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	db, err = Open(WithStoragePath(path), WithCypherMultiPathMatch(10000))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	check(ctx)
}

func TestSQLGraphParityShardedWriteReopen(t *testing.T) {
	ctx := context.Background()
	path := filepath.Join(t.TempDir(), "sharded.parity.libravdb")
	db, err := Open(WithStoragePath(path), WithCypherMultiPathMatch(10000))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = db.Close() }()
	graph, err := NewGraph(GraphConfig{})
	if err != nil {
		t.Fatal(err)
	}
	col, err := db.CreateCollection(ctx, "sharded_graph", WithFlat(), WithDimension(1), WithGraph(graph), WithSharding(true))
	if err != nil {
		t.Fatal(err)
	}
	for _, id := range []string{"a", "b"} {
		if err := col.Insert(ctx, id, []float32{1}, nil); err != nil {
			t.Fatal(err)
		}
	}
	mustExecSQL(t, db, "CREATE EDGE TYPE STAGE5_SHARD_LINK")
	mustExecSQL(t, db, "MATCH (a {id:'a'}), (b {id:'b'}) MERGE (a)-[r:STAGE5_SHARD_LINK]->(z {id:'new'}) ON CREATE SET b.mark = 'seen', r.note = 'persisted'")
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	db, err = Open(WithStoragePath(path), WithCypherMultiPathMatch(10000))
	if err != nil {
		t.Fatal(err)
	}
	out, err := db.Query(ctx, "MATCH (a {id:'a'})-[r:STAGE5_SHARD_LINK]->(z {id:'new'}), (b {id:'b'}) RETURN b.mark AS mark, r.note AS note")
	if err != nil || out.Total != 1 || out.Results[0].Metadata["mark"] != "seen" || out.Results[0].Metadata["note"] != "persisted" {
		t.Fatalf("sharded write recovery: %#v %v", out, err)
	}
}

func TestSQLGraphParityNativeTemporalAndSnapshotMismatch(t *testing.T) {
	requireGraphSubqueryLexer(t)
	db, snapshot := seedGraphParityFixture(t, 10000)
	ctx := context.Background()
	mustExecSQL(t, db, "UPDATE docs SET kind = 'changed' WHERE pk = 'b'")
	query := "MATCH (a {id:'a'})-[:STAGE5_LINK]->(b), (a) AS OF LSN $lsn WHERE b.id = 'b' RETURN b.kind AS value"
	rows, err := db.QueryWithParams(ctx, query, QueryParams{"lsn": snapshot.LSN})
	if err != nil || rows.Total != 1 || rows.Results[0].Metadata["value"] != "invoice" {
		t.Fatalf("historical native MATCH: %#v %v", rows, err)
	}
	latest, err := db.LatestCommitLSN(ctx)
	if err != nil {
		t.Fatal(err)
	}
	query = "WITH prior AS (SELECT id FROM docs AS OF LSN $lsn), later AS (SELECT id FROM docs AS OF LSN $later) SELECT p.id FROM prior p WHERE EXISTS { MATCH (x {id:p.id}) }"
	rows, err = db.QueryWithParams(ctx, query, QueryParams{"lsn": snapshot.LSN, "later": latest})
	if rows != nil || !errors.Is(err, ErrEpochSnapshotMismatch) || AsSQLError(err).SQLState != "22023" {
		t.Fatalf("independent snapshots should fail closed: %#v %v", rows, err)
	}
}

func TestSQLGraphParityWritePropertiesAndCreate(t *testing.T) {
	requireGraphSubqueryLexer(t)
	db, _ := seedGraphParityFixture(t, 10000)
	ctx := context.Background()
	path := db.config.StoragePath
	query := `UNWIND ['x','y'] AS key
 WITH key, count(*) AS size
 CREATE (n:docs {id:key, pk:key, tenant:'local', kind:'draft', vec:[1,0]})
 SET n += {mark:'stage'}, n.count = size
 SET n.mark = n.mark + '-saved'
 REMOVE n.kind
 RETURN n.id AS id ORDER BY id`
	rows, err := db.Query(ctx, query)
	if err != nil || rows.Total != 2 || rows.Results[0].Metadata["id"] != "x" || rows.Results[1].Metadata["id"] != "y" {
		t.Fatalf("UNWIND/aggregation/CREATE/SET: %#v %v", rows, err)
	}
	mustExecSQL(t, db, "CREATE (n:docs {id:'standalone', pk:'standalone', tenant:'local'})")
	mustExecSQL(t, db, "MATCH (x {id:'x'}), (y {id:'y'}) CREATE (x)-[r:STAGE5_LINK {note:'made'}]->(y) SET r += {extra:1} REMOVE r.note")
	mustExecSQL(t, db, "MATCH (x {id:'x'}), (y {id:'y'}) SET x = {pk:'x', tenant:'new'}, y += {kind:'kept'}")
	if _, err := db.Query(ctx, "UNWIND ['new-before-conflict','x'] AS key CREATE (n:docs {id:key,pk:key})"); err == nil {
		t.Fatal("CREATE accepted an existing record identity")
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	db, err = Open(WithStoragePath(path), WithCypherMultiPathMatch(10000))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	col, err := db.GetCollection("docs")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := col.Get(ctx, "new-before-conflict"); !errors.Is(err, ErrRecordNotFound) {
		t.Fatalf("failed CREATE published the preceding row: %v", err)
	}
	x, err := col.Get(ctx, "x")
	if err != nil || x.Metadata["tenant"] != "new" || x.Metadata["pk"] != "x" || len(x.Metadata) != 2 || !reflect.DeepEqual(x.Vector, []float32{1, 0}) {
		t.Fatalf("stored replacement: %+v %v", x, err)
	}
	y, err := col.Get(ctx, "y")
	if err != nil || y.Metadata["mark"] != "stage-saved" || y.Metadata["kind"] != "kept" {
		t.Fatalf("stored map merge: %+v %v", y, err)
	}
	rows, err = db.Query(ctx, "MATCH (x {id:'x'})-[r:STAGE5_LINK]->(y {id:'y'}), (x) RETURN r.note AS note, r.extra AS extra")
	if err != nil || rows.Total != 1 {
		t.Fatalf("stored relationship: %#v %v", rows, err)
	}
	metadata := rows.Results[0].Metadata
	if extra, numeric := toFloat(metadata["extra"]); metadata["note"] != nil || !numeric || extra != 1 {
		t.Fatalf("stored relationship metadata: %#v", metadata)
	}
}

func TestSQLGraphParityHistoricalIdentityError(t *testing.T) {
	requireGraphSubqueryLexer(t)
	db, snapshot := seedGraphParityFixture(t, 10000)
	ctx := context.Background()
	mustExecSQL(t, db, "MATCH (a {id:'a'}), (b {id:'b'}) DETACH DELETE a")
	mustExecSQL(t, db, "INSERT INTO docs (id,pk,tenant,vec) VALUES ('a','a','recreated','[1,0]')")
	rows, err := db.QueryWithParams(ctx, "MATCH (a {id:'a'}), (b {id:'b'}) AS OF LSN $lsn RETURN a.id", QueryParams{"lsn": snapshot.LSN})
	if rows != nil || !errors.Is(err, ErrHistoricalGraphIdentity) || AsSQLError(err).SQLState != "55000" {
		t.Fatalf("recreated identity must fail closed: %#v %v", rows, err)
	}
}

func TestSQLGraphParityMutationBoundaries(t *testing.T) {
	requireGraphSubqueryLexer(t)
	db, snapshot := seedGraphParityFixture(t, 10000)
	ctx := context.Background()
	for _, tc := range []struct {
		name, query string
		params      QueryParams
	}{
		{"mutation in CALL", "MATCH (a) CALL { MATCH (a) SET a.kind = 'uncommitted' RETURN a } RETURN a", nil},
		{"read after CREATE", "CREATE (a:docs {id:'uncommitted',pk:'uncommitted'}) WITH a RETURN a", nil},
		{"historical SET", "MATCH (a {id:'a'}) AS OF LSN $lsn SET a.kind = 'uncommitted'", QueryParams{"lsn": snapshot.LSN}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			rows, err := db.QueryWithParams(ctx, tc.query, tc.params)
			if rows != nil || err == nil {
				t.Fatalf("expected the unsupported mutation to fail: %#v %v", rows, err)
			}
		})
	}
	rows, err := db.Query(ctx, "UNWIND [1,2] AS key CREATE (n:docs {id:toString(key),pk:toString(key)}) SET n.kind = CASE key WHEN 1 THEN 'staged' ELSE head(range(1,100000)) END")
	if rows != nil || !errors.Is(err, ErrCypherMultiPathWorkBudget) || AsSQLError(err).SQLState != "54000" {
		t.Fatalf("expected statement budget exhaustion: %#v %v", rows, err)
	}
	col, err := db.GetCollection("docs")
	if err != nil {
		t.Fatal(err)
	}
	for _, id := range []string{"uncommitted", "1", "2"} {
		if _, err := col.Get(ctx, id); !errors.Is(err, ErrRecordNotFound) {
			t.Fatalf("failed statement published %q: %v", id, err)
		}
	}
	a, err := col.Get(ctx, "a")
	if err != nil || a.Metadata["kind"] != "anchor" {
		t.Fatalf("failed statement updated a: %+v %v", a, err)
	}
}

func BenchmarkSQLGraphParityReadWriteEpoch(b *testing.B) {
	requireGraphSubqueryLexer(b)
	db, _ := seedGraphParityFixture(b, 10000)
	ctx := context.Background()
	mustExecSQL(b, db, "CREATE GRAPH TABLE other_docs (id TEXT PRIMARY KEY, tenant TEXT)")
	mustExecSQL(b, db, "INSERT INTO other_docs (id,tenant) VALUES ('other','before')")
	write := "MATCH (a {id:'a'}), (b {id:'other'}) MERGE (b)-[r:STAGE5_LINK]->(a) SET b.tenant = a.tenant"
	for b.Loop() {
		epoch, err := db.BeginEpochTx(ctx)
		if err != nil {
			b.Fatal(err)
		}
		// Pin both the CTE's vector read and traversal to the write epoch's
		// starting snapshot. The writes run through the same epoch.
		rows, err := epoch.Query(ctx, mixedCTEQuery, QueryParams{"lsn": epoch.SnapshotLSN(), "t": "local"})
		if err != nil || rows.Total == 0 {
			_ = epoch.Rollback(ctx)
			b.Fatalf("mixed read: %#v %v", rows, err)
		}
		if _, err := epoch.Query(ctx, write, nil); err != nil {
			_ = epoch.Rollback(ctx)
			b.Fatal(err)
		}
		if err := epoch.Commit(ctx); err != nil {
			b.Fatal(err)
		}
	}
}

func TestSQLGraphParityMixedSQLNulls(t *testing.T) {
	requireGraphSubqueryLexer(t)
	db, snapshot := seedGraphParityFixture(t, 10000)
	query := `SELECT NULL OR FALSE AS unknown_or, NULL AND FALSE AS false_and,
		NOT (d.pk IN ('unmatched',NULL)) AS unknown_membership,
		(5 BETWEEN NULL AND 4) AS false_between,
		CASE NULL WHEN NULL THEN 'wrong' ELSE COALESCE(NULL,d.pk) END AS scalar
	FROM docs d AS OF LSN $lsn
	WHERE d.pk = 'a' AND EXISTS { MATCH (d)-[:STAGE5_LINK]->(m) }`
	rows, err := db.QueryWithParams(context.Background(), query, QueryParams{"lsn": snapshot.LSN})
	want := map[string]interface{}{"unknown_or": nil, "false_and": false, "unknown_membership": nil, "false_between": false, "scalar": "a"}
	if err != nil || rows.Total != 1 {
		t.Fatalf("mixed SQL null projection: %#v %v", rows, err)
	}
	if got := rows.Results[0].Metadata; !reflect.DeepEqual(got, want) {
		t.Fatalf("mixed SQL null projection: got %#v, want %#v", got, want)
	}
}
