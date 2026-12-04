package libravdb

import (
	"context"
	"reflect"
	"strings"
	"testing"

	"github.com/xDarkicex/libravdb/internal/graph"
)

func TestGraphitiOptionalMatchAndVertexProperties(t *testing.T) {
	ctx := context.Background()
	db, err := Open(WithStoragePath(":memory:graphiti_optional"), WithMetrics(false))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	g, err := NewGraph(GraphConfig{})
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	col, err := db.CreateCollection(ctx, "people", WithMetadataOnly(), WithGraph(g), WithMetadataSchema(MetadataSchema{
		"uuid": StringField,
	}))
	if err != nil {
		t.Fatal(err)
	}
	for _, person := range []string{"alice", "bob", "carol"} {
		if err := col.Insert(ctx, person, nil, map[string]interface{}{"uuid": person}); err != nil {
			t.Fatal(err)
		}
	}
	if !graph.RegisterEdgeKind("GRAPHITI_KNOWS", 221) {
		t.Fatal("edge kind registration failed")
	}
	alice, err := db.GetNodeID(ctx, "people", "alice")
	if err != nil {
		t.Fatal(err)
	}
	bob, err := db.GetNodeID(ctx, "people", "bob")
	if err != nil {
		t.Fatal(err)
	}
	txn := g.BeginTxn()
	if err := g.AddEdge(txn, alice, bob, 1, 221); err != nil {
		t.Fatal(err)
	}
	if err := txn.Commit(ctx); err != nil {
		t.Fatal(err)
	}

	rows, err := db.Query(ctx, `
		SELECT source_id, target_id
		FROM people AS p
		OPTIONAL MATCH (p)-[r:GRAPHITI_KNOWS]->(target:Person {uuid: 'bob'})
		ORDER BY source_id`)
	if err != nil {
		t.Fatalf("OPTIONAL MATCH: %v", err)
	}
	if rows.Total != 3 {
		t.Fatalf("OPTIONAL MATCH rows=%d, want 3: %#v", rows.Total, rows.Results)
	}
	if rows.Results[0].Metadata["source_id"] != "alice" || rows.Results[0].Metadata["target_id"] != "bob" {
		t.Fatalf("alice optional row=%#v", rows.Results[0].Metadata)
	}
	for _, row := range rows.Results[1:] {
		if row.Metadata["target_id"] != nil {
			t.Fatalf("unmatched optional row has target: %#v", row.Metadata)
		}
	}
}

func TestGraphitiMergeAtomicNodesEdgesAndLabels(t *testing.T) {
	ctx := context.Background()
	db, err := Open(WithStoragePath(":memory:graphiti_merge"), WithMetrics(false))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	g, err := NewGraph(GraphConfig{})
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	col, err := db.CreateCollection(ctx, "people", WithMetadataOnly(), WithGraph(g), WithMetadataSchema(MetadataSchema{
		"uuid": StringField,
		"name": StringField,
	}))
	if err != nil {
		t.Fatal(err)
	}
	if !graph.RegisterEdgeKind("GRAPHITI_MERGE_KNOWS", 222) {
		t.Fatal("edge kind registration failed")
	}
	merge := `MERGE (a:Person {uuid: $a})-[r:GRAPHITI_MERGE_KNOWS {weight: $w}]->(b:Person {uuid: $b})
ON CREATE SET a.name = $an, b.name = $bn
ON MATCH SET a.name = $an
`
	if _, err := db.QueryWithParams(ctx, merge, QueryParams{
		"a": "alice", "b": "bob", "w": 0.75, "an": "Alice", "bn": "Bob",
	}); err != nil {
		t.Fatalf("MERGE create: %v", err)
	}
	if count, err := col.Count(ctx); err != nil || count != 2 {
		t.Fatalf("MERGE created count=%d err=%v, want 2", count, err)
	}
	rows, err := db.Query(ctx, "SELECT source_id, target_id, edge_type, edge_weight FROM people p JOIN MATCH (p)-[r:GRAPHITI_MERGE_KNOWS]->(target:Person {uuid: 'bob'})")
	if err != nil {
		t.Fatalf("MERGE graph read: %v", err)
	}
	if rows.Total != 1 {
		t.Fatalf("MERGE graph rows=%d: %#v", rows.Total, rows.Results)
	}
	if rows.Results[0].Metadata["source_id"] != "alice" || rows.Results[0].Metadata["target_id"] != "bob" {
		t.Fatalf("MERGE endpoints=%#v", rows.Results[0].Metadata)
	}
	if rows.Results[0].Metadata["edge_type"] != "GRAPHITI_MERGE_KNOWS" || rows.Results[0].Metadata["edge_weight"] != float32(0.75) {
		t.Fatalf("MERGE edge projection=%#v", rows.Results[0].Metadata)
	}
	if _, err := db.QueryWithParams(ctx, merge, QueryParams{
		"a": "alice", "b": "bob", "w": 0.75, "an": "Alice 2", "bn": "Bob 2",
	}); err != nil {
		t.Fatalf("MERGE match: %v", err)
	}
	if count, err := col.Count(ctx); err != nil || count != 2 {
		t.Fatalf("MERGE match count=%d err=%v, want 2", count, err)
	}
	rows, err = db.Query(ctx, "SELECT source_id, target_id FROM people p JOIN MATCH (p)-[:GRAPHITI_MERGE_KNOWS]->(target:Person {uuid: 'bob'})")
	if err != nil || rows.Total != 1 {
		t.Fatalf("MERGE match edge rows=%d err=%v, want one relationship", rows.Total, err)
	}
	alice, err := col.Get(ctx, "alice")
	if err != nil || alice.Metadata["name"] != "Alice 2" {
		t.Fatalf("MERGE ON MATCH metadata=%#v err=%v", alice.Metadata, err)
	}
	if _, err := db.QueryWithParams(ctx, `MERGE (c:Person {uuid: $c}) ON CREATE SET c.name = $cn`, QueryParams{
		"c": "carol", "cn": "Carol",
	}); err != nil {
		t.Fatalf("node-only MERGE: %v", err)
	}
	if count, err := col.Count(ctx); err != nil || count != 3 {
		t.Fatalf("node-only MERGE count=%d err=%v, want 3", count, err)
	}
}

func TestGraphitiPathVariableProjection(t *testing.T) {
	ctx := context.Background()
	db, err := Open(WithStoragePath(":memory:graphiti_path"), WithMetrics(false))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	g, err := NewGraph(GraphConfig{})
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	col, err := db.CreateCollection(ctx, "people", WithMetadataOnly(), WithGraph(g), WithMetadataSchema(MetadataSchema{
		"uuid": StringField,
	}))
	if err != nil {
		t.Fatal(err)
	}
	for _, person := range []string{"alice", "bob", "carol"} {
		if err := col.Insert(ctx, person, nil, map[string]interface{}{"uuid": person}); err != nil {
			t.Fatal(err)
		}
	}
	if !graph.RegisterEdgeKind("GRAPHITI_PATH", 223) {
		t.Fatal("edge kind registration failed")
	}
	alice, err := db.GetNodeID(ctx, "people", "alice")
	if err != nil {
		t.Fatal(err)
	}
	bob, err := db.GetNodeID(ctx, "people", "bob")
	if err != nil {
		t.Fatal(err)
	}
	carol, err := db.GetNodeID(ctx, "people", "carol")
	if err != nil {
		t.Fatal(err)
	}
	txn := g.BeginTxn()
	if err := g.AddEdge(txn, alice, bob, 0.5, 223); err != nil {
		t.Fatal(err)
	}
	if err := g.AddEdge(txn, bob, carol, 0.75, 223); err != nil {
		t.Fatal(err)
	}
	if err := txn.Commit(ctx); err != nil {
		t.Fatal(err)
	}

	rows, err := db.Query(ctx, `
		SELECT p
		FROM people AS src
		JOIN MATCH p = (src)-[:GRAPHITI_PATH]->(mid)-[:GRAPHITI_PATH]->(target)
		WHERE src.id = 'alice'`)
	if err != nil {
		t.Fatalf("path projection: %v", err)
	}
	if rows.Total != 1 || len(rows.Results) != 1 {
		t.Fatalf("path rows=%d results=%d: %#v", rows.Total, len(rows.Results), rows.Results)
	}
	path, ok := rows.Results[0].Metadata["p"].(GraphPath)
	if !ok {
		t.Fatalf("path type=%T value=%#v", rows.Results[0].Metadata["p"], rows.Results[0].Metadata["p"])
	}
	if got, want := path.Nodes, []string{"alice", "bob", "carol"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("path nodes=%v, want %v", got, want)
	}
	if got, want := path.EdgeTypes, []string{"GRAPHITI_PATH", "GRAPHITI_PATH"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("path edge types=%v, want %v", got, want)
	}
	if got, want := path.EdgeWeights, []float32{0.5, 0.75}; !reflect.DeepEqual(got, want) {
		t.Fatalf("path edge weights=%v, want %v", got, want)
	}
}

func TestGraphitiNativeCypherShortestLabelsAndAnonymousProperties(t *testing.T) {
	ctx := context.Background()
	db, err := Open(WithStoragePath(":memory:graphiti_native_cypher"), WithMetrics(false))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	g, err := NewGraph(GraphConfig{})
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	col, err := db.CreateCollection(ctx, "people", WithMetadataOnly(), WithGraph(g), WithMetadataSchema(MetadataSchema{
		"uuid": StringField,
	}))
	if err != nil {
		t.Fatal(err)
	}
	for _, person := range []string{"alice", "bob", "carol"} {
		if err := col.Insert(ctx, person, nil, map[string]interface{}{"uuid": person}); err != nil {
			t.Fatal(err)
		}
	}
	for _, item := range []struct {
		id    string
		label string
	}{
		{"alice", "Person"}, {"alice", "Active"},
		{"bob", "Person"}, {"carol", "Person"},
	} {
		node, err := db.GetNodeID(ctx, "people", item.id)
		if err != nil {
			t.Fatal(err)
		}
		g.RegisterVertexLabel(node, item.label)
	}
	alice, _ := db.GetNodeID(ctx, "people", "alice")
	bob, _ := db.GetNodeID(ctx, "people", "bob")
	carol, _ := db.GetNodeID(ctx, "people", "carol")
	txn := g.BeginTxn()
	if err := g.AddEdge(txn, alice, bob, 0.75, 0); err != nil {
		t.Fatal(err)
	}
	if err := g.AddEdge(txn, alice, carol, 0.25, 0); err != nil {
		t.Fatal(err)
	}
	if err := g.AddEdge(txn, bob, carol, 0.75, 0); err != nil {
		t.Fatal(err)
	}
	if err := txn.Commit(ctx); err != nil {
		t.Fatal(err)
	}
	baseLSN, err := db.LatestCommitLSN(ctx)
	if err != nil {
		t.Fatalf("base graph LSN: %v", err)
	}

	cypherSQL := `MATCH (a:Person:Active)-{weight > 0.5}->(b:Person)
RETURN a.id AS source_id, b.id AS target_id`
	rows, err := db.Query(ctx, cypherSQL)
	if err != nil {
		t.Fatalf("native MATCH RETURN: %v", err)
	}
	if rows.Total != 1 || rows.Results[0].Metadata["source_id"] != "alice" || rows.Results[0].Metadata["target_id"] != "bob" {
		t.Fatalf("native MATCH rows=%d, want alice -> bob", rows.Total)
	}

	rows, err = db.Query(ctx, `MATCH shortestPath((a)-[*1..3]->(b))
RETURN a.id AS source_id, b.id AS target_id`)
	if err != nil {
		t.Fatalf("shortestPath: %v", err)
	}
	if rows.Total != 3 {
		t.Fatalf("shortestPath rows=%d, want 3 unique source/terminal pairs: %#v", rows.Total, rows.Results)
	}
	rows, err = db.Query(ctx, `MATCH p = shortestPath((a)-[*1..3]->(b))
RETURN p`)
	if err != nil {
		t.Fatalf("shortestPath path alias: %v", err)
	}
	if rows.Total != 3 {
		t.Fatalf("shortestPath path alias rows=%d, want 3: %#v", rows.Total, rows.Results)
	}
	if _, ok := rows.Results[0].Metadata["p"].(GraphPath); !ok {
		t.Fatalf("shortestPath path alias value=%#v", rows.Results[0].Metadata["p"])
	}
	rows, err = db.Query(ctx, `MATCH (a)
RETURN shortestPath((a)-[*1..3]->(b)) AS path`)
	if err != nil {
		t.Fatalf("shortestPath expression: %v", err)
	}
	if rows.Total != 3 {
		t.Fatalf("shortestPath expression rows=%d, want 3: %#v", rows.Total, rows.Results)
	}
	if paths, ok := rows.Results[0].Metadata["path"].([]interface{}); !ok || len(paths) == 0 {
		t.Fatalf("shortestPath expression value=%#v", rows.Results[0].Metadata["path"])
	}

	if !graph.RegisterEdgeKind("GRAPHITI_COMP", 224) {
		t.Fatal("pattern-comprehension edge kind registration failed")
	}
	txn = g.BeginTxn()
	if err := g.AddEdge(txn, alice, bob, 1, 224); err != nil {
		t.Fatal(err)
	}
	if err := g.AddEdge(txn, bob, carol, 1, 224); err != nil {
		t.Fatal(err)
	}
	if err := txn.Commit(ctx); err != nil {
		t.Fatal(err)
	}
	rows, err = db.Query(ctx, `MATCH (a) RETURN [(a)-[:GRAPHITI_COMP]->(b) | b.id] AS friends`)
	if err != nil {
		t.Fatalf("pattern comprehension: %v", err)
	}
	if rows.Total != 3 {
		t.Fatalf("pattern comprehension rows=%d, want 3", rows.Total)
	}
	if friends, ok := rows.Results[0].Metadata["friends"].([]interface{}); !ok || len(friends) != 1 || friends[0] != "bob" {
		t.Fatalf("alice friends=%#v", rows.Results[0].Metadata["friends"])
	}
	if err := col.Insert(ctx, "dave", nil, map[string]interface{}{"uuid": "dave"}); err != nil {
		t.Fatalf("insert post-snapshot vertex: %v", err)
	}
	dave, err := db.GetNodeID(ctx, "people", "dave")
	if err != nil {
		t.Fatalf("resolve post-snapshot vertex: %v", err)
	}
	g.RegisterVertexLabel(dave, "Person")
	txn = g.BeginTxn()
	if err := g.AddEdge(txn, alice, dave, 0.95, 0); err != nil {
		t.Fatalf("add post-snapshot edge: %v", err)
	}
	if err := txn.Commit(ctx); err != nil {
		t.Fatalf("commit post-snapshot edge: %v", err)
	}
	historical, err := db.QueryAtLSN(ctx, baseLSN, cypherSQL, nil, nil)
	if err != nil {
		t.Fatalf("historical native MATCH: %v", err)
	}
	if historical.Total != 1 || historical.Results[0].Metadata["target_id"] != "bob" {
		t.Fatalf("historical MATCH = %#v, want only alice -> bob", historical.Results)
	}
	historicalPaths, err := db.QueryAtLSN(ctx, baseLSN, `MATCH p = shortestPath((a)-[*1..3]->(b))
RETURN a.id AS source_id, b.id AS target_id, p`, nil, nil)
	if err != nil {
		t.Fatalf("historical native shortestPath: %v", err)
	}
	if historicalPaths.Total != 3 {
		t.Fatalf("historical shortestPath rows=%d, want 3", historicalPaths.Total)
	}
	assertHistoricalAliceToCarolPath(t, historicalPaths.Results)
}

func assertHistoricalAliceToCarolPath(t *testing.T, rows []*SearchResult) {
	t.Helper()
	wantWeights := map[string]float32{
		"alice->bob":   0.75,
		"alice->carol": 0.25,
		"bob->carol":   0.75,
	}
	seen := make(map[string]bool, len(wantWeights))
	for _, row := range rows {
		gp, ok := row.Metadata["p"].(GraphPath)
		if !ok {
			t.Fatalf("historical shortestPath p=%T (%#v), want GraphPath", row.Metadata["p"], row.Metadata["p"])
		}
		if len(gp.Nodes) != 2 || len(gp.EdgeTypes) != 1 || len(gp.EdgeWeights) != 1 {
			t.Fatalf("unexpected historical GraphPath shape: %+v", gp)
		}
		key := gp.Nodes[0] + "->" + gp.Nodes[1]
		wantWeight, ok := wantWeights[key]
		if !ok {
			t.Fatalf("unexpected historical path %q (post-snapshot vertex leaked?): %+v", key, gp)
		}
		if gp.EdgeWeights[0] != wantWeight {
			t.Fatalf("historical path %q weight=%v, want %v", key, gp.EdgeWeights[0], wantWeight)
		}
		seen[key] = true
	}
	if len(seen) != len(wantWeights) {
		t.Fatalf("historical shortestPath seen=%v, want all of %v", seen, wantWeights)
	}
}

func TestGraphitiSQLGraphTableInsertAndImplicitCypherVectorProjection(t *testing.T) {
	ctx := context.Background()
	path := t.TempDir() + "/graphiti-graph-table.libravdb"

	db, err := Open(WithStoragePath(path), WithMetrics(false))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	if _, err := db.Query(ctx, "CREATE GRAPH TABLE entities (uuid STRING PRIMARY KEY, name STRING, name_embedding VECTOR(4))"); err != nil {
		t.Fatalf("CREATE GRAPH TABLE: %v", err)
	}
	insert := func(id, name string, vector []float32) {
		t.Helper()
		if _, err := db.QueryWithParams(ctx,
			"INSERT INTO entities (uuid, name, name_embedding) VALUES ($1, $2, $3)",
			QueryParams{"1": id, "2": name, "3": vector}); err != nil {
			t.Fatalf("INSERT %s: %v", id, err)
		}
	}
	insert("alice", "Alice", []float32{1, 0, 0, 0})
	insert("bob", "Bob", []float32{0, 1, 0, 0})

	match, err := db.Query(ctx, "MATCH (n:Entity {uuid: 'alice'}) RETURN n.uuid AS uuid, n.name AS name")
	if err != nil {
		t.Fatalf("implicit MATCH after INSERT: %v", err)
	}
	if match.Total != 1 || match.Results[0].Metadata["uuid"] != "alice" || match.Results[0].Metadata["name"] != "Alice" {
		t.Fatalf("implicit MATCH after INSERT = %#v, want alice/Alice", match.Results)
	}

	scored, err := db.Query(ctx, "MATCH (n:Entity {uuid: 'alice'}) WITH n, array_cosine_similarity(n.name_embedding, [1.0, 0.0, 0.0, 0.0]) AS score RETURN n.uuid AS uuid, score")
	if err != nil {
		t.Fatalf("array_cosine_similarity after INSERT: %v", err)
	}
	if scored.Total != 1 || scored.Results[0].Metadata["uuid"] != "alice" {
		t.Fatalf("scored MATCH = %#v, want one alice row", scored.Results)
	}
	score, ok := toFloat(scored.Results[0].Metadata["score"])
	if !ok || score < 0.99 {
		t.Fatalf("score=%#v, want cosine similarity near 1", scored.Results[0].Metadata["score"])
	}

	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	db, err = Open(WithStoragePath(path), WithMetrics(false))
	if err != nil {
		t.Fatalf("reopen: %v", err)
	}
	defer db.Close()
	reopened, err := db.Query(ctx, "MATCH (n:Entity {uuid: 'alice'}) WITH n, array_cosine_similarity(n.name_embedding, [1.0, 0.0, 0.0, 0.0]) AS score RETURN n.uuid AS uuid, score")
	if err != nil {
		t.Fatalf("MATCH after reopen: %v", err)
	}
	if reopened.Total != 1 {
		t.Fatalf("MATCH after reopen rows=%d, want 1: %#v", reopened.Total, reopened.Results)
	}
	if score, ok := toFloat(reopened.Results[0].Metadata["score"]); !ok || score < 0.99 {
		t.Fatalf("reopened score=%#v, want cosine similarity near 1", reopened.Results[0].Metadata["score"])
	}
}

func TestGraphitiSQLGraphTableNativeCypherLabelsAndAnonymousWeight(t *testing.T) {
	ctx := context.Background()
	db, err := Open(WithStoragePath(":memory:graphiti_graph_table_labels"), WithMetrics(false))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	if _, err := db.Query(ctx, "CREATE GRAPH TABLE entities (id TEXT PRIMARY KEY, uuid TEXT, name TEXT)"); err != nil {
		t.Fatalf("CREATE GRAPH TABLE: %v", err)
	}
	edgeType := "GRAPHITI_GRAPH_TABLE_LABELS"
	if !graph.RegisterEdgeKind(edgeType, 230) {
		t.Fatal("edge kind registration failed")
	}
	merge := "MERGE (a:Person {uuid: $1})-[r:" + edgeType + " {weight: $3}]->(b:Person {uuid: $2}) ON CREATE SET a.name = $4, b.name = $5 ON MATCH SET a.name = $4"
	for _, values := range []QueryParams{
		{"1": "alice", "2": "bob", "3": 0.75, "4": "Alice", "5": "Bob"},
		{"1": "bob", "2": "carol", "3": 0.5, "4": "Bob 2", "5": "Carol"},
	} {
		if _, err := db.QueryWithParams(ctx, merge, values); err != nil {
			t.Fatalf("MERGE: %v", err)
		}
	}
	if _, err := db.QueryWithParams(ctx, `MERGE (d:Person {uuid: $1}) ON CREATE SET d.name = $2`, QueryParams{"1": "dave", "2": "Dave"}); err != nil {
		t.Fatalf("node MERGE: %v", err)
	}
	if _, err := db.Query(ctx, "CREATE GRAPH TABLE fallback_entities (id TEXT PRIMARY KEY, uuid TEXT, name TEXT)"); err != nil {
		t.Fatalf("CREATE fallback GRAPH TABLE: %v", err)
	}
	col, err := db.GetCollection("entities")
	if err != nil {
		t.Fatal(err)
	}
	for _, id := range []string{"alice", "bob", "carol", "dave"} {
		node, nodeErr := db.GetNodeID(ctx, "entities", id)
		if nodeErr != nil {
			t.Fatal(nodeErr)
		}
		col.GetGraph().RegisterVertexLabel(node, "Person")
		if id == "alice" {
			col.GetGraph().RegisterVertexLabel(node, "Active")
		}
	}
	query := `MATCH (a:Person:Active)-{weight > 0.5}->(b:Person)
RETURN a.id AS source_id, b.id AS target_id`
	rows, err := db.Query(ctx, query)
	if err != nil {
		t.Fatal(err)
	}
	if rows.Total != 1 || rows.Results[0].Metadata["source_id"] != "alice" || rows.Results[0].Metadata["target_id"] != "bob" {
		t.Fatalf("rows=%#v, want alice -> bob", rows)
	}
}

func TestGraphitiMergeWritesDeclaredVectorColumn(t *testing.T) {
	ctx := context.Background()
	db, err := Open(WithStoragePath(":memory:graphiti_merge_vector"), WithMetrics(false))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	if _, err := db.Query(ctx, `CREATE GRAPH TABLE entities (
		uuid STRING PRIMARY KEY,
		name STRING,
		attributes JSONB,
		name_embedding VECTOR(4)
	)`); err != nil {
		t.Fatalf("CREATE GRAPH TABLE: %v", err)
	}

	vector := []float32{1, 0, 0, 0}
	if _, err := db.QueryWithParams(ctx,
		`MERGE (n:Entity {uuid: $uuid})
		 SET n.name = $name,
		     n.name_embedding = $embedding,
		     n.attributes = $attributes`,
		QueryParams{
			"uuid":       "alice",
			"name":       "Alice",
			"embedding":  vector,
			"attributes": map[string]interface{}{"team": "core"},
		}); err != nil {
		t.Fatalf("MERGE vector column: %v", err)
	}

	col, err := db.GetCollection("entities")
	if err != nil {
		t.Fatal(err)
	}
	record, err := col.Get(ctx, "alice")
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(record.Vector, vector) {
		t.Fatalf("stored vector=%v, want %v", record.Vector, vector)
	}
	if record.Metadata["name"] != "Alice" {
		t.Fatalf("stored scalar metadata=%#v", record.Metadata)
	}

	updatedVector := []float32{0, 1, 0, 0}
	if _, err := db.QueryWithParams(ctx,
		`MERGE (n:Entity {uuid: $uuid}) SET n.name_embedding = $embedding`,
		QueryParams{"uuid": "alice", "embedding": updatedVector}); err != nil {
		t.Fatalf("MERGE matched vector update: %v", err)
	}
	updated, err := col.Get(ctx, "alice")
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(updated.Vector, updatedVector) {
		t.Fatalf("updated vector=%v, want %v", updated.Vector, updatedVector)
	}

	rows, err := db.Query(ctx, `MATCH (n:Entity {uuid: 'alice'})
		WITH n RETURN n.name AS name, n.name_embedding AS embedding`)
	if err != nil {
		t.Fatalf("read merged vector: %v", err)
	}
	if rows.Total != 1 || !reflect.DeepEqual(rows.Results[0].Metadata["embedding"], updatedVector) {
		t.Fatalf("MATCH vector metadata=%#v embedding=%T %v", rows.Results[0].Metadata, rows.Results[0].Metadata["embedding"], rows.Results[0].Metadata["embedding"])
	}

	if _, err := db.QueryWithParams(ctx,
		`MERGE (n:Entity {uuid: $uuid}) SET n.name_embedding = $embedding`,
		QueryParams{"uuid": "wrong-type", "embedding": "not a vector"}); err == nil || !strings.Contains(err.Error(), "column name_embedding is VECTOR(4)") {
		t.Fatalf("vector type error=%v", err)
	}
	if _, err := db.QueryWithParams(ctx,
		`MERGE (n:Entity {uuid: $uuid}) SET n.name_embedding = $embedding`,
		QueryParams{"uuid": "wrong-dimension", "embedding": []float32{1, 2}}); err == nil || !strings.Contains(err.Error(), "received float slice of length 2") {
		t.Fatalf("vector dimension error=%v", err)
	}
}

func TestGraphitiNativeKuzuEdgeSaveAcrossGraphTables(t *testing.T) {
	ctx := context.Background()
	db, err := Open(WithStoragePath(":memory:graphiti_kuzu_edge_save"), WithMetrics(false))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	for _, query := range []string{
		"CREATE GRAPH TABLE Entity (uuid STRING PRIMARY KEY, name STRING)",
		"CREATE GRAPH TABLE Episodic (uuid STRING PRIMARY KEY, name STRING)",
		"CREATE GRAPH TABLE Community (uuid STRING PRIMARY KEY, name STRING)",
		"CREATE GRAPH TABLE Saga (uuid STRING PRIMARY KEY, name STRING)",
		"CREATE GRAPH TABLE RelatesToNode_ (uuid STRING PRIMARY KEY, fact STRING)",
		"CREATE EDGE TYPE RELATES_TO",
	} {
		if _, err := db.Query(ctx, query); err != nil {
			t.Fatalf("%s: %v", query, err)
		}
	}

	for _, id := range []string{"source", "target"} {
		if _, err := db.QueryWithParams(ctx,
			"MERGE (n:Entity {uuid: $uuid}) SET n.name = $name",
			QueryParams{"uuid": id, "name": id}); err != nil {
			t.Fatalf("seed %s: %v", id, err)
		}
	}

	const edgeSave = `MATCH (source:Entity {uuid: $source_uuid})
MATCH (target:Entity {uuid: $target_uuid})
MERGE (source)-[:RELATES_TO]->(e:RelatesToNode_ {uuid: $uuid})-[:RELATES_TO]->(target)
SET e.fact = $fact
RETURN e.uuid AS uuid`
	params := QueryParams{
		"source_uuid": "source",
		"target_uuid": "target",
		"uuid":        "edge-1",
		"fact":        "first fact",
	}
	rows, err := db.QueryWithParams(ctx, edgeSave, params)
	if err != nil {
		t.Fatalf("native Kuzu edge save: %v", err)
	}
	if rows.Total == 0 {
		t.Fatalf("native Kuzu edge save returned no rows: %#v", rows)
	}

	node, err := db.GetCollection("RelatesToNode_")
	if err != nil {
		t.Fatal(err)
	}
	record, err := node.Get(ctx, "edge-1")
	if err != nil {
		t.Fatalf("created RelatesToNode_: %v", err)
	}
	if record.Metadata["fact"] != "first fact" {
		t.Fatalf("edge node metadata=%#v, want first fact", record.Metadata)
	}

	params["fact"] = "updated fact"
	if _, err := db.QueryWithParams(ctx, edgeSave, params); err != nil {
		t.Fatalf("idempotent Kuzu edge save: %v", err)
	}
	record, err = node.Get(ctx, "edge-1")
	if err != nil {
		t.Fatal(err)
	}
	if record.Metadata["fact"] != "updated fact" {
		t.Fatalf("matched edge node metadata=%#v, want updated fact", record.Metadata)
	}

	entity, err := db.GetCollection("Entity")
	if err != nil {
		t.Fatal(err)
	}
	sourceNode, err := entity.LookupNodeID(ctx, "source")
	if err != nil {
		t.Fatal(err)
	}
	targetNode, err := entity.LookupNodeID(ctx, "target")
	if err != nil {
		t.Fatal(err)
	}
	edgeNode, err := node.LookupNodeID(ctx, "edge-1")
	if err != nil {
		t.Fatal(err)
	}
	neighbors, err := entity.GetGraph().Neighbors(sourceNode)
	if err != nil || len(neighbors) != 1 || neighbors[0].Target != edgeNode || neighbors[0].GetKind() != ResolveEdgeKind("RELATES_TO") {
		t.Fatalf("source edges=%#v err=%v, want one RELATES_TO edge node", neighbors, err)
	}
	neighbors, err = entity.GetGraph().Neighbors(edgeNode)
	if err != nil || len(neighbors) != 1 || neighbors[0].Target != targetNode || neighbors[0].GetKind() != ResolveEdgeKind("RELATES_TO") {
		t.Fatalf("edge-node edges=%#v err=%v, want one RELATES_TO target edge", neighbors, err)
	}

	// A missing prefix MATCH is a non-match, never an implicit endpoint create.
	missing := params
	missing["source_uuid"] = "missing-source"
	missing["uuid"] = "must-not-be-created"
	missingRows, err := db.QueryWithParams(ctx, edgeSave, missing)
	if err != nil {
		t.Fatalf("missing endpoint edge save: %v", err)
	}
	if missingRows.Total != 0 {
		t.Fatalf("missing endpoint returned %#v, want no rows", missingRows.Results)
	}
	if _, err := node.Get(ctx, "must-not-be-created"); err == nil {
		t.Fatal("missing MATCH endpoint caused RelatesToNode_ creation")
	}

}
