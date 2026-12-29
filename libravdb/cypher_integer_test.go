package libravdb

import "testing"

func TestCypherDeclaredIntegers(t *testing.T) {
	s := edgeSession(t)
	edgeSQL(t, s, "CREATE GRAPH TABLE items (id TEXT PRIMARY KEY, page INTEGER, code TEXT, ordinal BIGINT)")
	edgeSQL(t, s, "CREATE EDGE TYPE ITEM_LINK")
	edgeSQL(t, s, "BEGIN EPOCH TRANSACTION")
	data := []byte(`[{"id":"root","page":1,"code":"1","ordinal":0},{"id":"leaf","page":42,"code":"42","ordinal":9007199254740993},{"id":"empty","page":null,"code":"0","ordinal":-1}]`)
	if err := s.UpsertRowsJSON("items", data); err != nil {
		t.Fatal(err)
	}
	if err := s.AddOutgoingEdges("items", "root", "ITEM_LINK", "items", []string{"leaf", "empty"}); err != nil {
		t.Fatal(err)
	}
	edgeSQL(t, s, "COMMIT")
	for _, prefix := range []string{"", "a.id='root' AND "} {
		checkIntegerPredicates(t, s, prefix)
	}
}
func checkIntegerPredicates(t *testing.T, s *SQLSession, prefix string) {
	t.Helper()
	const q = "MATCH (a:items)-[:ITEM_LINK]->(b:items) WHERE "
	for predicate, want := range map[string]int{
		"b.page = 42": 1, "b.page > 9": 1, "b.page = 0": 0, "b.page = 43": 0,
		"b.code = 42": 0, "b.code = '42'": 1, "b.page = '42'": 0,
		"b.ordinal = 9007199254740993": 1, "b.ordinal = 9007199254740992": 0,
	} {
		result := edgeSQL(t, s, q+prefix+predicate+" RETURN b.id AS dst")
		if len(result.Results) != want {
			t.Errorf("%s%s got %v want %d", prefix, predicate, result.Results, want)
		}
	}
}
func TestCypherIntegerOwners(t *testing.T) {
	s := edgeSession(t)
	edgeSQL(t, s, "CREATE GRAPH TABLE lefts (id TEXT PRIMARY KEY, rank TEXT)")
	edgeSQL(t, s, "CREATE GRAPH TABLE rights (id TEXT PRIMARY KEY, rank INTEGER)")
	edgeSQL(t, s, "CREATE EDGE TYPE RANK_LINK")
	edgeSQL(t, s, "INSERT INTO lefts (id,rank) VALUES ('l','12')")
	edgeSQL(t, s, "INSERT INTO rights (id,rank) VALUES ('r',12)")
	edgeSQL(t, s, "BEGIN EPOCH TRANSACTION")
	if err := s.AddOutgoingEdges("lefts", "l", "RANK_LINK", "rights", []string{"r"}); err != nil {
		t.Fatal(err)
	}
	edgeSQL(t, s, "COMMIT")
	result := edgeSQL(t, s, "MATCH (a:lefts)-[:RANK_LINK]->(b:rights) WHERE a.rank = '12' AND b.rank = 12 RETURN b.id AS dst")
	if len(result.Results) != 1 {
		t.Fatalf("owner type lost %v", result.Results)
	}
}
