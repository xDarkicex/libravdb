package libravdb

import (
	"reflect"
	"testing"
)

func TestShortestAnchorParity(t *testing.T) {
	db := expansionDB(t)
	db.config.cypherMultiPathWork = 0
	lsn, err := db.LatestCommitLSN(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	for _, target := range []string{"u1", "u8", "missing", "u0"} {
		checkShortestRead(t, db, lsn, "u0", target)
	}
	checkShortestRead(t, db, lsn, "missing", "u1")
}

const shortestFriend = "MATCH p = shortestPath((a:User {id:$src})-[:Friend*1..65535]->(b:User {id:$dst})) RETURN p"

func checkShortestRead(t *testing.T, db *Database, lsn uint64, src, dst string) {
	t.Helper()
	args := QueryParams{"src": src, "dst": dst}
	got, err := db.QueryWithParams(t.Context(), shortestFriend, args)
	want, scanErr := db.QueryAtLSN(t.Context(), lsn, shortestFriend, args, nil)
	if src == dst {
		if err == nil || scanErr == nil {
			t.Fatal("same endpoints must fail")
		}
		return
	}
	if err != nil || scanErr != nil {
		t.Fatalf("%s to %s: %v / %v", src, dst, err, scanErr)
	}
	if !reflect.DeepEqual(got.Results, want.Results) {
		t.Fatalf("%s to %s differs from snapshot", src, dst)
	}
	if dst == "u8" && len(got.Results) != 1 {
		t.Fatal("missing multihop result")
	}
}

// Compare against the pinned scan in the same process so the guard tracks
// allocation changes in the parser and runtime across Go versions.
func TestShortestAnchorAvoidsFullScan(t *testing.T) {
	db := expansionDB(t)
	db.config.cypherMultiPathWork = 0
	ctx := t.Context()
	lsn, err := db.LatestCommitLSN(ctx)
	if err != nil {
		t.Fatal(err)
	}
	args := QueryParams{"src": "u0", "dst": "u1"}
	check := func(r *SearchResults, err error) {
		t.Helper()
		if err != nil || len(r.Results) != 1 {
			t.Fatalf("expected one direct path, got %v, %v", r, err)
		}
	}
	anchored := testing.AllocsPerRun(5, func() { check(db.QueryWithParams(ctx, shortestFriend, args)) })
	scan := testing.AllocsPerRun(5, func() { check(db.QueryAtLSN(ctx, lsn, shortestFriend, args, nil)) })
	t.Logf("one hop allocations: live %.0f, pinned %.0f", anchored, scan)
	if anchored >= scan*0.8 {
		t.Fatal("keyed shortestPath allocated like a full graph scan")
	}
}
