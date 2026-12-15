package libravdb

import (
	"fmt"
	"slices"
	"strings"
	"testing"
	"time"
)

const historyLinks = `MATCH (a)-[:STAGE5_LINK]->(b) CHANGES BETWEEN LSN $lo AND $hi
 RETURN a.id AS src,b.id AS dst`

func TestOrderedGraphEvents(t *testing.T) {
	db, first := seedGraphParityFixture(t, 100000)
	latest := func() uint64 {
		v, err := db.LatestCommitLSN(t.Context())
		if err != nil {
			t.Fatal(err)
		}
		return v
	}
	mustExecSQL(t, db, "INSERT INTO GRAPH_EDGES VALUES ('d','STAGE5_LINK','c')")
	appeared := latest()
	mustExecSQL(t, db, "DELETE FROM GRAPH_EDGES WHERE source='d' AND type='STAGE5_LINK' AND target='c'")
	disappeared := latest()
	mustExecSQL(t, db, "INSERT INTO GRAPH_EDGES VALUES ('c','STAGE5_LINK','b')")
	last := latest()
	end, err := db.SnapshotAtLSN(t.Context(), last)
	if err != nil {
		t.Fatal(err)
	}
	defer end.Close()
	params := QueryParams{"lo": first.LSN, "hi": last, "start": first.Timestamp.Format(time.RFC3339Nano), "end": end.Timestamp.Format(time.RFC3339Nano)}
	check := func(query string, want ...string) {
		t.Helper()
		rows, err := db.QueryWithParams(t.Context(), query, params)
		if err != nil {
			t.Fatalf("%s: %v", query, err)
		}
		var got []string
		for _, r := range rows.Results {
			var parts []string
			for _, col := range rows.Columns {
				parts = append(parts, fmt.Sprint(r.Metadata[col]))
			}
			got = append(got, strings.Join(parts, ":"))
		}
		if !slices.Equal(got, want) {
			t.Fatalf("%s: got %v want %v", query, got, want)
		}
	}
	events := []string{fmt.Sprintf("d:c:%d:added", appeared), fmt.Sprintf("d:c:%d:removed", disappeared), fmt.Sprintf("c:b:%d:added", last)}
	check(historyLinks, events...)
	check(`MATCH (a {id:'d'})-[:STAGE5_LINK]->(b) INTERVALS BETWEEN LSN $lo AND $hi RETURN b.id AS target`, fmt.Sprintf("c:%d:%d", appeared, disappeared))
	check("WITH periods AS ("+strings.Replace(historyLinks, "CHANGES", "INTERVALS", 1)+`)
 SELECT src,dst,valid_from_lsn FROM periods WHERE valid_until_lsn IS NULL AND valid_from_lsn>$lo`, fmt.Sprintf("c:b:%d", last))
	check("WITH periods AS ("+strings.Replace(historyLinks, "CHANGES", "INTERVALS", 1)+"), events AS ("+historyLinks+`)
 SELECT p.src AS origin,e.dst AS next_id FROM periods p JOIN events e ON p.dst=e.src
 WHERE p.valid_until_lsn < e.snapshot_lsn AND e.change_kind='added'`, "d:b")
	// Timestamp lookup selects the last commit in a tie.
	resolved, err := db.SnapshotAt(t.Context(), first.Timestamp)
	if err != nil {
		t.Fatal(err)
	}
	defer resolved.Close()
	skip := 0
	for _, lsn := range []uint64{appeared, disappeared, last} {
		if lsn <= resolved.LSN {
			skip++
		}
	}
	check(strings.Replace(historyLinks, "LSN $lo AND $hi", "TIMESTAMP $start AND $end", 1), events[skip:]...)
	check("WITH events AS ("+historyLinks+`)
 SELECT e.src AS origin,e.dst AS via,f.dst AS destination,e.snapshot_lsn AS sent,f.snapshot_lsn AS received
 FROM events e JOIN events f ON e.dst=f.src
 WHERE e.change_kind='added' AND f.change_kind='added' AND e.snapshot_lsn < f.snapshot_lsn`,
		fmt.Sprintf("d:c:b:%d:%d", appeared, last))
	check("WITH events AS ("+historyLinks+`), recent AS (
 SELECT dst FROM events WHERE change_kind='added' AND snapshot_lsn=$hi
 )
 MATCH (a {id:recent.dst})-[:STAGE5_LINK]->(b)
 RETURN recent.dst AS affected,b.id AS downstream`, "b:d")
	check("WITH history AS ("+strings.Replace(historyLinks, "CHANGES", "VERSIONS", 1)+`)
 SELECT snapshot_lsn,COUNT(*) AS cnt FROM history GROUP BY snapshot_lsn ORDER BY snapshot_lsn`,
		fmt.Sprintf("%d:3", first.LSN), fmt.Sprintf("%d:4", appeared), fmt.Sprintf("%d:3", disappeared), fmt.Sprintf("%d:4", last))
	check(`MATCH (a {id:'d'})-[:STAGE5_LINK*2..2]->(b {id:'b'}) VERSIONS BETWEEN LSN $lo AND $hi RETURN b.id AS dst`)
}

func TestGraphChangeMultiplicityAndDrift(t *testing.T) {
	db, first := seedGraphParityFixture(t, 100000)
	mustExecSQL(t, db, "INSERT INTO GRAPH_EDGES VALUES ('b','STAGE5_LINK','c')")
	col, err := db.GetCollection("docs")
	if err != nil {
		t.Fatal(err)
	}
	if err := col.Update(t.Context(), "c", []float32{1, 0}, map[string]any{"pk": "c", "tenant": "foreign", "kind": "invoice"}); err != nil {
		t.Fatal(err)
	}
	last, err := db.LatestCommitLSN(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	params := QueryParams{"lo": first.LSN, "hi": last}
	const edges = `MATCH (a)-[:STAGE5_LINK]->(b {id:'c'}) CHANGES BETWEEN LSN $lo AND $hi RETURN b.id AS target`
	res, err := db.QueryWithParams(t.Context(), edges, params)
	if err != nil {
		t.Fatal(err)
	}
	if res.Total != 1 || res.Results[0].Metadata["change_kind"] != "added" {
		t.Fatal(res)
	}
	const drift = `WITH events AS (
 MATCH (a)-[:STAGE5_LINK]->(b {id:'c'}) CHANGES BETWEEN LSN $lo AND $hi
 RETURN a.id AS seed,b.id AS target,b.vec AS vec
 ) SELECT old.seed AS origin, old.vec <-> new.vec AS drift FROM events old JOIN events new
 ON old.seed=new.seed AND old.snapshot_lsn=new.snapshot_lsn
 WHERE old.change_kind='removed' AND new.change_kind='added' ORDER BY origin`
	res, err = db.QueryWithParams(t.Context(), drift, params)
	if err != nil {
		t.Fatal(err)
	}
	if res.Total != 2 {
		t.Fatal(res.Total)
	}
	for i, r := range res.Results {
		if fmt.Sprint(r.Metadata["drift"]) != "2" || r.Metadata["origin"] != string("ab"[i]) {
			t.Fatal(r.Metadata)
		}
	}
}

func TestHistoryWindowAndScopedTraversal(t *testing.T) {
	db, first := seedGraphParityFixture(t, 100000)
	mustExecSQL(t, db, "INSERT INTO GRAPH_EDGES VALUES ('c','STAGE5_LINK','d')")
	col, err := db.GetCollection("docs")
	if err != nil {
		t.Fatal(err)
	}
	if err := col.Update(t.Context(), "c", []float32{1, 0}, map[string]any{"pk": "c", "tenant": "foreign", "kind": "invoice"}); err != nil {
		t.Fatal(err)
	}
	last, err := db.LatestCommitLSN(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	params := QueryParams{"lo": first.LSN, "hi": last}
	const trend = `WITH history AS (
 MATCH (a {id:'a'})-[:STAGE5_LINK]->(b)
 VERSIONS BETWEEN LSN $lo AND $hi
 RETURN b.id AS target,b.vec AS vec
 ), shifts AS (
 SELECT target,snapshot_lsn,vec,LAG(vec) OVER (PARTITION BY target ORDER BY snapshot_lsn) AS prior_vec FROM history
 )
 SELECT target,snapshot_lsn,vec <-> prior_vec AS drift FROM shifts
 WHERE vec <-> prior_vec > 0 ORDER BY drift DESC`
	res, err := db.QueryWithParams(t.Context(), trend, params)
	if err != nil {
		t.Fatal(err)
	}
	if res.Total != 1 || res.Results[0].Metadata["target"] != "c" || res.Results[0].Metadata["snapshot_lsn"] != last {
		t.Fatalf("drift %+v", res)
	}
	const paths = `MATCH (a {id:'a'})-[:STAGE5_LINK*2..2]->(b {id:'d'})
 CHANGES BETWEEN LSN $lo AND $hi RETURN b.id AS target`
	res, err = db.QueryWithParams(t.Context(), paths, params)
	if err != nil || res.Total != 1 {
		t.Fatalf("unfiltered %+v %v", res, err)
	}
	cfg := DefaultSessionConfig()
	cfg.GraphTraversalFilter = func(_ string, r *Record) bool { return r != nil && r.Metadata["tenant"] == "local" }
	res, err = db.QueryWithSessionConfig(t.Context(), paths, params, &cfg)
	if err != nil || res.Total != 0 {
		t.Fatalf("filtered %+v %v", res, err)
	}
}

func TestGraphHistoryInvalidRanges(t *testing.T) {
	db, snap := seedGraphParityFixture(t, 100000)
	params := QueryParams{"lo": snap.LSN, "hi": snap.LSN}
	for _, sql := range []string{
		"MATCH (a) CHANGES BETWEEN LSN $lo AND $hi RETURN a.id AS change_kind",
		"MATCH (a) INTERVALS BETWEEN LSN $lo AND $hi RETURN a.id AS valid_until_lsn",
		"MATCH (a) CHANGES BETWEEN TIMESTAMP '2026-05-03 00:00:00' AND '2026-05-02 00:00:00' RETURN a.id",
		"WITH events AS (MATCH (a) CHANGES BETWEEN LSN $lo AND $missing RETURN a.id) SELECT id FROM events",
	} {
		if _, err := db.QueryWithParams(t.Context(), sql, params); err == nil {
			t.Fatalf("accepted %s", sql)
		}
	}
}

// Most commits affect unrelated matches. The baseline and eight commits
// produce nine snapshots, two changes, and one closed visibility interval.
func BenchmarkGraphHistory(b *testing.B) {
	db, first := seedGraphParityFixture(b, 100000)
	for _, id := range []string{"a", "b", "c", "d"} {
		mustExecSQL(b, db, fmt.Sprintf("INSERT INTO GRAPH_EDGES VALUES ('%s','STAGE5_LINK','a')", id))
		mustExecSQL(b, db, fmt.Sprintf("DELETE FROM GRAPH_EDGES WHERE source='%s' AND type='STAGE5_LINK' AND target='a'", id))
	}
	last, err := db.LatestCommitLSN(b.Context())
	if err != nil {
		b.Fatal(err)
	}
	params := QueryParams{"lo": first.LSN, "hi": last}
	for _, tc := range []struct {
		mode string
		want int
	}{{"VERSIONS", 1}, {"CHANGES", 2}, {"INTERVALS", 1}} {
		b.Run(tc.mode, func(b *testing.B) {
			sql := "MATCH (a {id:'d'})-[:STAGE5_LINK]->(b) " + tc.mode + " BETWEEN LSN $lo AND $hi RETURN b.id AS target"
			b.ReportAllocs()
			for b.Loop() {
				rows, err := db.QueryWithParams(b.Context(), sql, params)
				if err != nil || rows.Total != tc.want {
					b.Fatalf("%v %v", rows, err)
				}
			}
		})
	}
}
