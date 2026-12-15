package libravdb

import (
	"errors"
	"fmt"
	"slices"
	"testing"

	"github.com/xDarkicex/libravdb/internal/storage/singlefile"
)

func TestScoredJoinBindings(t *testing.T) {
	db, snap := seedGraphParityFixture(t, 100000)
	mustExecSQL(t, db, "INSERT INTO GRAPH_EDGES VALUES ('b','STAGE5_LINK','c')")
	params := QueryParams{"lsn": snap.LSN, "q": []float32{0, 1}}
	const scored = "SELECT d.id AS seed, m.id AS target, VECTOR_DISTANCE(m.vec,$q) AS dist FROM docs d JOIN MATCH (d)-[:STAGE5_LINK]->(m)"
	const plain = "SELECT d.id AS seed, m.id AS target FROM docs d JOIN MATCH (d)-[:STAGE5_LINK]->(m)"
	const restrict = " WHERE d.pk='a' AND m.tenant='local'"
	pairs := []string{"a:b", "a:c", "b:c", "b:d"}
	for _, tc := range []struct {
		name, query string
		want        []string
	}{
		{"plain", plain, pairs},
		{"scored", scored + " ORDER BY dist LIMIT 10", pairs},
		{"plain_filter", plain + restrict, []string{"a:b"}},
		{"scored_filter", scored + restrict + " ORDER BY dist LIMIT 1", []string{"a:b"}},
		{"call_filter", `SELECT d.id AS seed,r.target, r.dist FROM docs d JOIN CALL {
 MATCH (d)-[:STAGE5_LINK]->(m) WHERE m.tenant='local'
 RETURN m.id AS target, vector_distance(m.vec,$q) AS dist
 } r ON true WHERE d.pk='a' ORDER BY dist LIMIT 1`, []string{"a:b"}},
		{"snapshot_top_per_seed", `SELECT d.pk AS seed, r.target, r.dist FROM docs d AS OF LSN $lsn
 JOIN CALL { MATCH (d)-[:STAGE5_LINK*1..2]->(m) WHERE d.tenant=m.tenant
 RETURN m.id AS target, vector_distance(m.vec,d.vec) AS dist ORDER BY dist,target LIMIT 1
 } r ON true ORDER BY seed`, []string{"a:b", "b:d"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			rows, err := db.QueryWithParams(t.Context(), tc.query, params)
			if err != nil {
				t.Fatal(err)
			}
			var got []string
			for _, r := range rows.Results {
				t.Logf("id=%s metadata=%v", r.ID, r.Metadata)
				got = append(got, fmt.Sprintf("%v:%v", r.Metadata["seed"], r.Metadata["target"]))
			}
			slices.Sort(got)
			if !slices.Equal(got, tc.want) {
				t.Fatalf("got %v want %v", got, tc.want)
			}
		})
	}
}

func TestScoredCompositions(t *testing.T) {
	db, snapshot := seedGraphParityFixture(t, 100000)
	params := QueryParams{"q": []float32{0, 1}, "lsn": snapshot.LSN}
	docs, err := db.GetCollection("docs")
	if err != nil {
		t.Fatal(err)
	}
	if err := docs.Update(t.Context(), "c", []float32{1, 0}, map[string]any{"pk": "c", "tenant": "foreign", "kind": "invoice"}); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name, sql string
		want      string
	}{
		{"cosine", "SELECT d.id AS seed, m.id AS target, m.vec <=> $q AS dist FROM docs d AS OF LSN $lsn JOIN MATCH (d)-[:STAGE5_LINK]->(m) WHERE d.pk='a' ORDER BY dist LIMIT 1", "c:0"},
		{"inner_product", "SELECT d.id AS seed, m.id AS target, m.vec <#> $q AS dist FROM docs d AS OF LSN $lsn JOIN MATCH (d)-[:STAGE5_LINK]->(m) WHERE d.pk='a' ORDER BY dist LIMIT 1", "c:-1"},
		{"squared_l2", "SELECT d.id AS seed, m.id AS target, m.vec <-> '[0,1]' AS dist FROM docs d JOIN MATCH (d)-[:STAGE5_LINK]->(m) WHERE d.pk='a' AND m.tenant='local' ORDER BY dist LIMIT 1", "b:2"},
		{"direct_order", "SELECT m.id AS target FROM docs d AS OF LSN $lsn JOIN MATCH (d)-[:STAGE5_LINK]->(m) WHERE d.pk='a' ORDER BY m.vec <=> $q LIMIT 1", "c:<nil>"},
		{"relational", "SELECT b.pk AS target, a.vec <=> $q AS dist FROM docs a AS OF LSN $lsn JOIN docs b ON a.pk=b.pk ORDER BY dist LIMIT 1", "c:0"},
		{"graph_group", "SELECT m.id AS target, VECTOR_DISTANCE(m.vec,$q) AS dist FROM docs d AS OF LSN $lsn JOIN MATCH (d)-[:STAGE5_LINK]->(m), (d) WHERE d.pk='a' ORDER BY dist LIMIT 1", "c:0"},
		{"ranked_seeds", "WITH ranked AS (SELECT pk,vec,vec <=> $q AS dist FROM docs AS OF LSN $lsn WHERE kind='anchor' ORDER BY dist LIMIT 1) MATCH (n {id: ranked.pk})-[:STAGE5_LINK]->(m) RETURN m.id AS target,m.vec <=> $q AS dist ORDER BY dist LIMIT 1", "c:0"},
		{"ranked_function", "WITH ranked AS (SELECT pk, VECTOR_DISTANCE(vec,$q) AS dist FROM docs AS OF LSN $lsn WHERE kind='anchor' ORDER BY dist LIMIT 1) MATCH (n {id: ranked.pk})-[:STAGE5_LINK]->(m) RETURN m.id AS target,vector_distance(m.vec,$q) AS dist ORDER BY dist LIMIT 1", "c:0"},
		{"native", "MATCH (a)-[:STAGE5_LINK]->(b) RETURN b.id AS target, b.vec <=> $q AS dist ORDER BY dist,target LIMIT 1", "b:1"},
		{"optional", "SELECT m.id AS target,m.vec <=> $q AS dist FROM docs d OPTIONAL MATCH (d)-[:STAGE5_LINK]->(m) WHERE d.pk='d'", "<nil>:<nil>"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			rows, err := db.QueryWithParams(t.Context(), tc.sql, params)
			if err != nil {
				t.Fatal(err)
			}
			if len(rows.Results) != 1 {
				t.Fatalf("got %d rows", len(rows.Results))
			}
			m := rows.Results[0].Metadata
			if got := fmt.Sprint(m["target"], ":", m["dist"]); got != tc.want {
				t.Fatalf("got %s want %s (%v)", got, tc.want, m)
			}
		})
	}
}

func TestMixedRankingPipelines(t *testing.T) {
	db, before := seedGraphParityFixture(t, 100000)
	docs, err := db.GetCollection("docs")
	if err != nil {
		t.Fatal(err)
	}
	if err := docs.Update(t.Context(), "c", []float32{1, 0}, map[string]any{"pk": "c", "tenant": "foreign", "kind": "invoice"}); err != nil {
		t.Fatal(err)
	}
	after, err := db.LatestCommitLSN(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	params := QueryParams{"before": before.LSN, "after": after, "q": []float32{0, 1}}
	const left = "SELECT r.target AS value FROM CALL { MATCH (a {id:'a'})-[:STAGE5_LINK]->(b) RETURN b.id AS target } r"
	const right = "SELECT pk AS other FROM docs WHERE pk='b'"
	for _, tc := range []struct {
		name, sql string
		want      []string
	}{
		{"union_all", left + " UNION ALL " + right + " ORDER BY value", []string{"b", "b", "c"}},
		{"union", left + " UNION " + right + " ORDER BY value DESC LIMIT 1", []string{"c"}},
		{"call_cte", `WITH paths AS (SELECT r.seed,r.target FROM CALL { MATCH (n)-[:STAGE5_LINK]->(m) RETURN n.id AS seed,m.id AS target } r) SELECT seed AS value FROM paths GROUP BY seed ORDER BY value`, []string{"a", "b"}},
		{"chained_seeds", `WITH eligible AS (SELECT pk,vec FROM docs AS OF LSN $before WHERE tenant='local'), ranked AS (SELECT pk, vec <=> $q AS dist FROM eligible ORDER BY dist LIMIT 1) MATCH (d {id:ranked.pk})-[:STAGE5_LINK]->(m) RETURN m.id AS value ORDER BY value`, []string{"b", "c"}},
		{"snapshot_drift", `WITH past AS (SELECT pk,vec FROM docs AS OF LSN $before), present AS (SELECT pk,vec FROM docs AS OF LSN $after) SELECT p.pk AS value, p.vec <-> n.vec AS drift FROM past p JOIN present n ON p.pk=n.pk WHERE p.vec <-> n.vec > 0 ORDER BY drift DESC`, []string{"c"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			rows, err := db.QueryWithParams(t.Context(), tc.sql, params)
			if err != nil {
				t.Fatal(err)
			}
			var got []string
			for _, row := range rows.Results {
				got = append(got, fmt.Sprint(row.Metadata["value"]))
			}
			if !slices.Equal(got, tc.want) {
				t.Fatalf("got %v want %v", got, tc.want)
			}
		})
	}
}

func TestScoredJoinDefault(t *testing.T) {
	db, _ := seedGraphParityFixture(t, 0)
	const query = "SELECT m.id AS target FROM docs d JOIN MATCH (d)-[:STAGE5_LINK]->(m) WHERE d.pk='a' AND VECTOR_DISTANCE(m.vec,$q)<0.5"
	rows, err := db.QueryWithParams(t.Context(), query, QueryParams{"q": []float32{0, 1}})
	if err != nil {
		t.Fatal(err)
	}
	if len(rows.Results) != 1 || rows.Results[0].Metadata["target"] != "c" {
		t.Fatalf("unexpected result %+v", rows.Results)
	}
	if _, err := db.QueryWithParams(t.Context(), "SELECT m.vec <=> $q AS dist FROM docs d JOIN MATCH (d)-[:STAGE5_LINK]->(m)", QueryParams{"q": []float32{1, 0, 0}}); err == nil {
		t.Fatal("accepted incompatible vector dimensions")
	}
}

func TestGroupedGraphJoinBindings(t *testing.T) {
	for _, work := range []int{0, 100000} {
		t.Run(fmt.Sprint(work), func(t *testing.T) {
			db, snap := seedGraphParityFixture(t, work)
			mustExecSQL(t, db, "INSERT INTO GRAPH_EDGES VALUES ('a','STAGE5_LINK','d')")
			const query = `SELECT n.id AS note, COUNT(*) AS links
FROM docs s JOIN MATCH (s)-[:STAGE5_LINK]->(n)
WHERE s.tenant = n.tenant GROUP BY n.id ORDER BY note`
			check := func(rows *SearchResults, err error, want []string) {
				t.Helper()
				if err != nil {
					t.Fatal(err)
				}
				var got []string
				for _, r := range rows.Results {
					got = append(got, fmt.Sprintf("%v:%v", r.Metadata["note"], r.Metadata["links"]))
				}
				if !slices.Equal(got, want) {
					t.Fatalf("got %v, want %v", got, want)
				}
			}
			rows, err := db.Query(t.Context(), query)
			check(rows, err, []string{"b:1", "d:2"})
			rows, err = db.QueryAtLSN(t.Context(), snap.LSN, query, nil, nil)
			check(rows, err, []string{"b:1", "d:1"})

			// Only d has two distinct same-tenant sources after the new edge.
			const distinct = `SELECT n.id AS note, COUNT(DISTINCT s.id) AS links
FROM docs s JOIN MATCH (s)-[:STAGE5_LINK]->(n)
WHERE n.tenant = s.tenant GROUP BY n.id
HAVING COUNT(DISTINCT s.id) > 1 ORDER BY note`
			rows, err = db.Query(t.Context(), distinct)
			check(rows, err, []string{"d:2"})
			rows, err = db.QueryAtLSN(t.Context(), snap.LSN, distinct, nil, nil)
			check(rows, err, nil)
		})
	}
}

func TestGroupedGraphQualifiedHaving(t *testing.T) {
	db, _ := seedGraphParityFixture(t, 0)
	mustExecSQL(t, db, "INSERT INTO GRAPH_EDGES VALUES ('a','STAGE5_LINK','d')")
	for _, predicate := range []string{"s.tenant='local'", "n.tenant='local'", "tenant>0"} {
		rows, err := db.Query(t.Context(), `SELECT n.id AS note, COUNT(DISTINCT s.id) AS tenant
 FROM docs s JOIN MATCH (s)-[:STAGE5_LINK]->(n)
 WHERE s.tenant=n.tenant GROUP BY n.id,s.tenant,n.tenant HAVING `+predicate+" ORDER BY note")
		if err != nil {
			t.Fatal(err)
		}
		if rows.Total != 2 || rows.Results[0].Metadata["tenant"] != int64(1) || rows.Results[1].Metadata["tenant"] != int64(2) {
			t.Errorf("%s returned %v", predicate, rows.Results)
		}
	}
}

func TestGroupedGraphMissingLSN(t *testing.T) {
	db, _ := seedGraphParityFixture(t, 0)
	_, err := db.Query(t.Context(), `SELECT n.id AS note, COUNT(DISTINCT s.id) AS tenant
 FROM docs s AS OF LSN 9223372036854775807 JOIN MATCH (s)-[:STAGE5_LINK]->(n)
 WHERE s.tenant=n.tenant GROUP BY n.id`)
	if !errors.Is(err, singlefile.ErrUnknownLSN) {
		t.Fatalf("expected unknown LSN, got %v", err)
	}
}
