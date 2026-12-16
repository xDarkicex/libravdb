package libravdb

import (
	"fmt"
	"testing"
)

func BenchmarkTraversalQuery(b *testing.B) {
	db, _ := seedGraphParityFixture(b, 100000)
	ctx := b.Context()
	exec := func(q string) {
		if _, err := db.Query(ctx, q); err != nil {
			b.Fatal(err)
		}
	}
	for i := 0; i <= 64; i++ {
		exec(fmt.Sprintf("INSERT INTO docs (id, pk, vec, tenant, kind) VALUES ('n%d','n%d','[1,0]','local','invoice')", i, i))
		if i > 0 {
			exec(fmt.Sprintf("INSERT INTO GRAPH_EDGES VALUES ('n%d','STAGE5_LINK','n%d')", i-1, i))
		}
	}
	lsn, err := db.LatestCommitLSN(ctx)
	if err != nil {
		b.Fatal(err)
	}
	snap, err := db.SnapshotAtLSN(ctx, lsn)
	if err != nil {
		b.Fatal(err)
	}
	defer snap.Close()
	exec("MATCH (a {id:'n32'})-[r:STAGE5_LINK]->(b {id:'n33'}) DELETE r")
	for _, tc := range []struct {
		name, q string
		rows    int
	}{
		{"SQLJoin", "SELECT d.pk, m.id FROM docs d JOIN MATCH (d)-[:STAGE5_LINK*1..16]->(m) WHERE d.pk = 'n0'", 16},
		{"CypherPath", "MATCH p = (a {id:'n0'})-[:STAGE5_LINK*1..32]->(m) RETURN p", 32},
		{"Endpoint", "MATCH p = shortestPath((a {id:'n0'})-[:STAGE5_LINK*1..32]->(m {id:'n32'})) RETURN p", 1},
		{"CypherShortest", "MATCH p = shortestPath((a {id:'n0'})-[:STAGE5_LINK*1..32]->(m)) RETURN p", 32},
		{"HistoricalJoin", "SELECT d.pk, m.id FROM docs d AS OF LSN $lsn JOIN MATCH (d)-[:STAGE5_LINK*1..64]->(m) WHERE d.pk = 'n0'", 64},
		{"HistoricalExists", mixedExistsAtLSN, 66},
	} {
		b.Run(tc.name, func(b *testing.B) {
			params := QueryParams{"lsn": lsn, "ts": snap.Timestamp}
			for b.Loop() {
				res, err := db.QueryWithParams(ctx, tc.q, params)
				if err != nil {
					b.Fatal(err)
				}
				if len(res.Results) != tc.rows {
					b.Fatalf("got %d want %d", len(res.Results), tc.rows)
				}
			}
		})
	}
}

func TestPathEndpointConstraint(t *testing.T) {
	db, _ := seedGraphParityFixture(t, 100000)
	for _, tc := range []struct {
		filter string
		want   int
	}{
		{"id:'d'", 1}, {"id:'missing'", 0}, {"tenant:'foreign'", 1}, {"tenant:'local'", 2},
	} {
		q := "MATCH p = shortestPath((a {id:'a'})-[:STAGE5_LINK*1..2]->(m {" + tc.filter + "})) RETURN p"
		r, err := db.Query(t.Context(), q)
		if err != nil {
			t.Fatal(err)
		}
		if len(r.Results) != tc.want {
			t.Errorf("%s got %d want %d", q, len(r.Results), tc.want)
			continue
		}
		if tc.filter == "id:'d'" {
			p, ok := r.Results[0].Metadata["p"].(GraphPath)
			if !ok || fmt.Sprint(p.Nodes) != "[a b d]" {
				t.Errorf("%#v", r.Results[0].Metadata)
			}
		}
	}
}

func TestPathProjectionSharedPrefixes(t *testing.T) {
	db, _ := seedGraphParityFixture(t, 100000)
	for _, q := range []string{
		"MATCH p = (a {id:'a'})-[:STAGE5_LINK*1..2]->(m {tenant:'local'}) WHERE m.kind = 'invoice' RETURN p",
		"MATCH p = shortestPath((a {id:'a'})-[:STAGE5_LINK*1..2]->(m {tenant:'local'})) WHERE m.kind = 'invoice' RETURN p",
	} {
		res, err := db.Query(t.Context(), q)
		if err != nil {
			t.Fatal(err)
		}
		want := map[string]bool{"[a b]": true, "[a b d]": true}
		for _, row := range res.Results {
			p, ok := row.Metadata["p"].(GraphPath)
			key := fmt.Sprint(p.Nodes)
			if !ok || !want[key] || len(p.EdgeTypes) != len(p.Nodes)-1 || len(p.EdgeWeights) != len(p.EdgeTypes) {
				t.Fatalf("%s: %#v", q, row.Metadata)
			}
			for _, name := range p.EdgeTypes {
				if name != "STAGE5_LINK" {
					t.Fatal(name)
				}
			}
			delete(want, key)
		}
		if len(want) > 0 {
			t.Fatalf("%s missing %v", q, want)
		}
	}
}
