package libravdb

import (
	"fmt"
	"testing"
)

func packedFixture(t testing.TB) *Database {
	db, _ := seedGraphParityFixture(t, 1000000)
	exec := func(s string) {
		if _, e := db.Query(t.Context(), s); e != nil {
			t.Fatal(e)
		}
	}
	for i := 0; i < 64; i++ {
		exec(fmt.Sprintf("INSERT INTO docs (id, pk, vec, tenant, kind) VALUES ('p%d','p%d','[1,0]','local','invoice')", i, i))
	}
	for i := 0; i < 64; i++ {
		for j := 1; j <= 4; j++ {
			exec(fmt.Sprintf("INSERT INTO GRAPH_EDGES VALUES ('p%d','STAGE5_LINK','p%d')", i, (i+j)%64))
		}
	}
	return db
}

const packedQuery = "SELECT d.id AS seed, m.id AS target FROM docs d JOIN MATCH (d)-[:STAGE5_LINK*1..8]->(m)"

func BenchmarkPackedJoin(b *testing.B) {
	db := packedFixture(b)
	for b.Loop() {
		res, e := db.Query(b.Context(), packedQuery)
		if e != nil {
			b.Fatal(e)
		}
		if len(res.Results) != 2052 {
			b.Fatalf("got %d rows, want 2052", len(res.Results))
		}
	}
}
func TestPackedJoin(t *testing.T) {
	db := packedFixture(t)
	res, e := db.Query(t.Context(), packedQuery)
	if e != nil {
		t.Fatal(e)
	}
	want := map[string]bool{"a|b": true, "a|c": true, "a|d": true, "b|d": true}
	for i := 0; i < 64; i++ {
		for j := 1; j <= 32; j++ {
			want[fmt.Sprintf("p%d|p%d", i, (i+j)%64)] = true
		}
	}
	for _, r := range res.Results {
		if !want[r.ID] {
			t.Fatal(r.ID, r.Metadata)
		}
		delete(want, r.ID)
	}
	if len(want) != 0 {
		t.Fatal(len(want))
	}
}
