package libravdb

import "testing"

func TestDistanceAtLSN(t *testing.T) {
	db, s := seedGraphParityFixture(t, 10000)
	if _, e := db.Query(t.Context(), "INSERT INTO GRAPH_EDGES VALUES ('d','STAGE5_LINK','a')"); e != nil {
		t.Fatal(e)
	}
	scores, e := db.DistanceCentralityAtLSN(t.Context(), "docs", s.LSN)
	if e != nil {
		t.Fatal(e)
	}
	if len(scores) != 4 || scores["a"] != (DistanceCentrality{3, 4, 2.5, .75}) || scores["b"] != (DistanceCentrality{1, 1, 1, 1.0 / 3}) || scores["d"] != (DistanceCentrality{}) {
		t.Fatal(scores)
	}
}
func BenchmarkDistanceAtLSN(b *testing.B) {
	db := packedFixture(b)
	lsn, e := db.LatestCommitLSN(b.Context())
	if e != nil {
		b.Fatal(e)
	}
	for b.Loop() {
		if _, e := db.DistanceCentralityAtLSN(b.Context(), "docs", lsn); e != nil {
			b.Fatal(e)
		}
	}
}
func BenchmarkDistanceDense(b *testing.B) {
	g := denseGraph(512)
	for b.Loop() {
		if _, e := g.centrality(b.Context()); e != nil {
			b.Fatal(e)
		}
	}
}
