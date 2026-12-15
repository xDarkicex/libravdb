package libravdb

import (
	"reflect"
	"strings"
	"testing"

	"github.com/xDarkicex/libravdb/internal/sqlparse"
)

// Hide the optional commit index to exercise the change-feed fallback.
type historyFeedOnly struct{ changeReader }

func historyIndexFixture(t testing.TB) (*Database, uint64, uint64, changeReader) {
	db, _ := seedGraphParityFixture(t, 100000)
	mustExecSQL(t, db, "CREATE EDGE TYPE HISTORY_OTHER")
	first, err := db.LatestCommitLSN(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 16; i++ {
		if i == 4 {
			mustExecSQL(t, db, "INSERT INTO GRAPH_EDGES VALUES ('d','STAGE5_LINK','c')")
		}
		if i == 10 {
			mustExecSQL(t, db, "DELETE FROM GRAPH_EDGES WHERE source='d' AND type='STAGE5_LINK' AND target='c'")
		}
		mustExecSQL(t, db, "INSERT INTO GRAPH_EDGES VALUES ('a','HISTORY_OTHER','d')")
		mustExecSQL(t, db, "DELETE FROM GRAPH_EDGES WHERE source='a' AND type='HISTORY_OTHER' AND target='d'")
	}
	last, err := db.LatestCommitLSN(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	reader, err := db.changeReader()
	if err != nil {
		t.Fatal(err)
	}
	return db, first, last, reader
}

func TestGraphHistoryIndexParity(t *testing.T) {
	db, first, last, reader := historyIndexFixture(t)
	for _, mode := range []string{"CHANGES", "VERSIONS", "INTERVALS"} {
		_, h := sqlparse.LowerGraphQuery([]byte(strings.Replace(historyLinks, "CHANGES", mode, 1) + " ORDER BY src,dst"))
		run := func(source changeReader) (*SearchResults, int) {
			budget := 100000
			res, err := db.readGraphHistory(t.Context(), h[0], first, last, &budget, nil, nil, nil, source)
			if err != nil {
				t.Fatal(err)
			}
			return res, budget
		}
		indexed, left := run(reader)
		reference, replay := run(historyFeedOnly{reader})
		if !reflect.DeepEqual(indexed.Results, reference.Results) {
			t.Fatalf("%s: indexed %d rows, replay %d", mode, indexed.Total, reference.Total)
		}
		if mode != "VERSIONS" && left <= replay {
			t.Errorf("%s: no reduction in traversal work", mode)
		}
	}
}

func BenchmarkGraphHistoryIndex(b *testing.B) {
	db, first, last, reader := historyIndexFixture(b)
	_, h := sqlparse.LowerGraphQuery([]byte(historyLinks))
	for _, tc := range []struct {
		name   string
		reader changeReader
	}{{"Replay", historyFeedOnly{reader}}, {"Indexed", reader}} {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				work := 100000
				res, err := db.readGraphHistory(b.Context(), h[0], first, last, &work, nil, nil, nil, tc.reader)
				if err != nil || res.Total != 2 {
					b.Fatalf("%v %v", res, err)
				}
			}
		})
	}
}
