package libravdb

import (
	"context"
	"testing"

	"github.com/xDarkicex/libravdb/internal/optimizer"
)

func TestGraphJoinFilteredSources(t *testing.T) {
	db, _ := seedGraphParityFixture(t, 10000)
	const query = "SELECT a.id AS src, b.id AS dst FROM docs a JOIN MATCH (a)-[:STAGE5_LINK]->(b:docs) WHERE "
	for _, tc := range []struct {
		where string
		count int
		point bool
	}{
		{"a.kind = 'anchor'", 2, false},
		{"a.kind = 'absent'", 0, false},
		{"a.id = 'a'", 2, true},
		{"a.id = 'missing'", 0, true},
		{"a.id = 'a' AND a.kind = 'invoice'", 0, true},
	} {
		t.Run(tc.where, func(t *testing.T) {
			db.ResetSQLStats()
			rows, err := db.Query(context.Background(), query+tc.where)
			if err != nil {
				t.Fatal(err)
			}
			if len(rows.Results) != tc.count {
				t.Fatalf("got %v, want %d rows", rows.Results, tc.count)
			}
			if tc.point && db.SQLStats().RowsExamined != 1 {
				t.Fatalf("expected one source lookup: %+v", db.SQLStats())
			}
			if tc.count > 0 {
				checkGraphJoinTargets(t, rows)
			}
		})
	}
}

func checkGraphJoinTargets(t *testing.T, rows *SearchResults) {
	t.Helper()
	want := map[string]bool{"b": true, "c": true}
	for _, row := range rows.Results {
		dst, _ := row.Metadata["dst"].(string)
		if row.Metadata["src"] != "a" || !want[dst] {
			t.Fatalf("unexpected join: %v", row.Metadata)
		}
		delete(want, dst)
	}
}

func TestGraphJoinLazyInputs(t *testing.T) {
	db, snapshot := seedGraphParityFixture(t, 10000)
	col, err := db.GetCollection("docs")
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	plan := &optimizer.PhysicalPlan{CollectionName: "docs", GraphJoins: []optimizer.GraphJoinPlan{{LeftAlias: "a"}}, Predicates: []optimizer.RelationalPredicate{{Column: "kind", Operator: 12, Value: []byte("anchor")}}}
	in, err := loadGraphJoinInputs(ctx, col, plan)
	if err != nil {
		t.Fatal(err)
	}
	if len(in.seeds) != 1 || in.visible != nil || in.live != col {
		t.Fatal("expected only the anchor and no eager destination map")
	}
	in.seeds[0].Metadata["kind"] = "mutated"
	plan.SnapshotLSN = snapshot.LSN
	fallback, err := loadGraphJoinInputs(ctx, col, plan)
	if err != nil {
		t.Fatal(err)
	}
	if fallback.live != nil || fallback.visible["a"].Metadata["kind"] != "anchor" {
		t.Fatal("live seed aliased storage or snapshot used live lookup")
	}
}

func TestGraphJoinTransactionHidesDeletedDestination(t *testing.T) {
	db, _ := seedGraphParityFixture(t, 10000)
	ctx := context.Background()
	tx, err := db.BeginTx(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := tx.Rollback(ctx); err != nil {
			t.Errorf("rollback: %v", err)
		}
	}()
	if err := tx.Delete(ctx, "docs", "b"); err != nil {
		t.Fatal(err)
	}
	rows, err := db.Query(withTransactionContext(ctx, tx.(*transaction)),
		"SELECT b.id AS dst FROM docs a JOIN MATCH (a)-[:STAGE5_LINK]->(b:docs) WHERE a.id = 'a'")
	if err != nil {
		t.Fatal(err)
	}
	if len(rows.Results) != 1 || rows.Results[0].Metadata["dst"] != "c" {
		t.Fatalf("expected only c after staged deletion, got %v", rows.Results)
	}
}

func TestGraphJoinFilteredLeftJoin(t *testing.T) {
	db, _ := seedGraphParityFixture(t, 10000)
	rows, err := db.Query(context.Background(),
		"SELECT a.id AS src, b.id AS dst FROM docs a LEFT JOIN MATCH (a)-[:STAGE5_LINK]->(b:docs) WHERE a.tenant = 'foreign'")
	if err != nil {
		t.Fatal(err)
	}
	if len(rows.Results) != 1 || rows.Results[0].Metadata["src"] != "c" || rows.Results[0].Metadata["dst"] != nil {
		t.Fatalf("expected unmatched c, got %v", rows.Results)
	}
}
