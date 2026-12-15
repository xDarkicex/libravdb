package libravdb

import (
	"context"
	"errors"
	"testing"

	"github.com/xDarkicex/lexer/parser"
)

func TestSQLCypherGroupedWriteDurability(t *testing.T) {
	requireCypherValues(t)
	ctx := context.Background()
	db := seedMultiPathMatch(t, 10000)
	path := db.config.StoragePath
	query := func(ctx context.Context, sql string) *SearchResults {
		t.Helper()
		out, err := db.Query(ctx, sql)
		if err != nil {
			t.Fatalf("%s: %v", sql, err)
		}
		return out
	}
	verify := func(ctx context.Context, id, label string) {
		t.Helper()
		out := query(ctx, "SELECT label FROM mp_vertices WHERE id = '"+id+"'")
		if len(out.Results) != 1 || out.Results[0].Metadata["label"] != label {
			t.Fatalf("%s should have label %q: %#v", id, label, out.Results)
		}
	}
	merge := "MATCH (a {id:'c'}), (b {id:'b'}) MERGE (a)-[r:MULTIPATH_LINK]->(b) ON CREATE SET a.label = 'created', r.note = 'created' ON MATCH SET a.label = 'matched', r.note = 'matched' RETURN a.label AS action, r.note AS note"
	var history uint64
	relationship := "MATCH (a {id:'c'})-[r:MULTIPATH_LINK]->(b {id:'b'}), (b) RETURN r.note AS note"
	for _, want := range []string{"created", "matched"} {
		out := query(ctx, merge)
		if len(out.Results) != 1 || out.Results[0].Metadata["action"] != want || out.Results[0].Metadata["note"] != want {
			t.Fatalf("expected whole-pattern %s, got %#v", want, out.Results)
		}
		out = query(ctx, relationship)
		if out.Total != 1 || out.Results[0].Metadata["note"] != want {
			t.Fatalf("stored relationship should have note %q: %#v", want, out.Results)
		}
		if want == "created" {
			var err error
			history, err = db.LatestCommitLSN(ctx)
			if err != nil {
				t.Fatal(err)
			}
		}
	}
	old, err := db.QueryAtLSN(ctx, history, relationship, nil, nil)
	if err != nil || old.Total != 1 || old.Results[0].Metadata["note"] != "created" {
		t.Fatalf("historical relationship after SET: %#v %v", old, err)
	}
	verify(ctx, "c", "matched")

	epoch, err := db.BeginEpochTx(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer rollbackTestEpoch(t, ctx, epoch)
	tx := epoch.Context(ctx)
	if err := epoch.Savepoint("outer"); err != nil {
		t.Fatal(err)
	}
	query(tx, "MATCH (a {id:'a'}), (b {id:'b'}) WITH a,b SET a.label = 'outer'")
	failed := "MATCH (a {id:'a'}), (b {id:'b'}) SET b.label = 'bad' DELETE a"
	if out, err := db.Query(tx, failed); out != nil || err == nil {
		t.Fatalf("DELETE with incident edges got %#v, %v", out, err)
	}
	verify(tx, "a", "outer")
	verify(tx, "b", "other")
	if err := epoch.RollbackTo("outer"); err != nil {
		t.Fatal(err)
	}
	verify(tx, "a", "first")
	query(tx, "MATCH (a {id:'a'}), (b {id:'b'}) SET a.label = 'committed'")
	query(tx, "MATCH (a {id:'a'})-[r:MULTIPATH_LINK]->(b {id:'b'}), (c {id:'c'}) SET r.note = c.label")
	query(tx, "MATCH (a {id:'b'}), (b {id:'a'}) DETACH DELETE a")
	query(tx, "MATCH (a {id:'a'}), (b {id:'c'}) MERGE (a)-[:MULTIPATH_LINK]->(z:mp_vertices {id:'labeled',label:'other'})")
	if err := epoch.Commit(ctx); err != nil {
		t.Fatal(err)
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	db, err = Open(WithStoragePath(path), WithCypherMultiPathMatch(10000))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	if out := query(ctx, "MATCH (a {id:'a'})-[:MULTIPATH_LINK]->(z:mp_vertices {id:'labeled'}), (a) RETURN z.id AS id"); out.Total != 1 {
		t.Fatalf("grouped MERGE label or relationship missing after reopen: %#v", out.Results)
	}
	verify(ctx, "a", "committed")
	if out := query(ctx, "SELECT id FROM mp_vertices WHERE id = 'b'"); out.Total != 0 {
		t.Fatalf("detached vertex survived reopen: %#v", out.Results)
	}
	if out := query(ctx, "MATCH (a {id:'a'}), (c {id:'c'}) OPTIONAL MATCH (a)-[:MULTIPATH_LINK]->(b {id:'b'}) RETURN b.id AS target"); out.Total != 1 || out.Results[0].Metadata["target"] != nil {
		t.Fatalf("detached edge survived reopen: %#v", out.Results)
	}
}

func TestSQLCypherMergeWithOptionalPrefixAndBudgetRollback(t *testing.T) {
	requireCypherValues(t)
	ctx := context.Background()
	db := seedMultiPathMatch(t, 10000)
	query := "MATCH (a {id:'a'}), (b {id:'b'}) WITH a,b OPTIONAL MATCH (b)-->(missing {id:'missing'}) WITH a,b,coalesce(missing.label,'default') AS tag MERGE (a)-[r:MULTIPATH_LINK]->(b) ON MATCH SET r.note = tag RETURN r.note AS note"
	out, err := db.Query(ctx, query)
	if err != nil || out.Total != 1 || out.Results[0].Metadata["note"] != "default" {
		t.Fatalf("MERGE across WITH and OPTIONAL: %#v %v", out, err)
	}
	reject := "MATCH (a {id:'a'}) OPTIONAL MATCH (b {id:'missing'}) MERGE (a)-[:MULTIPATH_LINK]->(b {id:'forbidden'})"
	if _, err := db.Query(ctx, reject); err == nil {
		t.Fatal("MERGE accepted a null endpoint")
	}
	epoch, err := db.BeginEpochTx(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer rollbackTestEpoch(t, ctx, epoch)
	tx := epoch.Context(ctx)
	// Find the exact threshold using the same query with and without its last
	// assignment. At that threshold the earlier assignment can be staged.
	one := "MATCH (a {id:'a'}), (b {id:'b'}) SET a.label = 'temporary'"
	two := one + ", b.label = 'must roll back'"
	limit := 0
	for budget := 1; budget < 100; budget++ {
		db.config.cypherMultiPathWork = budget
		if err := epoch.Savepoint("probe"); err != nil {
			t.Fatal(err)
		}
		_, queryErr := db.Query(tx, one)
		if err := epoch.RollbackTo("probe"); err != nil {
			t.Fatal(err)
		}
		if err := epoch.ReleaseSavepoint("probe"); err != nil {
			t.Fatal(err)
		}
		if queryErr == nil {
			limit = budget
			break
		}
		if !errors.Is(queryErr, ErrCypherMultiPathWorkBudget) {
			t.Fatal(queryErr)
		}
	}
	if limit == 0 {
		t.Fatal("could not reach the write phase")
	}
	if out, err := db.Query(tx, two); out != nil || !errors.Is(err, ErrCypherMultiPathWorkBudget) {
		t.Fatalf("expected budget failure during writes, got %#v %v", out, err)
	}
	db.config.cypherMultiPathWork = 10000
	out, err = db.Query(tx, "MATCH (a {id:'a'}),(b {id:'b'}) RETURN a.label AS a,b.label AS b")
	if err != nil || out.Total != 1 || out.Results[0].Metadata["a"] != "first" || out.Results[0].Metadata["b"] != "other" {
		t.Fatalf("partial writes after budget failure: %#v %v", out, err)
	}
}

func TestSQLCypherGroupedConcurrentWrite(t *testing.T) {
	requireCypherValues(t)
	db := seedMultiPathMatch(t, 10000)
	ctx := context.Background()
	first, err := db.BeginEpochTx(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer rollbackTestEpoch(t, ctx, first)
	second, err := db.BeginEpochTx(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer rollbackTestEpoch(t, ctx, second)
	if _, err := db.Query(first.Context(ctx), "MATCH (a {id:'a'}), (b {id:'b'}) SET a.label = 'winner'"); err != nil {
		t.Fatal(err)
	}
	if _, err := db.Query(second.Context(ctx), "MATCH (a {id:'a'}), (b {id:'b'}) SET a.label = 'loser', b.label = 'partial'"); err != nil {
		t.Fatal(err)
	}
	if err := first.Commit(ctx); err != nil {
		t.Fatal(err)
	}
	if err := second.Commit(ctx); !errors.Is(err, ErrVersionConflict) {
		t.Fatalf("expected conflict: %v", err)
	}
	out, err := db.Query(ctx, "MATCH (a {id:'a'}), (b {id:'b'}) RETURN a.label AS winner,b.label AS untouched")
	if err != nil || out.Total != 1 || out.Results[0].Metadata["winner"] != "winner" || out.Results[0].Metadata["untouched"] != "other" {
		t.Fatalf("partial concurrent write: %#v %v", out, err)
	}
}

func TestSQLCypherGroupedConcurrentRelationshipWrite(t *testing.T) {
	requireCypherValues(t)
	db := seedMultiPathMatch(t, 10000)
	ctx := context.Background()
	first, err := db.BeginEpochTx(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer rollbackTestEpoch(t, ctx, first)
	second, err := db.BeginEpochTx(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer rollbackTestEpoch(t, ctx, second)
	match := "MATCH (a {id:'a'})-[r:MULTIPATH_LINK]->(b {id:'b'}), (b)"
	if _, err := db.Query(first.Context(ctx), match+" SET r.note = 'winner'"); err != nil {
		t.Fatal(err)
	}
	if _, err := db.Query(second.Context(ctx), match+" SET r.note = 'loser', b.label = 'partial'"); err != nil {
		t.Fatal(err)
	}
	if err := first.Commit(ctx); err != nil {
		t.Fatal(err)
	}
	if err := second.Commit(ctx); !errors.Is(err, ErrGraphWriteConflict) {
		t.Fatalf("expected graph conflict: %v", err)
	}
	out, err := db.Query(ctx, match+" RETURN r.note AS note,b.label AS label")
	if err != nil || out.Total != 1 || out.Results[0].Metadata["note"] != "winner" || out.Results[0].Metadata["label"] != "other" {
		t.Fatalf("partial concurrent write: %#v %v", out, err)
	}
}

func TestSQLCypherGroupedHierarchicalExplain(t *testing.T) {
	requireCypherValues(t)
	db := seedMultiPathMatch(t, 10000)
	ctx := context.Background()
	query := "MATCH (a {id:'a'}), (b {id:'b'}) OPTIONAL MATCH p=(a)-[:MULTIPATH_LINK*1..2]->(b) WITH p UNWIND nodes(p) AS v RETURN v.id AS id"
	out, err := db.Query(ctx, "EXPLAIN ANALYZE "+query)
	if err != nil {
		t.Fatal(err)
	}
	plan := out.Results[0].Metadata[SQLExplainColumn].(SQLExplainPlan)
	if len(plan.Stages) != 4 || plan.Stages[1].Strategy != "optional_match" || len(plan.Stages[1].Paths) != 1 ||
		plan.Stages[1].Paths[0].Strategy != "quantified_dfs" || plan.Stages[1].GraphExpansions == 0 ||
		plan.Stages[3].Strategy != "unwind" || plan.Stages[3].OutputRows != plan.ActualRows {
		t.Fatalf("unexpected grouped explain: %+v", plan)
	}
	out, err = db.Query(ctx, "EXPLAIN ANALYZE "+query)
	if err != nil || !out.Results[0].Metadata[SQLExplainColumn].(SQLExplainPlan).PlanReused {
		t.Fatalf("the repeated grouped plan was not reused: %#v %v", out, err)
	}
	merge := "MATCH (a {id:'c'}), (b {id:'b'}) MERGE (a)-[:MULTIPATH_LINK]->(b) ON CREATE SET a.label = 'wrong'"
	out, err = db.Query(ctx, "EXPLAIN "+merge)
	if err != nil {
		t.Fatal(err)
	}
	plan = out.Results[0].Metadata[SQLExplainColumn].(SQLExplainPlan)
	if plan.Strategy != "graph_grouped_merge" || len(plan.Stages) != 2 || plan.Stages[1].Strategy != "merge" {
		t.Fatalf("merge explain: %+v", plan)
	}
	if _, err := db.Query(ctx, "EXPLAIN ANALYZE "+merge); err == nil {
		t.Fatal("write analyze should be rejected")
	}
	out, err = db.Query(ctx, "SELECT label FROM mp_vertices WHERE id = 'c'")
	if err != nil || out.Total != 1 || out.Results[0].Metadata["label"] != "other" {
		t.Fatalf("EXPLAIN wrote: %#v %v", out, err)
	}
}

func TestSQLReleasedLexerStage3Capability(t *testing.T) {
	var doc parser.QueryDoc
	query := "MATCH p=(a)-[:MULTIPATH_LINK*1..3]->(b), (a) WITH p AS saved OPTIONAL MATCH (c) RETURN saved"
	if err := parser.Parse([]byte(query), &doc); err != nil {
		t.Fatalf("the released lexer must parse Stage 3 grammar: %v", err)
	}
	capability, ok := any(&doc).(interface{ MultiPathMatchOptional(parser.NodeRef) []bool })
	if !ok || len(doc.WithClauses) != 1 {
		t.Fatal("the released lexer must expose Stage 3 clause metadata")
	}
	flags := capability.MultiPathMatchOptional(doc.WithClauses[0].MatchPattern)
	if len(flags) != 1 || !flags[0] {
		t.Fatalf("Stage 3 OPTIONAL MATCH metadata missing: %v", flags)
	}
}
