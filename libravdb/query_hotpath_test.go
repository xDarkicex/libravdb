package libravdb

import (
	"context"
	"fmt"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

const liveRankSQL = "SELECT id, RRF(VECTOR_DISTANCE(embedding, $q), FTS_RANK(content, 'invoice')) AS score FROM documents ORDER BY score DESC LIMIT 10"

func seedSQLLiveRank(tb testing.TB, n int) *Database {
	tb.Helper()
	db, err := Open(WithStoragePath(filepath.Join(tb.TempDir(), "rank.db")))
	if err != nil {
		tb.Fatal(err)
	}
	tb.Cleanup(func() { db.Close() })
	col, err := db.CreateCollection(tb.Context(), "documents", WithDimension(3), WithFlat(), WithMetadataSchema(MetadataSchema{"content": StringField}))
	if err != nil {
		tb.Fatal(err)
	}
	entries := make([]VectorEntry, n)
	for i := range entries {
		content := "other"
		if i%2 == 0 {
			content = "invoice"
		}
		entries[i] = VectorEntry{ID: fmt.Sprintf("d%04d", i), Vector: []float32{1, 0, 0}, Metadata: map[string]any{"content": content}}
	}
	if err := col.InsertBatch(tb.Context(), entries); err != nil {
		tb.Fatal(err)
	}
	return db
}

func BenchmarkSQLLiveRRF(b *testing.B) {
	for _, n := range []int{256, 1024} {
		b.Run(fmt.Sprint(n), func(b *testing.B) {
			db := seedSQLLiveRank(b, n)
			params := QueryParams{"q": []float32{1, 0, 0}}
			b.ReportAllocs()
			for b.Loop() {
				res, err := db.QueryWithParams(b.Context(), liveRankSQL, params)
				if err != nil || len(res.Results) != 10 {
					b.Fatalf("result %v error %v", res, err)
				}
			}
		})
	}
}

func TestQueryHotRankVisibility(t *testing.T) {
	db := seedSQLLiveRank(t, 6)
	ctx := t.Context()
	params := QueryParams{"q": []float32{1, 0, 0}}
	check := func(ctx context.Context, sql string, want ...string) {
		t.Helper()
		res, err := db.QueryWithParams(ctx, sql, params)
		if err != nil {
			t.Fatal(err)
		}
		var ids []string
		for _, r := range res.Results {
			ids = append(ids, r.ID)
		}
		if !slices.Equal(ids, want) {
			t.Fatalf("%s got %v want %v", sql, ids, want)
		}
	}
	check(ctx, liveRankSQL, "d0000", "d0002", "d0004", "d0001", "d0003", "d0005")
	check(ctx, strings.Replace(liveRankSQL, "LIMIT 10", "LIMIT 2 OFFSET 1", 1), "d0002", "d0004")
	filtered := strings.Replace(liveRankSQL, " ORDER", " WHERE content='invoice' ORDER", 1)
	check(ctx, filtered, "d0000", "d0002", "d0004")
	tx, err := db.BeginEpochTx(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := tx.Rollback(ctx); err != nil {
			t.Error(err)
		}
	}()
	if err := tx.Delete(ctx, "documents", "d0000"); err != nil {
		t.Fatal(err)
	}
	if err := tx.Insert(ctx, "documents", "extra", []float32{1, 0, 0}, map[string]any{"content": "invoice"}); err != nil {
		t.Fatal(err)
	}
	check(tx.Context(ctx), filtered, "d0002", "d0004", "extra")
	check(ctx, filtered, "d0000", "d0002", "d0004")
	params["lsn"] = tx.SnapshotLSN()
	col, err := db.GetCollection("documents")
	if err != nil {
		t.Fatal(err)
	}
	if err := col.Delete(ctx, "d0002"); err != nil {
		t.Fatal(err)
	}
	check(ctx, strings.Replace(filtered, " FROM documents", " FROM documents AS OF LSN $lsn", 1), "d0000", "d0002", "d0004")
	check(ctx, filtered, "d0000", "d0004")
}

func TestQueryHotCypherMultiplicity(t *testing.T) {
	db := seedMultiPathMatch(t, 10000)
	const query = "MATCH (z), (a) RETURN z.id AS source, a.id AS target ORDER BY source, target"
	res, err := db.Query(t.Context(), query)
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Results) != 9 {
		t.Fatalf("got %d rows", len(res.Results))
	}
	for i, row := range res.Results {
		if row.Metadata["source"] != string("abc"[i/3]) || row.Metadata["target"] != string("abc"[i%3]) {
			t.Fatalf("row %d: %v", i, row)
		}
	}
	res, err = db.Query(t.Context(), "MATCH (z), (a) RETURN z AS vertex")
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Results) != 9 {
		t.Fatal(len(res.Results))
	}
	first := res.Results[0].Metadata["vertex"].(map[string]any)
	first["label"] = "changed"
	for _, r := range res.Results[1:] {
		if r.Metadata["vertex"].(map[string]any)["label"] == "changed" {
			t.Fatal("vertex maps shared between result rows")
		}
	}
}

func TestQueryHotLexicalParity(t *testing.T) {
	for _, query := range []string{"", "invoice", "invoice invoice", "LEASE renewal", "s", "?", "a b c d e f g h i", "a_b", "???"} {
		rank := preparePlainRank(query)
		for _, doc := range []string{"", "invoice invoice invoice", "lease RENEWAL lease", "? S ? ? ?", "a b c d e f g h i j a", "a_b ???"} {
			if got, want := rank.rankPlain(doc), ftsRankText(doc, query, "plain"); got != want {
				t.Fatalf("%q / %q got %v want %v", doc, query, got, want)
			}
		}
	}
}

const graphProduct = "MATCH (a),(b),(c),(d),(e),(f) RETURN a.id AS first, f.id AS last"

func BenchmarkSQLGraphWindows(b *testing.B) {
	db := seedMultiPathMatch(b, 100000)
	for _, tc := range []struct {
		name, suffix string
		count        int
	}{
		{"all", "", 729}, {"page", " LIMIT 10", 10}, {"ordered", " ORDER BY last DESC, first LIMIT 10", 10}, {"distinct", " DISTINCT", 9},
	} {
		b.Run(tc.name, func(b *testing.B) {
			sql := graphProduct + tc.suffix
			if tc.name == "distinct" {
				sql = strings.Replace(graphProduct, "RETURN ", "RETURN DISTINCT ", 1)
			}
			b.ReportAllocs()
			for b.Loop() {
				result, err := db.Query(b.Context(), sql)
				if err != nil {
					b.Fatal(err)
				}
				if len(result.Results) != tc.count {
					b.Fatalf("got %d", len(result.Results))
				}
			}
		})
	}
}

func BenchmarkSQLJoinStream(b *testing.B) {
	db, _ := seedGraphParityFixture(b, 100000)
	for _, tc := range []struct {
		name, join string
		count      int
	}{{"mandatory", "JOIN", 3}, {"optional", "LEFT JOIN", 5}} {
		b.Run(tc.name, func(b *testing.B) {
			params := QueryParams{"q": []float32{0, 1}}
			query := "SELECT d.id AS seed, m.id AS target, VECTOR_DISTANCE(m.vec,$q) AS dist FROM docs d " + tc.join + " MATCH (d)-[:STAGE5_LINK]->(m)"
			b.ReportAllocs()
			for b.Loop() {
				result, err := db.QueryWithParams(b.Context(), query, params)
				if err != nil {
					b.Fatal(err)
				}
				if len(result.Results) != tc.count {
					b.Fatalf("got %d", len(result.Results))
				}
			}
		})
	}
}
