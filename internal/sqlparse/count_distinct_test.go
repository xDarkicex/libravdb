package sqlparse

import (
	"testing"

	"github.com/xDarkicex/lexer/parser"
)

func BenchmarkDistinctParse(b *testing.B) {
	for _, tc := range []struct{ name, q string }{
		{"ordinary", "SELECT COUNT(target) FROM events"},
		{"distinct", "SELECT COUNT(DISTINCT target) FROM events"},
	} {
		b.Run(tc.name, func(b *testing.B) {
			src := []byte(tc.q)
			var err error
			for b.Loop() {
				err = Parse(src, new(parser.QueryDoc))
			}
			if err != nil {
				b.Fatal(err)
			}
		})
	}
}

func TestDistinctCountOffsets(t *testing.T) {
	var doc parser.QueryDoc
	for _, q := range []string{
		"SELECT count( distinct p.target ),COUNT(*),CoUnT(DisTinct hops) FROM events p WHERE p.target=$1",
		"WITH c AS (SELECT COUNT(DISTINCT target) AS n FROM events) SELECT COUNT(*), COUNT(DISTINCT n) FROM c",
	} {
		src := []byte(q)
		if err := Parse(src, &doc); err != nil {
			t.Fatal(err)
		}
		if string(src) != q || len(doc.AggregateExprs) != 3 {
			t.Fatal(q, doc.AggregateExprs)
		}
		for i, a := range doc.AggregateExprs {
			if a.Distinct != (i != 1) {
				t.Fatalf("%s aggregate %d: %+v", q, i, a)
			}
		}
		if len(doc.SelectStmts) == 1 {
			id := doc.Identifiers[doc.AggregateExprs[0].Expr.ID]
			if string(src[id.QualStart:id.QualEnd]) != "p" || string(src[id.Start:id.End]) != "target" {
				t.Fatal(id)
			}
		}
	}
	if err := Parse([]byte("SELECT COUNT(target) FROM events WHERE target='COUNT(DISTINCT x)'"), &doc); err != nil || doc.AggregateExprs[0].Distinct {
		t.Fatal(err)
	}
}
func TestDistinctCountRejectInvalid(t *testing.T) {
	for _, q := range []string{"COUNT(DISTINCT *)", "COUNT(DISTINCT)", "COUNT(DISTINCT target,hops)", "COUNT(DISTINCT target) OVER ()", "COUNT(DISTINCT DISTINCT target)", "SUM(DISTINCT target)"} {
		if err := Parse([]byte("SELECT "+q+" FROM events"), new(parser.QueryDoc)); err == nil {
			t.Fatalf("accepted %s", q)
		}
	}
}
