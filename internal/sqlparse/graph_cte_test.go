package sqlparse

import (
	"strings"
	"testing"

	"github.com/xDarkicex/lexer/parser"
)

func TestGraphCTELowering(t *testing.T) {
	const prefix = "WITH seeds AS (SELECT pk FROM docs), paths AS ("
	for _, tc := range []struct {
		body       string
		correlated bool
	}{
		{"MATCH (a {id:seeds.pk}) RETURN a.id AS target", true},
		{"MATCH (a {id:'seeds.pk)'}) RETURN a.id AS target", false},
		{"MATCH (a {id:$1}) RETURN a.id AS target", false},
	} {
		src, _ := LowerGraphQuery([]byte(prefix + tc.body + ") SELECT target FROM paths"))
		if strings.Contains(string(src), "seeds JOIN CALL") != tc.correlated || !strings.Contains(string(src), tc.body) {
			t.Fatalf("bad lowering %s", src)
		}
		if err := Parse(src, new(parser.QueryDoc)); err != nil {
			t.Fatal(err)
		}
	}
	for _, query := range []string{
		"WITH paths AS (SELECT 'MATCH (a)' AS target) SELECT target FROM paths",
		prefix + "MATCH (a) RETURN a.id AS target",
		prefix + "MATCH (a) RETURN a.id AS target, a.kind AS target) SELECT target FROM paths",
	} {
		if got, _ := LowerGraphQuery([]byte(query)); string(got) != query {
			t.Fatalf("unexpected rewrite %q", got)
		}
	}
}

func TestGraphRangeSpans(t *testing.T) {
	const query = "MATCH (a {name:'VERSIONS BETWEEN LSN 1 AND 2'}) VERSIONS BETWEEN LSN $1 AND 42 RETURN a.id"
	h, ok := graphRange([]byte(query), -1)
	if !ok || !strings.Contains(string(h.Select), "VERSIONS BETWEEN LSN 1 AND 2") || string(h.Lower) != "$1" || string(h.Upper) != "42" {
		t.Fatal("incorrect range spans")
	}
}

func TestGraphSelectIsolation(t *testing.T) {
	const correlated = "MATCH (a {id:seeds.pk}) RETURN a.id AS target"
	const plain = "MATCH (b) RETURN b.kind AS kind"
	for range 8 {
		t.Run("worker", func(t *testing.T) {
			t.Parallel()
			for range 50 {
				for _, tc := range []struct{ body, want string }{
					{correlated, "SELECT graph_rows.target FROM seeds JOIN CALL { " + correlated + " } graph_rows ON true"},
					{"MATCH (broken", ""},
					{plain, "SELECT graph_rows.kind FROM CALL { " + plain + " } graph_rows"},
					{"MATCH (b) RETURN b.id AS x, b.kind AS x", ""},
				} {
					got, ok := GraphSelect([]byte(tc.body), "seeds")
					if ok != (tc.want != "") || string(got) != tc.want {
						t.Fatalf("GraphSelect(%q) = %q, %v, want %q", tc.body, got, ok, tc.want)
					}
				}
			}
		})
	}
}
