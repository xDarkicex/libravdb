package libravdb

import (
	"context"
	"testing"

	"github.com/xDarkicex/lexer/parser"
	"github.com/xDarkicex/libravdb/internal/optimizer"
)

func TestTemporalBoundIDFilter(t *testing.T) {
	for _, tc := range []struct {
		predicate string
		value     any
		push      bool
	}{
		{"id = $id", "agent:O'Brien", true},
		{"id = @id", "007", true},
		{"id = $id", int64(7), false},
		{"id = $missing", "x", false},
		{"id = other", "x", false},
		{"other = $id", "x", false},
		{"id = $id OR id = 'other'", "x", false},
		{"id != $id", "x", false},
	} {
		src := []byte("SELECT * FROM VERSIONS OF docs BETWEEN TIMESTAMP $start AND TIMESTAMP $end WHERE " + tc.predicate + " ORDER BY version LIMIT 8")
		var doc parser.QueryDoc
		if err := parser.Parse(src, &doc); err != nil {
			t.Fatal(err)
		}
		params := optimizer.NewParameterSet(map[string]any{"id": tc.value})
		got := temporalStringFilter(context.Background(), src, &doc, &doc.SelectStmts[0], "id", params)
		if (got != nil) != tc.push || got != nil && *got != tc.value {
			t.Errorf("%s (%v): unexpected filter %v", tc.predicate, tc.value, got)
		}
	}
}
