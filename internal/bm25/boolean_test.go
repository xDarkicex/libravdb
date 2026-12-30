package bm25

import (
	"maps"
	"strings"
	"testing"
)

func TestBoolean(t *testing.T) {
	x := New([]string{"body"}, Options{"simple", []float64{1}})
	for i, s := range []string{"apple pear", "apple plum", "plum", "pear", "and", ""} {
		x.Add(uint32(i), "", map[string]any{"body": s})
	}
	for q, want := range map[string]string{"apple AND pear OR plum": "012", "apple AND (pear OR plum)": "01", "app* NOT plum": "0", "apple & !pear": "1", "NOT (apple | pear)": "245", "NOT NOT plum": "12", "\"and\"": "4", "(pear plum) AND NOT apple": "23", "apple AND NOT apple": ""} {
		got, err := x.Scores(t.Context(), q)
		if err != nil {
			t.Fatal(q, err)
		}
		for i := range 6 {
			if _, ok := got[uint32(i)]; ok != strings.ContainsRune(want, rune('0'+i)) {
				t.Fatalf("%s got %v", q, got)
			}
		}
	}
	for _, q := range []string{"apple AND", "()", "(apple", "apple)", "NOT", "apple OR OR pear", strings.Repeat("NOT ", 70) + "pear"} {
		if _, err := x.Scores(t.Context(), q); err == nil {
			t.Errorf("accepted %q", q)
		}
	}
	a, _ := x.Scores(t.Context(), "apple")
	b, _ := x.Scores(t.Context(), "apple OR apple OR (pear AND plum)")
	if !maps.Equal(a, b) {
		t.Fatal(a, b)
	}
}
