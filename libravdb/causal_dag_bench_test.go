package libravdb

import (
	"fmt"
	"strings"
	"testing"
)

func BenchmarkDependencyDAG(b *testing.B) {
	for _, shape := range []string{"chain", "fan", "diamond", "isolated"} {
		b.Run(shape, func(b *testing.B) {
			var rows []virtualSQLRow
			add := func(i, j int) {
				rows = append(rows, virtualSQLRow{Values: map[string]any{"cause_id": fmt.Sprint(i), "event_id": fmt.Sprint(j)}})
			}
			want := 1024
			for i := range 1024 {
				switch shape {
				case "chain":
					add(i, i+1)
				case "fan":
					add(0, i+1)
				case "diamond":
					add(0, i+1)
					add(i+1, 1025)
					want = 1025
				case "isolated":
					add(i*2, i*2+1)
					want = 1
				}
			}
			b.ReportAllocs()
			for b.Loop() {
				out, err := causalDAG(b.Context(), rows, "0", ampleWork())
				if err != nil || len(out) != want {
					b.Fatalf("rows %d err %v", len(out), err)
				}
				if shape == "diamond" && out[1024].Values["path_count"] != int64(1024) {
					b.Fatal("lost paths")
				}
			}
		})
	}
}
func TestDependencyDAGOverflow(t *testing.T) {
	var rows []virtualSQLRow
	edge := func(src, dst string) {
		rows = append(rows, virtualSQLRow{Values: map[string]any{"cause_id": src, "event_id": dst}})
	}
	last := "root"
	for i := range 63 {
		a, b, c := fmt.Sprintf("a%d", i), fmt.Sprintf("b%d", i), fmt.Sprintf("c%d", i)
		edge(last, a)
		edge(last, b)
		edge(a, c)
		edge(b, c)
		last = c
	}
	got, err := causalDAG(t.Context(), rows[:len(rows)-4], "root", ampleWork())
	if err != nil || len(got) != 186 || got[185].Values["path_count"] != int64(1)<<62 {
		t.Fatalf("invalid count near overflow: %v", err)
	}
	if out, err := causalDAG(t.Context(), rows, "root", ampleWork()); err == nil || !strings.Contains(err.Error(), "exceeds BIGINT") || out != nil {
		t.Fatalf("expected overflow with no partial results: %v", err)
	}
}
