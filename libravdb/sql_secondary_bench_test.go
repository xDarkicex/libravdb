package libravdb

import "testing"

func BenchmarkSQLSecondary(b *testing.B) {
	db := bmFixture(b, 10000, "plain")
	params := QueryParams{"name": "HandleRequest21", "other": "HandleRequest311", "kind": "func"}
	for _, mode := range []string{"Scan", "Indexed"} {
		if mode == "Indexed" {
			for _, ddl := range []string{"CREATE INDEX by_name ON nodes(name)", "CREATE INDEX by_kind ON nodes(kind)"} {
				if _, err := db.Query(b.Context(), ddl); err != nil {
					b.Fatal(err)
				}
			}
		}
		for _, tc := range []struct {
			name, where string
			n           int
		}{
			{"Equality", "name=$name", 1},
			{"Miss", "name='missing'", 0},
			{"Membership", "name IN ($name,$other,$name)", 2},
			{"Conjunction", "kind=$kind AND name=$name", 1},
			{"Range", "name >= 'HandleRequest9990' AND name < 'HandleRequest9999'", 9},
			{"Dense", "kind=$kind ORDER BY name LIMIT 10", 10},
		} {
			b.Run(mode+"/"+tc.name, func(b *testing.B) {
				q := "SELECT id FROM nodes WHERE " + tc.where
				run := func() {
					r, err := db.QueryWithParams(b.Context(), q, params)
					if err != nil {
						b.Fatal(err)
					}
					if r.Total != tc.n {
						b.Fatalf("%s: %d rows, want %d", q, r.Total, tc.n)
					}
				}
				run()
				b.ReportAllocs()
				for b.Loop() {
					run()
				}
			})
		}
	}
}
