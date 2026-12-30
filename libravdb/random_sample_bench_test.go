package libravdb

import (
	"math/rand/v2"
	"testing"
)

// Compare the same two projected columns and sample size against fetching
// the eligible population and shuffling it in Go, as a client could before
// ORDER BY RANDOM() was available.
func BenchmarkRandomSample(b *testing.B) {
	db := bmFixture(b, 10000, "plain")
	ctx := b.Context()
	for _, tc := range []struct {
		name, where string
		k           int
	}{
		{"Small", "", 10},
		{"Large", "", 1000},
		{"Filtered", " WHERE name LIKE 'HandleRequest1%'", 10},
	} {
		sql := "SELECT name, qualified_name FROM nodes" + tc.where
		for _, mode := range []string{"ClientShuffle", "Reservoir", "Prepared", "Seeded"} {
			b.Run(tc.name+"/"+mode, func(b *testing.B) {
				params := QueryParams{"k": tc.k}
				sample := sql + " ORDER BY RANDOM() LIMIT $k"
				if mode == "Seeded" {
					sample = sql + " ORDER BY RANDOM(42) LIMIT $k"
				}
				stmt, err := db.Prepare(sample)
				if err != nil {
					b.Fatal(err)
				}
				defer stmt.Close()
				b.ReportAllocs()
				for b.Loop() {
					var r *SearchResults
					switch mode {
					case "ClientShuffle":
						r, err = db.Query(ctx, sql)
						if err == nil && len(r.Results) >= tc.k {
							rand.Shuffle(len(r.Results), func(i, j int) { r.Results[i], r.Results[j] = r.Results[j], r.Results[i] })
							r.Results = r.Results[:tc.k]
						}
					case "Reservoir":
						r, err = db.QueryWithParams(ctx, sample, params)
					case "Prepared", "Seeded":
						r, err = stmt.Execute(ctx, params)
					}
					if err != nil || len(r.Results) != tc.k {
						b.Fatalf("sample: %v", err)
					}
				}
			})
		}
	}
}
