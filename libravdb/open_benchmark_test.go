package libravdb

import (
	"path/filepath"
	"testing"
)

// BenchmarkOpenExisting excludes fixture creation and Close, which can
// otherwise mask the cost of restoring persisted collections.
func BenchmarkOpenExisting(b *testing.B) {
	for _, tc := range []struct {
		name string
		cfg  restartBenchConfig
	}{
		{"Empty", restartBenchConfig{}},
		{"Flat", restartBenchConfig{dim: 128, count: 1000, indexType: Flat}},
		{"HNSW", restartBenchConfig{dim: 128, count: 1000, indexType: HNSW}},
	} {
		b.Run(tc.name, func(b *testing.B) {
			path := filepath.Join(b.TempDir(), "open.libravdb")
			if tc.cfg.count == 0 {
				db, err := Open(WithStoragePath(path))
				if err != nil {
					b.Fatal(err)
				}
				if err := db.Close(); err != nil {
					b.Fatal(err)
				}
			} else {
				createAndCompact(b, b.Context(), path, tc.cfg)
			}
			b.ReportAllocs()
			for b.Loop() {
				db, err := Open(WithStoragePath(path))
				if err != nil {
					b.Fatal(err)
				}
				b.StopTimer()
				if err := db.Close(); err != nil {
					b.Fatal(err)
				}
				b.StartTimer()
			}
		})
	}
}
