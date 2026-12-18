package libravdb

import (
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

var metricsVector = []float32{1, 2, 3, 4}

func metricsFixture(t testing.TB, opts ...Option) (*Database, *Collection) {
	t.Helper()
	db, err := Open(append([]Option{WithStoragePath(":memory:metrics")}, opts...)...)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	c, err := db.CreateCollection(t.Context(), "vectors", WithDimension(4), WithFlat())
	if err != nil {
		t.Fatal(err)
	}
	if err = c.Insert(t.Context(), "a", metricsVector, nil); err != nil {
		t.Fatal(err)
	}
	return db, c
}

func TestOperationMetrics(t *testing.T) {
	for _, opts := range [][]Option{nil, {WithMetrics(false)}} {
		db, _ := metricsFixture(t, opts...)
		if db.metrics != nil || db.Metrics() != (MetricsSnapshot{}) {
			t.Fatal("metrics should be disabled")
		}
	}
	db, c := metricsFixture(t, WithMetrics(true))
	other, _ := metricsFixture(t, WithMetrics(true))
	ctx := t.Context()
	var wg sync.WaitGroup
	var elapsed atomic.Int64
	for range 16 {
		wg.Go(func() {
			result, err := c.Search(ctx, metricsVector, 1)
			if err != nil {
				t.Error(err)
				return
			}
			elapsed.Add(int64(result.Took))
			_ = db.Metrics()
		})
	}
	wg.Wait()
	before := db.Metrics()
	tx, err := db.BeginTx(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if err = tx.Upsert(ctx, "vectors", "a", metricsVector, nil); err != nil {
		t.Fatal(err)
	}
	if err = tx.Commit(ctx); err != nil {
		t.Fatal(err)
	}
	tx, err = db.BeginTx(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if err = tx.Rollback(ctx); err != nil {
		t.Fatal(err)
	}
	m := db.Metrics()
	if before.TxBegins != 0 || m.VectorInserts != 1 || m.SearchQueries != 16 || m.SearchDuration != time.Duration(elapsed.Load()) || m.TxBegins != 2 || m.TxCommits != 1 || m.TxCommitOps != 1 || m.TxRollbacks != 1 {
		t.Fatalf("unexpected metrics %+v", m)
	}
	if got := other.Metrics(); got != (MetricsSnapshot{VectorInserts: 1}) {
		t.Fatalf("shared metrics %+v", got)
	}
}

func BenchmarkOperationMetrics(b *testing.B) {
	for _, op := range []string{"Search", "Upsert", "TxUpsert"} {
		for _, mode := range []string{"off", "on"} {
			b.Run(op+"/"+mode, func(b *testing.B) {
				db, c := metricsFixture(b, WithMetrics(mode == "on"))
				ctx := b.Context()
				b.ReportAllocs()
				for b.Loop() {
					var err error
					switch op {
					case "Search":
						_, err = c.Search(ctx, metricsVector, 1)
					case "Upsert":
						err = c.Upsert(ctx, "a", metricsVector, nil)
					case "TxUpsert":
						var tx Tx
						tx, err = db.BeginTx(ctx)
						if err == nil {
							err = tx.Upsert(ctx, "vectors", "a", metricsVector, nil)
						}
						if err == nil {
							err = tx.Commit(ctx)
						}
					}
					if err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
