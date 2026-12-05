package libravdb

import (
	"context"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/xDarkicex/libravdb/internal/optimizer"
)

// BenchmarkScanWriterWait measures the time to update a record after a live
// scan has entered its first borrowed-record callback. The control includes
// ordinary update and WAL cost. The scan case includes the reader's lock hold,
// scheduler effects, and those same write costs; compare distributions across
// repeated runs rather than interpreting their difference as pure lock time.
func BenchmarkScanWriterWait(b *testing.B) {
	for _, concurrentScan := range []bool{false, true} {
		name := "uncontended"
		if concurrentScan {
			name = "during_scan"
		}
		b.Run(name, func(b *testing.B) { benchmarkScanWriterWait(b, concurrentScan) })
	}
}

func benchmarkScanWriterWait(b *testing.B, concurrentScan bool) {
	ctx := context.Background()
	col, text := setupScanWriterWait(b, ctx)
	var total time.Duration
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		var ready, proceed chan struct{}
		var done chan error
		if concurrentScan {
			ready, proceed, done = startWriterWaitScan(ctx, col)
			<-ready
		}
		start := time.Now()
		if concurrentScan {
			close(proceed)
		}
		err := col.Update(ctx, "doc-0000", nil, map[string]interface{}{"content": text})
		total += time.Since(start)
		if err != nil {
			b.Fatal(err)
		}
		if concurrentScan {
			if err := <-done; err != nil {
				b.Fatal(err)
			}
		}
	}
	b.ReportMetric(float64(total.Nanoseconds())/float64(b.N), "writer-ns/op")
}

func setupScanWriterWait(b *testing.B, ctx context.Context) (*Collection, string) {
	b.Helper()
	db, err := Open(WithStoragePath(b.TempDir()+"/writer-wait.libravdb"), WithMetrics(false))
	if err != nil {
		b.Fatal(err)
	}
	b.Cleanup(func() {
		if err := db.Close(); err != nil {
			b.Error(err)
		}
	})
	col, err := db.CreateCollection(ctx, "documents", WithMetadataOnly(), WithMetadataSchema(MetadataSchema{"content": StringField}))
	if err != nil {
		b.Fatal(err)
	}
	text := strings.Repeat("durable lexical scan content ", 1024)
	tx, err := db.BeginEpochTx(ctx)
	if err != nil {
		b.Fatal(err)
	}
	for i := 0; i < 256; i++ {
		if err := tx.Insert(ctx, "documents", fmt.Sprintf("doc-%04d", i), nil, map[string]interface{}{"content": text}); err != nil {
			b.Fatal(err)
		}
	}
	if err := tx.Commit(ctx); err != nil {
		b.Fatal(err)
	}
	return col, text
}

func startWriterWaitScan(ctx context.Context, col *Collection) (chan struct{}, chan struct{}, chan error) {
	ready, proceed, done := make(chan struct{}), make(chan struct{}), make(chan error, 1)
	go func() {
		first := true
		matches := 0
		predicate := prepareFTSPredicates([]optimizer.FTSPredicate{{Query: "missing", QueryMode: "plain", Config: "simple"}})[0]
		err := col.scanReadOnly(ctx, func(record Record) error {
			if first {
				first = false
				close(ready)
				<-proceed
			}
			if predicate.matches(record.Metadata["content"].(string)) {
				matches++
			}
			return nil
		})
		if err == nil && matches != 0 {
			err = fmt.Errorf("unexpected matches: %d", matches)
		}
		done <- err
	}()
	return ready, proceed, done
}
