package libravdb

import (
	"context"
	"fmt"
	"sort"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

// BenchmarkPublicScanWriter measures end-to-end Update latency with an ongoing
// public SQL full-text scan. Reported percentiles describe each benchmark run,
// including storage and scheduling, not just the time waiting on the scan lock.
func BenchmarkPublicScanWriter(b *testing.B) {
	for _, scan := range []bool{false, true} {
		name := "uncontended"
		if scan {
			name = "during_sql_scan"
		}
		b.Run(name, func(b *testing.B) { benchmarkPublicScanWriter(b, scan) })
	}
}

func benchmarkPublicScanWriter(b *testing.B, scan bool) {
	ctx := context.Background()
	db, col, text := setupPublicScanWriter(b, ctx)
	var done chan scanBenchmarkResult
	var active atomic.Bool
	if scan {
		done = startPublicBenchmarkScan(db, &active)
	}
	samples := make([]int64, 0, b.N)
	b.ResetTimer()
	samples, writeErr := collectPublicWriterSamples(ctx, col, text, b.N, scan, &active, samples)
	if scan {
		reportPublicScan(b, <-done)
	}
	b.StopTimer()
	if writeErr != nil {
		b.Fatal(writeErr)
	}
	reportPublicWriterSamples(b, samples)
}

func collectPublicWriterSamples(ctx context.Context, col *Collection, text string, count int, scan bool, active *atomic.Bool, samples []int64) ([]int64, error) {
	var writeErr error
	for i := 0; i < count; i++ {
		include := !scan || active.Load()
		start := time.Now()
		writeErr = col.Update(ctx, "doc-0000", nil, map[string]interface{}{"content": text})
		elapsed := time.Since(start).Nanoseconds()
		if include {
			samples = append(samples, elapsed)
		}
		if writeErr != nil {
			break
		}
	}
	return samples, writeErr
}

func reportPublicScan(b *testing.B, result scanBenchmarkResult) {
	b.Helper()
	if result.err != nil || result.count == 0 {
		b.Fatalf("scan count %d: %v", result.count, result.err)
	}
	b.ReportMetric(float64(result.count), "scans/run")
}

func reportPublicWriterSamples(b *testing.B, samples []int64) {
	b.Helper()
	if b.N >= 100 && len(samples) < 20 {
		b.Fatalf("insufficient writer samples during active query: %d", len(samples))
	}
	if len(samples) == 0 {
		return
	}
	b.ReportMetric(float64(len(samples)), "writer-samples/run")
	sort.Slice(samples, func(i, j int) bool { return samples[i] < samples[j] })
	b.ReportMetric(float64(samples[(len(samples)-1)*50/100]), "writer-p50-ns")
	b.ReportMetric(float64(samples[(len(samples)-1)*95/100]), "writer-p95-ns")
	b.ReportMetric(float64(samples[(len(samples)-1)*99/100]), "writer-p99-ns")
}

func setupPublicScanWriter(b *testing.B, ctx context.Context) (*Database, *Collection, string) {
	b.Helper()
	db, err := Open(WithStoragePath(b.TempDir()+"/sql-writer.libravdb"), WithMetrics(false))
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
	return db, col, text
}

type scanBenchmarkResult struct {
	count int
	err   error
}

func startPublicBenchmarkScan(db *Database, active *atomic.Bool) chan scanBenchmarkResult {
	ready, done := make(chan struct{}, 1), make(chan scanBenchmarkResult, 1)
	go func() {
		result := scanBenchmarkResult{}
		for result.count < 16 {
			active.Store(true)
			query, err := db.Query(context.Background(), "SELECT id FROM documents WHERE to_tsvector('simple', content) @@ plainto_tsquery('simple', 'missing')")
			active.Store(false)
			if err != nil {
				result.err = err
				break
			}
			if len(query.Results) != 0 {
				result.err = fmt.Errorf("unexpected matches: %d", len(query.Results))
				break
			}
			result.count++
			if result.count == 1 {
				ready <- struct{}{}
			}
		}
		select {
		case ready <- struct{}{}:
		default:
		}
		done <- result
	}()
	<-ready
	return done
}
