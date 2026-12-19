//go:build windows || linux

package main

import (
	"context"
	"encoding/json"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"runtime"
	"runtime/metrics"
	"sort"
	"strconv"
	"sync"
	"testing"

	dbapi "github.com/xDarkicex/libravdb/libravdb"
)

// BenchmarkOwnedReads isolates API allocations from ID formatting and
// per-call latency sampling. Each operation returns caller-owned payloads.
func BenchmarkOwnedReads(b *testing.B) {
	ctx := b.Context()
	db, err := dbapi.Open(dbapi.WithStoragePath(filepath.Join(b.TempDir(), "reads.db")))
	if err != nil {
		b.Fatal(err)
	}
	defer func() {
		if err := db.Close(); err != nil {
			b.Error(err)
		}
	}()
	c, err := db.CreateCollection(ctx, "docs", dbapi.WithFlat(), dbapi.WithDimension(128),
		dbapi.WithMetric(dbapi.L2Distance), dbapi.WithIndexedFields("bucket"))
	if err != nil {
		b.Fatal(err)
	}
	entries := make([]dbapi.VectorEntry, 10000)
	for i := range entries {
		vector := make([]float32, 128)
		vector[0] = float32(i)
		entries[i] = dbapi.VectorEntry{ID: strconv.Itoa(i), Vector: vector, Metadata: map[string]any{"bucket": strconv.Itoa(i % 100)}}
	}
	if err := c.InsertBatch(ctx, entries); err != nil {
		b.Fatal(err)
	}
	if _, err := c.ListByMetadata(ctx, "bucket", "1"); err != nil {
		b.Fatal(err)
	}
	b.Run("Get", func(b *testing.B) {
		b.ReportAllocs()
		i := 0
		for b.Loop() {
			id := entries[i].ID
			row, err := c.Get(ctx, id)
			if err != nil || row.ID != id || len(row.Vector) != 128 {
				b.Fatalf("Get %s: %v", id, err)
			}
			i = (i + 7919) % len(entries)
		}
	})
	b.Run("Metadata", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			rows, err := c.ListByMetadata(ctx, "bucket", "1")
			if err != nil || len(rows) != 100 {
				b.Fatalf("metadata returned %d rows: %v", len(rows), err)
			}
		}
	})
	b.Run("Filtered", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			rows, err := c.Query(ctx).WithVector(entries[0].Vector).Eq("bucket", "1").Limit(10).Execute()
			if err != nil || len(rows.Results) != 1 || rows.Results[0].ID != "1" {
				b.Fatalf("unexpected filtered results: %v, %v", rows, err)
			}
		}
	})
}

// Run one fixture per process so peak working set includes only this index.
func TestMemoryBaseline(t *testing.T) {
	index := os.Getenv("LIBRAVDB_BASELINE")
	if index == "" {
		t.Skip("set LIBRAVDB_BASELINE to flat or hnsw")
	}
	rows, err := strconv.Atoi(os.Getenv("LIBRAVDB_ROWS"))
	if err != nil || rows < 1000 || rows%1000 != 0 {
		t.Fatal("LIBRAVDB_ROWS must be a positive multiple of 1000")
	}
	opt := dbapi.WithFlat()
	switch index {
	case "flat":
	case "hnsw":
		opt = dbapi.WithHNSW(16, 100, 64)
	default:
		t.Fatal("unknown index", index)
	}
	ctx := context.Background()
	db, err := dbapi.Open(dbapi.WithStoragePath(filepath.Join(t.TempDir(), "baseline.db")))
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := db.Close(); err != nil {
			t.Error(err)
		}
	}()
	c, err := db.CreateCollection(ctx, "docs", dbapi.WithDimension(128), dbapi.WithMetric(dbapi.L2Distance), dbapi.WithIndexedFields("bucket"), opt)
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewSource(42))
	vector := func() []float32 {
		v := make([]float32, 128)
		for i := range v {
			v[i] = rng.Float32()
		}
		return v
	}
	queries := make([][]float32, 256)
	for i := range queries {
		queries[i] = vector()
	}
	run := func(name string, n, workers, units int, fn func(int) error) {
		t.Helper()
		measureBaseline(t, baseline{Index: index, Rows: rows, Phase: name, Workers: workers, Calls: n, Units: units}, fn)
	}
	run("ingest", rows/1000, 1, 1000, func(i int) error {
		batch := make([]dbapi.VectorEntry, 1000)
		for j := range batch {
			id := i*1000 + j
			batch[j] = dbapi.VectorEntry{ID: strconv.Itoa(id), Vector: vector(), Metadata: map[string]any{"bucket": strconv.Itoa(id % 100)}}
		}
		return c.InsertBatch(ctx, batch)
	})
	if got := c.Stats(ctx).LiveRecordCount; got != rows {
		t.Fatalf("loaded %d, want %d", got, rows)
	}
	lookup := func(i int) error {
		records, err := c.ListByMetadata(ctx, "bucket", strconv.Itoa(i%100))
		if err != nil {
			return err
		}
		if len(records) != rows/100 {
			return fmt.Errorf("bucket returned %d records", len(records))
		}
		return nil
	}
	search := func(i int) error {
		res, err := c.Search(ctx, queries[i%256], 10)
		if err != nil {
			return err
		}
		if len(res.Results) != 10 {
			return fmt.Errorf("got %d hits", len(res.Results))
		}
		return nil
	}
	filter := func(i int) error {
		r, err := c.Query(ctx).WithVector(queries[i%256]).Eq("bucket", "1").Limit(10).Execute()
		if err != nil {
			return err
		}
		for _, hit := range r.Results {
			if hit.Metadata["bucket"] != "1" {
				return fmt.Errorf("invalid filter result %s", hit.ID)
			}
		}
		return nil
	}
	for i := range 16 {
		for _, fn := range []func(int) error{lookup, search, filter} {
			if err := fn(i); err != nil {
				t.Fatal(err)
			}
		}
	}
	// Longer read-only confirmation keeps setup and warmup identical.
	readScale := 1
	if os.Getenv("LIBRAVDB_BASELINE_LONG_READS") == "1" {
		readScale = 10
	}
	get := func(i int) error {
		id := strconv.Itoa(i * 7919 % rows)
		record, err := c.Get(ctx, id)
		if err != nil {
			return err
		}
		if record.ID != id || len(record.Vector) != 128 {
			return fmt.Errorf("invalid record for %s", id)
		}
		return nil
	}
	// Avoid the normal metadata and serial Get phases before the burst.
	// Both phases have the same fixture, read order and worker count.
	if os.Getenv("LIBRAVDB_BASELINE_GET_BURSTS") == "1" {
		run("get-first", 1_000_000, 8, 1, get)
		run("get-repeat", 1_000_000, 8, 1, get)
		return
	}
	run("metadata", 1000*readScale, 1, 1, lookup)
	run("get", 100000*readScale, 1, 1, get)
	if readScale > 1 {
		return
	}
	run("get", 100000, 8, 1, get)
	n := 2000
	if index == "flat" {
		n = max(200, 10000000/rows)
	}
	run("top10", n, 1, 1, search)
	run("top10", n*2, 8, 1, search)
	run("filtered", n, 1, 1, filter)
	update := func(i int) error {
		return c.Update(ctx, strconv.Itoa(i%100), queries[i%256], map[string]any{"bucket": strconv.Itoa(i % 100)})
	}
	run("update", 500, 1, 1, update)
	// Workers stride by ten. Worker zero writes and the other nine read.
	run("mixed", 5000, 10, 1, func(i int) error {
		if i%10 == 0 {
			return update(i / 10)
		}
		return get(i)
	})
	runtime.KeepAlive(c)
}

type baseline struct {
	Faults, FreeHeapBefore, FreeHeapAfter                               uint64
	Index, Phase                                                        string
	Rows, Workers, Calls, Units                                         int
	Throughput, P50us, P95us, P99us                                     float64
	Bytes, Allocs, PauseNS, LiveBytes, Objects, ScanBytes, RSS, PeakRSS uint64
	Cycles                                                              uint32
	GCCPUSeconds                                                        float64
}

func measureBaseline(t *testing.T, r baseline, fn func(int) error) {
	t.Helper()
	samples := make([]int64, r.Calls)
	m := []metrics.Sample{{Name: "/cpu/classes/gc/total:cpu-seconds"}, {Name: "/gc/scan/heap:bytes"}, {Name: "/gc/heap/live:bytes"}}
	var before, after runtime.MemStats
	var wg sync.WaitGroup
	start := make(chan struct{})
	for w := range r.Workers {
		wg.Go(func() {
			<-start
			for i := w; i < r.Calls; i += r.Workers {
				s := startTimer()
				err := fn(i)
				samples[i] = elapsedSince(s).Nanoseconds()
				if err != nil {
					t.Error(err)
					return
				}
			}
		})
	}
	runtime.GC()
	metrics.Read(m)
	cpu := m[0].Value.Float64()
	runtime.ReadMemStats(&before)
	faults := pageFaults(t)
	s := startTimer()
	close(start)
	wg.Wait()
	elapsed := elapsedSince(s)
	// Subtract at the native counter width (32 bits on Windows).
	r.Faults = uint64(pageFaults(t) - faults)
	runtime.ReadMemStats(&after)
	r.FreeHeapBefore = before.HeapIdle - before.HeapReleased
	r.FreeHeapAfter = after.HeapIdle - after.HeapReleased
	metrics.Read(m)
	if t.Failed() {
		t.FailNow()
	}
	r.GCCPUSeconds = m[0].Value.Float64() - cpu
	r.Cycles = after.NumGC - before.NumGC
	r.PauseNS = after.PauseTotalNs - before.PauseTotalNs
	r.Bytes = after.TotalAlloc - before.TotalAlloc
	r.Allocs = after.Mallocs - before.Mallocs
	r.Throughput = float64(r.Calls*r.Units) / elapsed.Seconds()
	sort.Slice(samples, func(i, j int) bool { return samples[i] < samples[j] })
	r.P50us, r.P95us, r.P99us = percentile(samples, .50), percentile(samples, .95), percentile(samples, .99)
	runtime.GC()
	metrics.Read(m)
	runtime.ReadMemStats(&after)
	r.LiveBytes = m[2].Value.Uint64()
	r.Objects = after.HeapObjects
	r.ScanBytes = m[1].Value.Uint64()
	r.RSS, r.PeakRSS = residentBytes(t)
	if err := json.NewEncoder(os.Stdout).Encode(r); err != nil {
		t.Fatal(err)
	}
}
