// Command report runs a deterministic, single-client database benchmark.
package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	dbapi "github.com/xDarkicex/libravdb/libravdb"
)

type workload struct {
	subsystem, name, params string
	fixture                 string
	run                     func(int) error
}
type checkedWriter struct {
	w   io.Writer
	err error
}

func (w *checkedWriter) Write(p []byte) (int, error) {
	n, err := w.w.Write(p)
	if err != nil && w.err == nil {
		w.err = err
	}
	return n, err
}

type result struct {
	workload workload
	samples  []int64
	elapsed  time.Duration
	err      error
}

func percentile(s []int64, p float64) float64 {
	if len(s) == 0 {
		return 0
	}
	return float64(s[int(math.Ceil(p*float64(len(s))))-1]) / 1000
}
func command(name string, args ...string) string {
	b, e := exec.Command(name, args...).Output()
	if e != nil {
		return "N/A"
	}
	return strings.TrimSpace(string(b))
}
func clean(s string) string {
	s = strings.ReplaceAll(s, "|", "\\|")
	s = strings.ReplaceAll(s, "\n", " ")
	if strings.TrimSpace(s) == "" {
		return "N/A"
	}
	return s
}
func snapshot(root, platform, path string) map[string]string {
	var c *exec.Cmd
	if platform == "windows" {
		c = exec.Command("powershell", "-NoProfile", "-File", filepath.Join(root, "benchmark", platform, "collect_sysinfo.ps1"), path)
	} else {
		c = exec.Command("sh", filepath.Join(root, "benchmark", platform, "collect_sysinfo.sh"), path)
	}
	b, _ := c.Output()
	m := map[string]string{}
	for _, l := range strings.Split(string(b), "\n") {
		a := strings.SplitN(l, "\t", 2)
		if len(a) == 2 {
			m[a[0]] = strings.TrimSpace(a[1])
		}
	}
	return m
}
func counterDelta(before, after string) string {
	a, b := strings.Fields(before), strings.Fields(after)
	if len(a) < 5 || len(a) != len(b) || a[0] != "cpu" || b[0] != "cpu" {
		return "N/A"
	}
	var total, idle uint64
	for i := 1; i < len(a) && i <= 8; i++ {
		x, e := strconv.ParseUint(a[i], 10, 64)
		if e != nil {
			return "N/A"
		}
		y, e := strconv.ParseUint(b[i], 10, 64)
		if e != nil || y < x {
			return "N/A"
		}
		total += y - x
		if i == 4 || i == 5 {
			idle += y - x
		}
	}
	if total == 0 {
		return "N/A"
	}
	return fmt.Sprintf("%.2f%% busy (including benchmark; CPU counter delta)", 100*float64(total-idle)/float64(total))
}
func ioDelta(before, after string) string {
	parse := func(s string) (uint64, uint64, error) {
		var r, w uint64
		_, e := fmt.Sscanf(s, "read_sectors=%d write_sectors=%d", &r, &w)
		return r, w, e
	}
	a, b, e := parse(before)
	c, d, f := parse(after)
	if e != nil || f != nil || c < a || d < b {
		return "N/A"
	}
	return fmt.Sprintf("read=%d bytes; write=%d bytes (system-wide, 512-byte sectors)", (c-a)*512, (d-b)*512)
}
func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
func run() error {
	count := flag.Int("samples", 20, "samples per workload")
	scale := flag.Int("scale", 32, "fixture records")
	flag.Parse()
	if *count < 1 || *scale < 3 {
		return fmt.Errorf("samples must be positive and scale at least 3")
	}
	root, err := os.Getwd()
	if err != nil {
		return err
	}
	if _, err = os.Stat(filepath.Join(root, "go.mod")); err != nil {
		return fmt.Errorf("run from repository root: %w", err)
	}
	platform := runtime.GOOS
	if platform == "darwin" {
		platform = "mac"
	}
	if platform != "linux" && platform != "mac" && platform != "windows" {
		return fmt.Errorf("unsupported OS: %s", platform)
	}
	dir, err := os.MkdirTemp("", "libravdb-bench-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)
	path := filepath.Join(dir, "fixture.libravdb")
	ctx := context.Background()
	started := time.Now()
	host, _ := os.Hostname()
	sha := command("git", "rev-parse", "HEAD")
	short := command("git", "rev-parse", "--short", "HEAD")
	dirty := command("git", "status", "--porcelain")
	status := "dirty"
	if dirty == "" {
		status = "clean"
	}
	if dirty == "N/A" {
		status = "N/A"
	}
	pre := snapshot(root, platform, dir)
	db, err := dbapi.Open(dbapi.WithStoragePath(path))
	if err != nil {
		return err
	}
	defer db.Close()
	col, err := db.CreateCollection(ctx, "docs", dbapi.WithDimension(3), dbapi.WithMetric(dbapi.L2Distance), dbapi.WithFlat())
	if err != nil {
		return err
	}
	for i := 0; i < *scale; i++ {
		if err = col.Insert(ctx, fmt.Sprintf("n%04d", i), []float32{float32(i), 1, 0}, map[string]interface{}{"category": "fixture", "ordinal": i}); err != nil {
			return err
		}
	}
	for _, sql := range []string{"CREATE GRAPH TABLE nodes (id TEXT PRIMARY KEY, vec VECTOR(3), ordinal BIGINT, category TEXT)", "CREATE EDGE TYPE LINK"} {
		if _, err = db.Query(ctx, sql); err != nil {
			return fmt.Errorf("seed graph: %w", err)
		}
	}
	for i := 0; i < *scale+*count; i++ {
		if _, err = db.Query(ctx, fmt.Sprintf("INSERT INTO nodes (id,vec,ordinal,category) VALUES ('g%04d','[1,0,0]',%d,'fixture')", i, i)); err != nil {
			return fmt.Errorf("seed graph node: %w", err)
		}
	}
	for i := 0; i < *scale-1; i++ {
		if _, err = db.Query(ctx, fmt.Sprintf("INSERT INTO GRAPH_EDGES VALUES ('g%04d','LINK','g%04d')", i, i+1)); err != nil {
			return fmt.Errorf("seed graph edge: %w", err)
		}
	}

	snap, err := db.SnapshotAt(ctx, time.Now().UTC().Add(time.Second))
	if err != nil {
		return err
	}
	defer snap.Close()
	ts := snap.Timestamp.Format(time.RFC3339Nano)
	end := time.Now().UTC().Add(time.Hour).Format(time.RFC3339Nano)
	start := ts
	query := func(sql string) func(int) error { return func(int) error { _, e := db.Query(ctx, sql); return e } }
	workloads := []workload{
		{"Relational", "Point lookup", "id=n0000", fmt.Sprintf("docs=%d", *scale), query("SELECT id FROM docs WHERE id = 'n0000'")},
		{"Relational", "Filtered range scan", "ordinal 0..15", fmt.Sprintf("graph-nodes=%d", *scale+*count), query("SELECT id FROM nodes WHERE ordinal >= 0 AND ordinal < 16")},
		{"Relational", "Write/update", "existing record", fmt.Sprintf("docs=%d", *scale), func(i int) error {
			return col.Update(ctx, "n0000", []float32{0, 1, 0}, map[string]interface{}{"category": "fixture", "ordinal": 0})
		}},
		{"Vector", "Top-K similarity search", "k=5, dim=3", fmt.Sprintf("vectors=%d", *scale), func(int) error { _, e := col.Search(ctx, []float32{1, 1, 0}, 5); return e }},
		{"Vector", "Filtered vector search", "k=5, category=fixture", fmt.Sprintf("graph-nodes=%d", *scale+*count), query("SELECT id, VECTOR_DISTANCE(vec, '[1,1,0]') AS distance FROM nodes WHERE category = 'fixture' ORDER BY distance LIMIT 5")},
		{"Vector", "Insert", "dim=3", fmt.Sprintf("vectors=%d..%d", *scale, *scale+*count-1), func(i int) error {
			return col.Insert(ctx, fmt.Sprintf("vector-%d", i), []float32{1, 2, 3}, map[string]interface{}{"category": "write"})
		}},
		{"Graph", "1-hop traversal", "LINK", fmt.Sprintf("nodes=%d, edges=%d", *scale+*count, *scale-1), query("MATCH (a {id:'g0000'})-[:LINK]->(b) RETURN b.id")},
		{"Graph", "Multi-hop traversal", "LINK, 2 hops", fmt.Sprintf("nodes=%d, edges=%d", *scale+*count, *scale-1), query("MATCH (a {id:'g0000'})-[:LINK*2..2]->(b) RETURN b.id")},
		{"Graph", "Edge write", "LINK", fmt.Sprintf("edges=%d..%d", *scale-1, *scale+*count-2), func(i int) error {
			_, e := db.Query(ctx, fmt.Sprintf("INSERT INTO GRAPH_EDGES VALUES ('g0000','LINK','g%04d')", *scale+i))
			return e
		}},
		{"Temporal", "Point-in-time AS OF", "timestamp snapshot", fmt.Sprintf("docs=%d", *scale), query(fmt.Sprintf("SELECT id FROM docs AS OF TIMESTAMP '%s' WHERE id = 'n0000'", ts))},
		{"Temporal", "Time-range scan", "retained snapshot to future", fmt.Sprintf("graph-nodes=%d", *scale+*count), query(fmt.Sprintf("SELECT id FROM VERSIONS OF nodes BETWEEN TIMESTAMP '%s' AND TIMESTAMP '%s'", start, end))},
		{"Temporal", "Timestamped append", "record with timestamp", fmt.Sprintf("docs=%d", *scale+*count), func(i int) error {
			return col.Insert(ctx, fmt.Sprintf("event-%d", i), []float32{0, 1, 0}, map[string]interface{}{"event_time": int64(i)})
		}},
		{"Hybrid", "Historical vector search", "AS OF + top-k", fmt.Sprintf("docs=%d", *scale), query(fmt.Sprintf("SELECT id, VECTOR_DISTANCE(embedding, '[1,1,0]') AS distance FROM docs AS OF TIMESTAMP '%s' ORDER BY distance LIMIT 5", ts))},
	}
	benchStart := snapshot(root, platform, dir)
	var mu sync.Mutex
	var during []map[string]string
	done := make(chan struct{})
	finished := make(chan struct{})
	go func() {
		defer close(finished)
		ticker := time.NewTicker(time.Second)
		defer ticker.Stop()
		for {
			select {
			case <-done:
				return
			case <-ticker.C:
				s := snapshot(root, platform, dir)
				mu.Lock()
				during = append(during, s)
				mu.Unlock()
			}
		}
	}()
	results := make([]result, 0, len(workloads))
	for _, w := range workloads {
		r := result{workload: w}
		t := startTimer()
		for i := 0; i < *count; i++ {
			one := startTimer()
			e := w.run(i)
			elapsed := elapsedSince(one)
			if elapsed < time.Nanosecond {
				elapsed = time.Nanosecond
			}
			if e != nil {
				r.err = e
				break
			}
			r.samples = append(r.samples, elapsed.Nanoseconds())
		}
		r.elapsed = elapsedSince(t)
		if r.elapsed < time.Nanosecond {
			r.elapsed = time.Nanosecond
		}
		sort.Slice(r.samples, func(i, j int) bool { return r.samples[i] < r.samples[j] })
		results = append(results, r)
	}
	close(done)
	<-finished
	post := snapshot(root, platform, dir)
	duration := time.Since(started)
	size := "N/A"
	if st, e := os.Stat(path); e == nil {
		size = fmt.Sprintf("%d bytes", st.Size())
	}
	outdir := filepath.Join(root, "benchmark", platform, "runs")
	if err = os.MkdirAll(outdir, 0755); err != nil {
		return err
	}
	safe := func(s string) string {
		return strings.Map(func(r rune) rune {
			if r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9' || r == '-' || r == '_' {
				return r
			}
			return '_'
		}, s)
	}
	output := filepath.Join(outdir, fmt.Sprintf("%s_%s_%s.md", started.UTC().Format("20060102T150405.000000000Z"), safe(host), safe(short)))
	f, err := os.OpenFile(output, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0644)
	if err != nil {
		return err
	}
	complete := false
	defer func() {
		if !complete {
			_ = os.Remove(output)
		}
	}()
	w := &checkedWriter{w: f}
	fmt.Fprintf(w, "# Build / DB metadata\n\n- Commit: `%s` (%s)\n- Go: %s; OS/arch: %s/%s\n- Database: LibraVDB, default durability, flat vector index; deterministic fixture at configured scale %d records, dimension 3\n- Samples per workload: %d; concurrency: 1\n\n## System & Contention Snapshot\n\n| Metric | Value |\n|---|---|\n", clean(sha), status, runtime.Version(), runtime.GOOS, runtime.GOARCH, *scale, *count)
	row := func(k, v string) { fmt.Fprintf(w, "| %s | %s |\n", clean(k), clean(v)) }
	row("Timestamp UTC", started.UTC().Format(time.RFC3339Nano))
	row("Timestamp local", started.Format(time.RFC3339Nano))
	row("Total run duration", duration.String())
	row("Hostname", host)
	row("DB path / size", path+" / "+size)
	for _, k := range []string{"OS", "Kernel / architecture", "CPU", "CPU cores / threads", "CPU frequency / governor / EPP", "CPU temperature", "Power / profile", "Memory / swap", "Page faults / pressure", "Disk model", "Filesystem", "Load average", "CPU queue length", "CPU usage", "Top CPU processes", "Top IO processes"} {
		row("Pre-run "+k, pre[k])
	}
	for _, k := range []string{"CPU usage", "Aggregate CPU counters", "Aggregate IO counters"} {
		var vals []string
		for _, s := range during {
			if s[k] != "" && s[k] != "N/A" {
				vals = append(vals, s[k])
			}
		}
		row("During-run "+k, strings.Join(vals, "; "))
	}
	row("During-run aggregate CPU utilization", counterDelta(benchStart["Aggregate CPU counters"], post["Aggregate CPU counters"]))
	row("During-run aggregate IO", ioDelta(benchStart["Aggregate IO counters"], post["Aggregate IO counters"]))
	row("Workload start aggregate CPU counters", benchStart["Aggregate CPU counters"])
	row("Workload start aggregate IO counters", benchStart["Aggregate IO counters"])
	row("Post-run aggregate CPU counters", post["Aggregate CPU counters"])
	row("Post-run aggregate IO counters", post["Aggregate IO counters"])
	fmt.Fprint(w, "\n## Workloads\n\n| Subsystem | Workload/Operation | Scale/Params | Concurrency | Ops/sec | p50 (µs) | p95 (µs) | p99 (µs) | p99.9 (µs) |\n|---|---|---|---:|---:|---:|---:|---:|---:|\n")
	for _, r := range results {
		if r.err != nil {
			fmt.Fprintf(w, "| %s | %s | %s; configured-scale=%d; fixture-start=%s | 1 | N/A | N/A | N/A | N/A | N/A |\n", r.workload.subsystem, r.workload.name, clean(r.workload.params), *scale, clean(r.workload.fixture))
			continue
		}
		fmt.Fprintf(w, "| %s | %s | %s; configured-scale=%d; fixture-start=%s; n=%d | 1 | %.2f | %.3f | %.3f | %.3f | %.3f |\n", r.workload.subsystem, r.workload.name, clean(r.workload.params), *scale, clean(r.workload.fixture), len(r.samples), float64(len(r.samples))/r.elapsed.Seconds(), percentile(r.samples, .5), percentile(r.samples, .95), percentile(r.samples, .99), percentile(r.samples, .999))
	}
	for _, r := range results {
		if r.err != nil {
			fmt.Fprintf(w, "\n- **%s / %s failed:** %s\n", r.workload.subsystem, r.workload.name, clean(r.err.Error()))
		}
	}
	if w.err != nil {
		_ = f.Close()
		return w.err
	}
	if err = f.Sync(); err != nil {
		_ = f.Close()
		return err
	}
	if err = f.Close(); err != nil {
		return err
	}
	complete = true
	fmt.Printf("%s\n", output)
	return nil
}
