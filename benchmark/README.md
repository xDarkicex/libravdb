# Cross-platform benchmark reports

## Memory and throughput baseline

See the [cached label read comparison](memory_label_reads.md) for the follow-up Windows runs.

The [Get latency and page-fault report](memory_get_tail.md) covers the
first eight-reader burst, shorter HNSW tests and storage changes.

See the [HNSW profiling and throughput report](memory_hnsw.md) for the
AVX2 distance changes, paired master comparisons and post-ingest checks.

See the [phase 0 results and method](memory_phase0.md) for the v1.3.0 and
v1.4.1 allocator comparison. From the repository root, use PowerShell 7
to run the paired workload in fresh processes. The runner uses temporary
module files and leaves the checkout's dependency versions intact.

```powershell
./benchmark/run_memory_baseline.ps1 -Pairs 6 -Output memory-baseline.csv
./benchmark/run_memory_baseline.ps1 -LongReads -Pairs 6 -Output memory-long-reads.csv
./benchmark/run_memory_baseline.ps1 -GetBursts -Pairs 6 -Output memory-get-bursts.csv
```

For one measurement with the current dependency on Linux, run

```sh
LIBRAVDB_BASELINE=flat LIBRAVDB_ROWS=100000 go test -v -count=1 -run '^TestMemoryBaseline$' ./benchmark/cmd/report
```

Set `LIBRAVDB_BASELINE_LONG_READS=1` for the longer single-reader confirmation.
The index can be `flat` or `hnsw`. The row count must be a positive multiple
of 1,000. Each JSON line reports one phase. The benchmark is opt-in.

The [post-ingest report](memory_bursts.md) compares master and the working
tree on two consecutive eight-reader Get bursts. Set
`LIBRAVDB_BASELINE_GET_BURSTS=1` with the flat 100,000-row fixture for
one run. The PowerShell runner varies only the memory dependency.

The [read and checkpoint comparison](memory_reads.md) separates the database
changes from the dependency upgrade. To measure API allocations without
per-call latency timers or ID formatting, run

```sh
go test ./benchmark/cmd/report -run '^$' -bench '^BenchmarkOwnedReads$' -benchmem -count=4
```

## Single-client report

[Native Windows 11 results](windows/runs/20261217T073102Z_windows-amd64_fec77822.md) cover all 13 workloads at scale 1,000 with 1,000 samples each.

From the repository root, with Go 1.25.7 and the project's dependencies installed:

```sh
./benchmark/run_bench.sh -samples 20 -scale 32
# Longer runs: ./benchmark/run_bench.sh -samples 10000 -scale 1000
```

On Windows, run `./benchmark/run_bench.ps1 -samples 20 -scale 32` in PowerShell. The entrypoints build and run the Go command. Each run creates a temporary single-file database, seeds deterministic records and edges, and writes a standalone report under `benchmark/<os>/runs/`. The database is removed when the command exits; its path and size are captured in the report. The existing Go benchmark suite and `run_benchmarks.sh` remain separate.

The smoke defaults are intentionally small, single-client measurements, not a capacity comparison. All times are microseconds. Each successful operation is timed individually using Go's monotonic clock; durations below the clock's measurable resolution are reported as 1 ns (0.001 µs). Throughput is completed operations divided by elapsed wall time for that workload. Percentiles use the exact nearest-rank order statistic, rank `ceil(p * N)`, over all recorded samples. No histogram or approximation is used. At 20 samples both p99 and p99.9 are the maximum: use thousands of samples and repeated runs to study tails. A p99 of 100 µs means at least 99% of the measured operations were at or below that sample value; p99.9 describes the slowest 0.1%. These are observations, not guarantees. Durability, fixture size, caching, contention, and hardware affect comparisons.

The snapshot collector is best effort; `N/A` indicates an unavailable tool, counter, permission, or short run without an intermediate sample. Linux aggregate counters are cumulative; compare samples or pre/post values to assess contention. The Windows process CPU counter is cumulative process CPU time, not instantaneous usage. Collection itself can perturb small runs. Workload errors appear below the table with `N/A` measurements. Timing includes API/query execution, but excludes fixture construction. The total duration includes setup and collection.

To add a workload, add an entry to the workload list in `cmd/report/main.go`. Give it a subsystem, operation and parameters, and a function performing one real operation and returning any error. Seed any required deterministic data before the timed section; use unique IDs for repeated writes. Check errors and results as appropriate. Each operation's samples feed the same percentile and throughput calculation. The `-samples` and `-scale` flags control repetitions and initial fixture size. Longer runs retain all raw samples in memory for exact quantiles.
