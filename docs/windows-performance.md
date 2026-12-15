# Windows storage and HNSW benchmarks

Baseline commit `bc27f28` adds the benchmarks to Windows support commit
`1673d7a`. Run the same command on the baseline and the performance branch
on an idle machine, with the same temporary drive and Go version.

```powershell
go test -run '^$' -bench 'BenchmarkStoreIO|BenchmarkBuild(Raw|Compressed)Mapping' -benchmem -benchtime=500ms -count=5 -cpu=8 ./internal/storage/singlefile ./internal/index/hnsw
```

Median times from five samples per configuration on Windows amd64, Intel
Core Ultra 5 236V, Go 1.27.5, CGO disabled. Each change was measured against
the prior implementation of that operation.

| Operation | Before | After | Before and after allocations/op |
| --- | ---: | ---: | ---: |
| Unchanged database refresh | 32.825 µs | 18.510 µs | 4 → 1 |
| Checkpointed WAL scan | 2.893 ms | 0.168 ms | 2058 → 1290 |
| Raw HNSW mapping | 134.211 ms | 13.879 ms | 65554 → 19 |
| Compressed HNSW mapping | 3.985 ms | 0.788 ms | 11 → 13 |

The replay fixture inserts 256 vectors of dimension 128 and repeatedly
scans the same log with all records covered by a checkpoint. It measures
warm reads, checksums and decoding, excluding index rebuild and cold disk
latency. A 64 KiB reader took 0.163 ms and allocated about 320 KB per
operation. The final 16 KiB reader also reuses buffered bytes across small
gaps and allocated about 271 KB, versus 267 KB at baseline.

Mapping builds use 512 vectors of dimension 128 or synthetic one-byte
codes. The compressed buffer adds about 0.5 KiB per build on this fixture.
The measurements include mapping and cleanup. They do not measure search
throughput, concurrent writes, or end-to-end database startup.

## Second pass

Use `b60c5e3` for the second baseline. Run each filter separately with
the same flags on both revisions.

```powershell
go test -run '^$' -bench 'BenchmarkWALInsertConcurrent/^durable' -benchmem -benchtime=500ms -count=5 -cpu=8 ./internal/storage/singlefile
go test -run '^$' -bench 'BenchmarkStoreIO/(CompactScan|ReplayCheckpointed)' -benchmem -benchtime=500ms -count=5 -cpu=8 ./internal/storage/singlefile
go test -run '^$' -bench 'BenchmarkStoreIO/(CommitLock|Refresh)' -benchmem -benchtime=500ms -count=5 -cpu=8 ./internal/storage/singlefile
```

Each row compares medians immediately before and after the indicated change.
Concurrent insert numbers measure elapsed time divided by total inserts,
not individual request latency.

| Change | Before | After |
| --- | ---: | ---: |
| Shorter Windows group commit window, 8 durable writers | 346.821 µs | 191.172 µs |
| Same window, 32 durable writers | 101.216 µs | 58.523 µs |
| Buffer the compaction scan and skip non-WAL payloads | 5.900 ms | 0.303 ms |
| Reuse scratch space and retain only graph frames and transaction boundaries | 0.303 ms | 0.172 ms |
| Use handle identity for uncontended commit lock and unlock | 83.802 µs | 48.950 µs |

The Windows default window changed from 1–5 ms to 250–500 µs.
Median entries per durable transaction changed from 7.99 to 7.95 and
31.92 to 31.50 respectively. Explicit group commit targets retain their
existing delay settings. Slower disks and different levels of contention
may favor larger batches.

The compaction fixture scans 256 vector inserts without graph edges.
Allocated bytes per scan went from about 474 KB to 490 KB with buffering,
then to 116 KB with scratch reuse. This excludes file rewriting and
does not measure graph-heavy compaction. Control medians varied from
249 to 262 µs for replay and 43.4 to 44.6 µs for refresh. Compare within
each pass because host load and filesystem timing varied between runs.

## Third pass

Baseline `c74086f` adds the graph scan, positional read and first-touch
benchmarks. Median times below use five 500 ms samples with eight Go CPUs.

| Operation | Baseline | Experiment |
| --- | ---: | ---: |
| Graph WAL selection and copying, 256 transactions of 128 edges | 666.052 µs | 388.208 µs |
| Map, touch each page and unmap 32 MiB | 11.246 ms | 12.886 ms with PrefetchVirtualMemory |
| One 4 KiB ReadAt | 2.792 µs | 3.290 µs with an overlapped handle |
| One 16 KiB ReadAt | 4.274 µs | 4.814 µs with an overlapped handle |
| Eight contiguous 16 KiB reads | 32.555 µs | 35.568 µs with native overlapped requests |

Only the graph change shipped on this branch. Sizing the result before
copying reduced allocation from 1,993,291 to 781,347 bytes per scan.
The benchmark checks the retained edge and commit counts outside the
timed loop. It excludes the remaining database rewrite and disk sync.

The Windows prototypes were removed after measurement. The prefetch
experiment requested the entire 32 MiB view before touching it. The
single-read experiment wrapped a FILE_FLAG_OVERLAPPED handle in os.NewFile.
The batch experiment used eight reusable event-backed OVERLAPPED structures
and submitted reads before waiting for pending completions. Cache hits can
complete immediately. A single ordinary 128 KiB read took 29.525 µs for the
same batch. These warm-cache measurements do not predict cold storage behavior.

Run the retained benchmarks separately to avoid competing for disk access.

```powershell
go test -run '^$' -bench BenchmarkGraphCompactScan -benchmem -benchtime=500ms -count=5 -cpu=8 ./internal/storage/singlefile
go test -run '^$' -bench BenchmarkMappedFirstTouch -benchmem -benchtime=500ms -count=5 -cpu=8 ./internal/memory
go test -run '^$' -bench 'BenchmarkPositionalRead|BenchmarkReadBatch' -benchmem -benchtime=500ms -count=5 -cpu=8 ./internal/storage/singlefile
```

## Windows cold filesystem reads

Run `go run ./scripts/coldio -rounds 9` on Windows. This writes 3.375 GiB
of temporary data across 108 fixtures, one 32 MiB file at a time. See
[raw samples](windows-cold-io.csv) for timings and volume counters.

The harness creates fresh random data with unbuffered write-through I/O,
flushes and closes the file, then times two ordinary cached passes with
separate handles. Each round rotates the mode order. The first passes
recorded at least 32 MiB read on the volume, and repeat passes at most
0.39 MiB. These counters include other volume activity and cannot establish
whether the NVMe controller cached the data. No global cache flush is needed.

Median milliseconds per 32 MiB on a Sandisk PC SN5100S NVMe SSD, nine
rounds. Timings include open, access, page sampling and close. Mapping
samples touch one byte per 4 KiB page. Explicit reads copy the full file
and verify every byte outside the timer. The scattered pattern visits
all 2,048 blocks with a fixed stride of 613 blocks, wrapping at EOF.

| Mode | First | Repeat |
| --- | ---: | ---: |
| Map | 36.26 | 10.95 |
| Map with PrefetchVirtualMemory | 28.64 | 12.71 |
| Sequential 4 KiB synchronous | 41.42 | 24.72 |
| Sequential 4 KiB overlapped, depth 1 | 397.42 | 26.13 |
| Sequential 4 KiB overlapped, depth 8 | 204.75 | 24.47 |
| Sequential 16 KiB synchronous | 38.24 | 11.22 |
| Sequential 16 KiB overlapped, depth 1 | 148.36 | 11.23 |
| Sequential 16 KiB overlapped, depth 8 | 64.75 | 11.19 |
| Sequential 128 KiB synchronous | 30.21 | 6.51 |
| Scattered 16 KiB synchronous | 189.98 | 13.67 |
| Scattered 16 KiB overlapped, depth 1 | 235.56 | 13.61 |
| Scattered 16 KiB overlapped, depth 8 | 67.32 | 13.64 |

The queue submits batches of up to eight requests before waiting for
pending completions. Compare within each access pattern. Prefetching is
a candidate for cold, dense mapping scans. Queuing is a candidate for
independent scattered reads. Neither result establishes an end-to-end
speedup for database queries or startup.

## Adaptive mapped reads

The HNSW raw vector refresh and compressed node serialization paths signal
dense scans. HNSW search supplies compressed neighbor slots before scoring.
Windows samples three mapped pages on read-only mappings of at least 8 MiB.
Two touches taking at least 40 µs each trigger a hint. This threshold was
chosen on the test machine and can misclassify busy or faster systems.
Dense scans hint the first 32 MiB at most. Sparse reads queue up to eight
4 KiB reads on a separate handle to the same file, draining each group
before continuing. All results still come from the original mapping.

Sparse selection requires at least 32 slots, codes up to 256 bytes, and
at least 24 distinct 128 KiB regions covering half or more of the sampled
slots. At most 256 slots are inspected per call. The region filter can
conservatively skip hints on large files. Queuing wide 16 KiB blocks
increased the cold median from 100.71 to 107.86 ms during development,
so wide records bypass the queue.

Run these commands individually on Windows. The harness alternates the
unhinted and adaptive modes between rounds and uses QueryPerformanceCounter
for elapsed times. Each mode uses its own fresh 32 MiB file followed by
an immediate reread. See [raw measurements](windows-adaptive-io.csv).

```powershell
go run ./scripts/coldio -workload dense -rounds 9
go run ./scripts/coldio -workload neighbors -rounds 9
go run ./scripts/coldio -workload sparse -rounds 9
go run ./scripts/coldio -workload scatter -rounds 9
```

Nine-run medians in milliseconds. The sparse fixtures touch one byte of
a 16-byte code in each of 256 scattered 128 KiB regions. The two batch
sizes cover the same total number of slots.

| Mapped access | Cold baseline | Cold adaptive | Warm baseline | Warm adaptive |
| --- | ---: | ---: | ---: | ---: |
| Dense page scan | 35.959 | 28.190 | 11.405 | 11.205 |
| Eight groups of 32 neighbors | 56.120 | 26.335 | 0.731 | 0.668 |
| One group of 256 neighbors | 52.901 | 17.427 | 0.626 | 0.596 |
| Wide scattered blocks, bypassed | 96.082 | 96.988 | 10.676 | 10.594 |

These benchmarks call the same mapping helpers as HNSW and include the
hint cost. They exclude graph traversal, scoring and serialization.
The cold sparse runs read fewer bytes because they avoid broad read-ahead.
All immediate repeats reported zero volume read bytes. Small warm timing
differences may be noise. The thresholds need validation on other hardware.
