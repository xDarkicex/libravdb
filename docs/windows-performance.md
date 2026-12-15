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
