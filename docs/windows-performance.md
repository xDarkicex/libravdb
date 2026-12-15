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
