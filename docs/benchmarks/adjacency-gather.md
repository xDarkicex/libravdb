# Contiguous adjacency and endpoint IDs

On the [100,000-user four-hop workload](four-hop.md#reproduce), the median dropped from 297 to 224 µs unfiltered and from 265 to 137 µs filtered. **Cache reuse matters.** The unfiltered case runs first and populates the adjacency cache. Running only the filtered case in a fresh process with the same three warmups gave 249.8 / 431.0 / 567.7 / 702.7 µs at p50 / p95 / p99 / p99.9, with 105,554 Go bytes and 521 allocations per query. This is a fresh application cache, not a cold filesystem.

## Implementation

1. A lazy direct-mapped cache stores validated outgoing rows of at most eight edges. Consecutive node IDs have contiguous target, weight and stamp data in 512-row blocks. Snapshot, node and revision tags prevent aliasing. Physical forward mutations and temporal transitions invalidate the cache globally. Hits preserve edge order and duplicates. Unsupported rows or contention can use the existing overlay reader. Staged changes and undirected expansion do not use the cache.
2. A dense off-heap ordinal array allows gathering up to eight IDs together with numeric predicates under the same storage lock. The Go-owned ordinal directory retains string ownership. A direct ID projection can skip the full record lookup only with certified narrow rows and a resolved predicate. Unsupported IDs, stale snapshots and unknown predicates retain the existing fallback. No file format or WAL change.

The adjacency cache is bounded to 256 blocks of 512 rows at 160 bytes per row on amd64. This is 20 MiB of payload at capacity, about 15.3 MiB for 196 populated blocks covering this fixture. The endpoint ordinal array uses four bytes per slot, 512 KiB at 131,072 slots. Allocation overhead and temporary growth are additional. The Go heap measurements below exclude arena payload. Graph mutations and changing snapshots reduce reuse. These runs do not quantify write overhead.

## Results

Cumulative stages, nearest-rank latency in µs. Master is the common f2046052 baseline with the same harness. Before is a fresh run of the [previous SIMD branch](numeric-graph-columns.md). Each FalkorDB row is a fresh paired latency run. The 1,000-sample cases use separate instrumented FalkorDB 6.4.0 server repeats for native allocator calls. These glibc calls include server background activity and exclude Python allocations. They are not equivalent to Go heap objects. Application time includes local client transport for FalkorDB and an in-process call for LibraVDB under WSL2 on an Intel Core Ultra 5 236V.

### Filtered

| Stage | p50 | p95 | p99 | p99.9 | Go B/op | Go allocs/op | Server calls/op |
|---|---:|---:|---:|---:|---:|---:|---:|
| Master | 109973 | 128257 | 179382 | 329945 | 120598417 | 422862 | — |
| Before | 264.5 | 416.2 | 527.7 | 622.5 | 105376 | 521 | — |
| FalkorDB | 630.344 | 833.124 | 959.905 | 2031.319 | — | — | 606.947 |
| Packed rows | 182.5 | 358.4 | 466.7 | 546.8 | 105376 | 521 | — |
| FalkorDB | 646.043 | 839.512 | 976.571 | 2193.047 | — | — | 606.172 |
| Gather IDs | 136.8 | 261.0 | 343.7 | 619.5 | 105504 | 520 | — |
| FalkorDB | 637.938 | 841.572 | 975.318 | 1900.287 | — | — | 606.807 |
| Gather IDs (10k) | 133.5 | 243.3 | 398.5 | 801.9 | 105504 | 521 | — |
| FalkorDB (10k) | 556.405 | 767.633 | 881.135 | 1245.872 | — | — | — |

### Unfiltered control

| Stage | p50 | p95 | p99 | p99.9 | Go B/op | Go allocs/op | Server calls/op |
|---|---:|---:|---:|---:|---:|---:|---:|
| Master | 108926 | 123578 | 141378 | 170384 | 119915915 | 416377 | — |
| Before | 297.0 | 480.0 | 635.1 | 814.2 | 98344 | 498 | — |
| FalkorDB | 689.018 | 888.778 | 1012.358 | 1086.703 | — | — | 543.463 |
| Packed rows | 284.3 | 468.5 | 610.3 | 806.4 | 98395 | 498 | — |
| FalkorDB | 686.358 | 893.704 | 1012.515 | 1193.768 | — | — | 543.366 |
| Gather IDs | 224.4 | 372.6 | 527.3 | 645.0 | 98522 | 498 | — |
| FalkorDB | 711.79 | 905.159 | 1030.3 | 1183.566 | — | — | 544.017 |
| Gather IDs (10k) | 119.0 | 268.7 | 405.9 | 1026 | 98477 | 498 | — |
| FalkorDB (10k) | 632.566 | 879.357 | 1025.59 | 1464.886 | — | — | — |

The initial filtered p99.9 rose from 547 to 620 µs after gathering IDs, essentially even with the starting 623 µs. With 1,000 reads the second slowest query sets this percentile. Use the 10,000-query repeat for a better estimate. The larger sample also changes the ratio of warm to first-time adjacency accesses.

## Validation and reproduction

All 20,000 final LibraVDB samples passed independent relationship-unique DFS checks. The FalkorDB comparison retained 10 unfiltered and 8 filtered seeds containing walk-only endpoints. Regression tests cover snapshot changes under concurrent readers, repeated or reordered rows, tag collisions, historical-only edges, edge addition and removal at the same snapshot, ordinal growth and invalidation, empty lanes, deletes and recovery. Full trail checks still run before consuming a gathered endpoint.

Follow the [fixture setup](four-hop.md#reproduce). To isolate initial filtered behavior, run `go test ./libravdb -run '^$' -bench '^BenchmarkGraphScale$/h4_filtertrue' -benchtime=1000x -benchmem` in a separate process. For the long series set FOUR_HOP_ONLY=1, LIBRA_SCALE_LONG=1 and use -benchtime=10000x with both cases in order.
