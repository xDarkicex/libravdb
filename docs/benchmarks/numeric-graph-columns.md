# Numeric graph columns and eight-lane predicate masks

The filtered four-hop median fell from 304.4 to 225.7 µs in the initial series, while the unfiltered control also improved. Longer runs suggest little change in whole-query median from AVX2 alone. Use the full distributions below when comparing versions.

## Design and limits

The single-file engine maintains up to four contiguous numeric fields for narrow numeric collections. A graph ID is the array subscript. Each position costs 8 bytes plus two bits for presence and floating-point type. At 131,072 slots one column needs 1,081,344 bytes of off-heap payload before alignment and allocator overhead. Growth temporarily holds both arrays. The per-query Go heap figures exclude this memory. Column maintenance adds work to writes and recovery, which these read benchmarks do not quantify.

Updates invalidate old positions. Deletes clear validity. Recovery reconstructs columns from live records. The columns are derived data with no WAL or file format change. Large sparse IDs, missing keys, unrepresentable integers, complex metadata and stale snapshots can fall back to existing readers. Batches copy values under one engine read lock. Trail validity, ordering, projection and work charging are still enforced individually. A rejected lane can avoid fetching a record. Matches still fetch the public ID.

The generated AVX2 kernel compares eight signed 64-bit values, producing greater-than and equality masks. The six comparison operators combine those two masks and intersect them with lane validity. Integer comparisons never subtract or round through float64. Mixed or floating-point batches use existing Cypher scalar semantics. ARM64 uses NEON for signed comparisons and packs the two masks with lane weights and pairwise sums. Other architectures and amd64 CPUs without AVX2 use portable integer masks. Regenerate with `go generate -run generate_masks ./internal/util/simd`.

## Application measurements

Use the [existing scale fixture](four-hop.md#reproduce) with 100,000 users, 600,000 friendships, four directed hops, DISTINCT and LIMIT 100. The filter is n.age >= 18. The [previous optimized branch](filtered-four-hop.md) was rerun as Before. Master is the common f2046052 measurement with the same harness. Rows are cumulative, with a fresh paired FalkorDB 6.4.0 run after each stage. Timings are nearest-rank µs across 1,000 warm reads unless marked 10k. Both clients ran under WSL2 on the Intel Core Ultra 5 236V. The embedded Go path and Python-client local server path have different transport and decoding costs.

FalkorDB allocation figures are separate instrumented repeats of the unchanged server workload, recorded outside latency timing. They count glibc malloc, calloc and realloc calls, include server background traffic and exclude the client. They cannot be compared directly to Go heap objects. No timings were excluded.

### Filtered

| Stage | p50 | p95 | p99 | p99.9 | Go B/op | Go allocs/op | Server calls/op |
|---|---:|---:|---:|---:|---:|---:|---:|
| Master | 109973 | 128257 | 179382 | 329945 | 120598417 | 422862 | — |
| Before | 304.4 | 484.8 | 664.2 | 872.4 | 105200 | 521 | — |
| FalkorDB | 626.827 | 807.894 | 899.925 | 2104.005 | — | — | 606.188 |
| Columns | 268.6 | 416.5 | 537.1 | 920.3 | 105375 | 520 | — |
| FalkorDB | 609.498 | 770.505 | 898.052 | 1891.66 | — | — | 606.073 |
| Batched | 235.2 | 410.1 | 558.2 | 804.8 | 105376 | 521 | — |
| FalkorDB | 528.941 | 678.24 | 777.6 | 1816.144 | — | — | 606.367 |
| AVX2 | 225.7 | 336.1 | 387.2 | 578.7 | 105376 | 520 | — |
| FalkorDB | 562.45 | 713.087 | 834.479 | 1860.303 | — | — | 606.297 |
| Scalar A (10k) | 248.8 | 377.4 | 557.9 | 1230 | 105376 | 520 | — |
| AVX2 A (10k) | 251.8 | 404.0 | 630.9 | 1062 | 105377 | 521 | — |
| AVX2 B (10k) | 244.2 | 380.6 | 684.8 | 1176 | 105376 | 521 | — |
| Scalar B (10k) | 253.1 | 390.7 | 558.2 | 1417 | 105376 | 521 | — |
| FalkorDB (10k) | 575.292 | 779.342 | 901.192 | 1252.416 | — | — | — |

### Unfiltered control

| Stage | p50 | p95 | p99 | p99.9 | Go B/op | Go allocs/op | Server calls/op |
|---|---:|---:|---:|---:|---:|---:|---:|
| Master | 108926 | 123578 | 141378 | 170384 | 119915915 | 416377 | — |
| Before | 304.3 | 519.9 | 756.3 | 1170 | 98168 | 498 | — |
| FalkorDB | 645.058 | 856.756 | 948.519 | 1099.143 | — | — | 543.622 |
| Columns | 296.7 | 420.3 | 516.6 | 885.7 | 98344 | 498 | — |
| FalkorDB | 655.462 | 831.178 | 922.838 | 1025.424 | — | — | 543.583 |
| Batched | 243.7 | 329.4 | 429.6 | 713.3 | 98344 | 498 | — |
| FalkorDB | 558.928 | 690.578 | 770.502 | 935.421 | — | — | 543.674 |
| AVX2 | 276.0 | 356.3 | 422.8 | 516.2 | 98344 | 498 | — |
| FalkorDB | 582.832 | 720.049 | 835.554 | 1919.391 | — | — | 543.511 |
| Scalar A (10k) | 229.2 | 416.6 | 716.9 | 2081 | 98344 | 498 | — |
| AVX2 A (10k) | 227.2 | 356.3 | 538.9 | 1691 | 98344 | 498 | — |
| AVX2 B (10k) | 225.7 | 348.4 | 616.6 | 1179 | 98344 | 498 | — |
| Scalar B (10k) | 242.8 | 384.9 | 664.1 | 3104 | 98344 | 498 | — |
| FalkorDB (10k) | 644.672 | 909.955 | 1058.552 | 1793.807 | — | — | — |

## Interpretation and checks

The scalar A, AVX2 A, AVX2 B, scalar B sequence used one Linux binary. Set GODEBUG=cpu.avx2=off for the scalar controls. This setting can affect other AVX2 consumers. The filtered AVX2 p99 was higher in both pairs while p99.9 was lower. The 1,000-sample p99.9 is just the second slowest query. The longer runs are more informative, and the control variation limits causal claims.

On native Windows amd64, three 500 ms runs of `go test ./internal/util/simd -run '^$' -bench BenchmarkIntegerMasks -benchmem -benchtime=500ms -count=3` gave median 5.779 ns per scalar block and 1.965 ns per dispatched AVX2 block, both with zero heap allocations. This excludes data gathering and database work.

For long runs use LIBRA_SCALE_LONG=1 with FOUR_HOP_ONLY=1 and -benchtime=10000x. All 20,000 final LibraVDB queries passed the independent trail oracle. FalkorDB returned endpoints reachable only by walks with repeated edges for 10 unfiltered and 8 filtered seeds. Tests also cover 39,366 integer mask patterns, multibatch adjacency, partial tails, repeated edges, mixed types, missing keys, exact integer boundaries, sparse IDs, growth, deletion, snapshot mismatch and widening.

## Apple M2 ARM64 masks (issue #47)

On macOS arm64 with Go 1.25.7, the median time to compare eight integers fell from 8.394 ns on master (`a733e20`) to 2.739 ns with NEON, a 3.06× speedup. The scalar control measured 8.404 and 8.472 ns respectively. All four cases used 0 B/op and 0 allocs/op. These are medians of ten runs per case.

The same 100,000-user, 600,000-edge database served both versions. Each row gives the median of the per-run measurements for the filtered four-hop query, with 10,000 reads per run. Latencies are in µs.

| Series | p50 | p95 | p99 | p99.9 | B/op | allocs/op |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Master, initial 3 runs | 92 | 135 | 307 | 429 | 105505 | 521 |
| NEON, initial 3 runs | 98 | 155 | 339 | 477 | 105505 | 521 |
| Master, alternating 6 runs | 98.5 | 158 | 307 | 438.5 | 105510 | 521 |
| NEON, alternating 6 runs | 98 | 158 | 314 | 454 | 105510 | 521 |

The comparisons above held memory at v1.2.9. After upgrading to v1.3.0, three additional NEON runs on the same fixture yielded median p50/p95/p99/p99.9 of 93/147/317/445 µs, 105505 B/op and 521 allocs/op. This was a separate verification run.

The initial series ran master first. To check for order effects, we then reopened the fixture in a fresh process for every run and repeated master, NEON, NEON, master three times. Median and p95 were nearly identical in that series. NEON had slightly higher p99 and p99.9, with overlapping run ranges (p99.9 was 388–529 µs on master and 415–479 µs on NEON). The kernel gain supports enabling NEON on ARM64. These runs show no clear whole-query speedup.

Both builds passed the independent trail oracle for 10,000 filtered and 10,000 unfiltered queries each. A temporary test overlay hashed the newline-delimited filtered IDs in return order across all seeds. Both SHA-256 digests were `6bf4ee9dbca455e896da975399ad26cffe02ac01d6d1d48ca40ac2f9b33f8f81`.

To repeat the measurements, set the fixture directory once and reuse it across builds. Run the oracle separately from timing.

```sh
export LIBRA_SCALE_DIR="$(mktemp -d)" LIBRA_SCALE_N=100000 FOUR_HOP_ONLY=1 LIBRA_SCALE_LONG=1
go test ./internal/util/simd -run TestIntegerMasks -bench BenchmarkIntegerMasks -benchmem -count=10
go test ./libravdb -run '^$' -bench '^BenchmarkGraphScale$/h4_filtertrue' -benchtime=10000x -benchmem -count=3
go test ./libravdb -run '^TestGraphScaleSeeds$' -count=1
```
