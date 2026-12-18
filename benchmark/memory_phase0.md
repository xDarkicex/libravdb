# Phase 0 · memory v1.3.0 and v1.4.0

**Hold the upgrade for review.** After loading 10,000 HNSW vectors, median scannable heap fell 8.6% and live heap fell 5.7%. Single-reader indexed metadata throughput on the same fixture also fell. This repeated in every short and extended pair. Top-10 throughput moved by +1.8% on one reader and +1.2% on eight. The results support a narrower claim about retained heap, with no general throughput gain established.

With flat indexing, increasing cardinality from 10,000 to 100,000 grew the v1.4.0 scannable heap from 4.98 to 45.56 MiB. At 100,000 rows, each indexed metadata lookup returned 1,000 records and allocated about 2.12 MB in 8,047 allocations. Filtered vector queries allocated about 116 KB versus 12 KB for top-10. Measure posting lookup separately from materializing records when evaluating ordinal postings. Compare selection vectors with the same results and predicates before drawing conclusions about filtering.

## Longer read confirmation

[Six additional pairs](memory_phase0_reads.csv) used the same 10k fixtures, 10,000 metadata queries and 1,000,000 gets per run. The initial 10.4% drop for single-reader flat gets narrowed to 0.9%. HNSW metadata still regressed by 6.8%. The number of GC cycles increased for the same lookup count. This correlation does not establish the cause. Profile that path before accepting a throughput tradeoff.

| Index | Phase | v1.3/s | v1.4/s | Change | Wins | GC cycles | p99 µs |
|---|---|---:|---:|---:|---:|---:|---:|
| flat | metadata | 9579 | 9375 | -2.1% | 4/6 | 271 → 271 | 329.5 → 342.5 |
| flat | get | 1524882 | 1510663 | -0.9% | 3/6 | 65 → 65 | 2.0 → 1.9 |
| hnsw | metadata | 9941 | 9268 | -6.8% | 0/6 | 248 → 260 | 330.5 → 345.1 |
| hnsw | get | 1534944 | 1525409 | -0.6% | 1/6 | 62.5 → 64 | 1.9 → 2.0 |

## Concurrent write finding

An exploratory 100k flat run on v1.3.0 failed with `flat generation changed before publication` during update. To reproduce the workload, change the mixed phase worker count from 10 to 8 while keeping the modulo-10 write schedule. Four workers then issue updates. Three follow-up runs of this variant passed on v1.4.0. The failure is intermittent. The delete path in [flatWrapper](../internal/index/interfaces.go) can surface a publication conflict, and this dependency change does not alter that code. The tables use fresh runs with a single writer on both versions. No failed calls were retried or counted as successes.

## Method

- Base `7c7a0f10`, Windows amd64, Intel Core Ultra 5 236V, eight logical CPUs, Go 1.27.5, default GC and scheduler settings. Measurements were local on a shared machine. No CPU pinning.
- [PowerShell runner](run_memory_baseline.ps1) builds each test binary from the same source using separate temporary module files. It alternates which version goes first for six pairs. Each fixture starts in a fresh process with a fresh file and default synchronous durability. No workload runs in parallel with another fixture.
- [Workload](cmd/report/baseline_test.go) uses a fixed seed, 128-dimensional float32 vectors, L2, 100 equally populated indexed buckets, and 256 query vectors. HNSW uses M=16, efConstruction=100, efSearch=64. The flat fixtures cover 10k and 100k rows. HNSW covers 10k. These measurements do not establish million-row behavior.
- Ingest includes ID, metadata and vector construction and 1,000-row batch inserts. At 10k there are only ten batch observations per run, so p99 is the slowest batch. After loading, verify live cardinality and warm up lookup, top-10 and filtered search 16 times each.
- Metadata runs 1,000 equality lookups returning 1% of the collection each. Get issues 100,000 point reads per phase. Top-10 runs 1,000, 200 or 2,000 calls for flat 10k, flat 100k or HNSW respectively, doubled for eight readers. Filtered runs the single-reader call count with an equality predicate and a limit of ten. This checks returned predicates but does not measure recall.
- Update issues 500 writes across 100 IDs. Mixed runs a finite batch of 4,500 reads and 500 updates with nine readers and one writer released together. Readers can finish before the writer. This measures batch completion, not a sustained arrival rate.
- Throughput uses wall time from release of the workers to completion. Per-call timing uses QueryPerformanceCounter on Windows. Per-phase runtime counters include background work. The two explicit GCs surround the measurement window and are excluded from timed work. Live and scannable heap are sampled after the second GC. Scannable bytes are the runtime's estimate of heap eligible for scanning. GC CPU is an estimate and may update only at cycle boundaries. A zero pause measurement can reflect timer resolution.
- RSS is the Windows process working set or Linux VmRSS. Peak is the process high-water mark through that phase. These include resident mappings and runtime overhead. Subtracting heap usage does not isolate off-heap allocation. The allocator exposes per-pool statistics but LibraVDB has no aggregate counter for all active and reserved mappings.
- [Raw samples](memory_phase0.csv) include totals, phase counts and timings. Divide Bytes and Allocs by Calls × Units for normalized values. One sample per phase per process is the unit of comparison. The table uses descriptive statistics. Small differences and extreme percentiles need confirmation under controlled load.

## Paired throughput and latency

Each row gives the median of six runs per version. Change compares the two medians. Wins count pairs where v1.4.0 completed more units per second. Latency columns give the median of run percentiles in microseconds. Ingest throughput counts rows, while ingest latencies cover whole batches. Other rates count calls per second.

| Index / rows | Phase | Workers | v1.3/s | v1.4/s | Change | Wins | v1.3 p99 | v1.4 p50 | v1.4 p95 | v1.4 p99 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| flat 10000 | ingest | 1 | 140317 | 138449 | -1.3% | 3/6 | 9026.2 | 7212.1 | 9028.4 | 9028.4 |
| flat 10000 | metadata | 1 | 9588 | 9462 | -1.3% | 3/6 | 343.3 | 66.1 | 225.5 | 352.4 |
| flat 10000 | get | 1 | 1334259 | 1195688 | -10.4% | 2/6 | 3.1 | 0.5 | 1.0 | 3.2 |
| flat 10000 | get | 8 | 2882632 | 2878866 | -0.1% | 3/6 | 18.2 | 1.0 | 3.1 | 17.1 |
| flat 10000 | top10 | 1 | 1885 | 1882 | -0.2% | 3/6 | 1026.8 | 483.1 | 806.5 | 1009.3 |
| flat 10000 | top10 | 8 | 9519 | 9420 | -1.0% | 2/6 | 2266.9 | 722.7 | 1114.3 | 2399.1 |
| flat 10000 | filtered | 1 | 1558 | 1566 | 0.5% | 4/6 | 1169.9 | 571.5 | 951.3 | 1150.3 |
| flat 10000 | update | 1 | 853 | 860 | 0.8% | 3/6 | 2253.7 | 1072.6 | 1761.1 | 2274.3 |
| flat 10000 | mixed | 10 | 8579 | 8706 | 1.5% | 5/6 | 1534.0 | 1.0 | 1059.3 | 1556.3 |
| hnsw 10000 | ingest | 1 | 10318 | 10761 | 4.3% | 5/6 | 141566.6 | 85365.5 | 139666.5 | 139666.5 |
| hnsw 10000 | metadata | 1 | 10854 | 10160 | -6.4% | 0/6 | 343.4 | 65.3 | 237.1 | 346.8 |
| hnsw 10000 | get | 1 | 1234938 | 1374566 | 11.3% | 4/6 | 3.0 | 0.5 | 1.0 | 3.2 |
| hnsw 10000 | get | 8 | 2806496 | 2905585 | 3.5% | 4/6 | 17.4 | 1.0 | 2.9 | 14.2 |
| hnsw 10000 | top10 | 1 | 1564 | 1591 | 1.8% | 4/6 | 1329.7 | 560.3 | 1034.3 | 1309.7 |
| hnsw 10000 | top10 | 8 | 8198 | 8293 | 1.2% | 5/6 | 2673.4 | 892.8 | 1316.5 | 2650.4 |
| hnsw 10000 | filtered | 1 | 1273 | 1294 | 1.7% | 5/6 | 1544.8 | 678.3 | 1252.8 | 1505.2 |
| hnsw 10000 | update | 1 | 457 | 463 | 1.3% | 3/6 | 4042.1 | 2082.1 | 3150.6 | 3922.8 |
| hnsw 10000 | mixed | 10 | 5367 | 5389 | 0.4% | 4/6 | 2333.4 | 0.8 | 1813.6 | 2339.1 |
| flat 100000 | ingest | 1 | 96135 | 95408 | -0.8% | 3/6 | 47468.5 | 7066.8 | 13826.2 | 48013.7 |
| flat 100000 | metadata | 1 | 1006 | 1013 | 0.7% | 4/6 | 2827.9 | 787.6 | 1913.1 | 2739.9 |
| flat 100000 | get | 1 | 1040343 | 1047291 | 0.7% | 5/6 | 1.9 | 0.8 | 1.2 | 1.9 |
| flat 100000 | get | 8 | 3092031 | 3364821 | 8.8% | 5/6 | 8.8 | 1.3 | 2.6 | 9.0 |
| flat 100000 | top10 | 1 | 169 | 177 | 4.9% | 6/6 | 7307.3 | 5484.0 | 6532.6 | 6857.6 |
| flat 100000 | top10 | 8 | 933 | 888 | -4.8% | 2/6 | 10989.5 | 8574.8 | 11235.6 | 15501.8 |
| flat 100000 | filtered | 1 | 170 | 172 | 1.7% | 4/6 | 7260.9 | 5646.2 | 6571.9 | 6867.9 |
| flat 100000 | update | 1 | 848 | 841 | -0.9% | 2/6 | 2177.4 | 1091.3 | 1765.5 | 2227.8 |
| flat 100000 | mixed | 10 | 8597 | 8655 | 0.7% | 3/6 | 1569.0 | 1.2 | 1072.0 | 1539.9 |

## Heap and working set after ingest

Median MiB after the forced collection, except for the process high-water mark. Each cell reads v1.3.0 → v1.4.0.

| Fixture | Live heap | Scannable heap | Working set | Peak working set | Heap objects |
|---|---:|---:|---:|---:|---:|
| flat 10000 | 7.66 → 7.65 | 4.99 → 4.98 | 39.20 → 39.05 | 41.53 → 41.48 | 50738 → 50714 |
| hnsw 10000 | 8.45 → 7.96 | 5.51 → 5.04 | 61.03 → 59.69 | 61.03 → 59.69 | 50907 → 50858 |
| flat 100000 | 61.08 → 61.06 | 45.58 → 45.56 | 413.60 → 410.67 | 459.03 → 456.11 | 531508 → 531438 |

## Allocation and GC costs

Bytes and allocations are per completed unit. GC cycles, aggregate pause time and GC CPU time are process totals during each phase. Each cell reads v1.3.0 → v1.4.0.

| Fixture / phase / workers | B/unit | Allocs/unit | Cycles | Pause ms | GC CPU ms |
|---|---:|---:|---:|---:|---:|
| flat 10000 ingest 1 | 2774 → 2773 | 12.33 → 12.32 | 6.0 → 6.0 | 0.77 → 0.26 | 10.79 → 5.41 |
| flat 10000 metadata 1 | 209649 → 209654 | 830.01 → 830.02 | 27.0 → 26.5 | 0.00 → 0.00 | 58.03 → 64.38 |
| flat 10000 get 1 | 968 → 968 | 8.99 → 8.99 | 12.0 → 12.0 | 0.00 → 0.00 | 32.79 → 22.11 |
| flat 10000 get 8 | 968 → 968 | 8.99 → 8.99 | 9.0 → 9.0 | 1.19 → 1.81 | 43.05 → 43.81 |
| flat 10000 top10 1 | 11640 → 11640 | 90.97 → 90.97 | 2.0 → 2.0 | 0.00 → 0.00 | 1.95 → 3.04 |
| flat 10000 top10 8 | 11640 → 11640 | 90.97 → 90.97 | 3.0 → 3.0 | 2.29 → 2.31 | 19.45 → 15.64 |
| flat 10000 filtered 1 | 115889 → 115889 | 731.79 → 731.79 | 17.0 → 17.0 | 0.00 → 0.00 | 48.81 → 45.55 |
| flat 10000 update 1 | 7339 → 7089 | 83.09 → 74.07 | 0.0 → 0.0 | 0.00 → 0.00 | 0.00 → 0.00 |
| flat 10000 mixed 10 | 1615 → 1589 | 16.34 → 15.44 | 1.0 → 1.0 | 0.00 → 0.00 | 3.98 → 2.56 |
| hnsw 10000 ingest 1 | 2589 → 2589 | 12.31 → 12.31 | 6.0 → 6.0 | 0.00 → 0.29 | 5.00 → 7.81 |
| hnsw 10000 metadata 1 | 209649 → 209649 | 830.01 → 830.01 | 24.0 → 26.0 | 0.75 → 1.03 | 67.48 → 69.52 |
| hnsw 10000 get 1 | 968 → 968 | 8.99 → 8.99 | 11.0 → 12.0 | 0.00 → 0.00 | 25.22 → 33.03 |
| hnsw 10000 get 8 | 968 → 968 | 8.99 → 8.99 | 8.0 → 8.0 | 2.60 → 4.75 | 35.27 → 35.43 |
| hnsw 10000 top10 1 | 12264 → 12264 | 100.00 → 100.00 | 4.0 → 4.0 | 0.00 → 0.00 | 8.73 → 7.25 |
| hnsw 10000 top10 8 | 12264 → 12264 | 100.00 → 100.00 | 6.0 → 6.0 | 4.48 → 4.17 | 42.63 → 35.05 |
| hnsw 10000 filtered 1 | 123097 → 123091 | 830.95 → 830.95 | 32.0 → 34.0 | 1.41 → 2.06 | 98.38 → 100.78 |
| hnsw 10000 update 1 | 6229 → 6231 | 50.82 → 50.85 | 0.0 → 0.0 | 0.00 → 0.00 | 0.00 → 0.00 |
| hnsw 10000 mixed 10 | 1500 → 1504 | 13.11 → 13.12 | 0.0 → 1.0 | 0.00 → 0.00 | 0.00 → 2.00 |
| flat 100000 ingest 1 | 5449 → 5450 | 12.16 → 12.16 | 19.0 → 19.0 | 1.77 → 0.99 | 179.47 → 177.81 |
| flat 100000 metadata 1 | 2124705 → 2124705 | 8047.01 → 8047.01 | 39.0 → 39.0 | 0.75 → 1.26 | 1296.97 → 1316.68 |
| flat 100000 get 1 | 968 → 968 | 9.00 → 9.00 | 2.0 → 2.0 | 0.00 → 0.00 | 53.62 → 50.57 |
| flat 100000 get 8 | 968 → 968 | 9.00 → 9.00 | 1.0 → 1.0 | 0.00 → 0.00 | 30.17 → 32.58 |
| flat 100000 top10 1 | 11658 → 11658 | 91.02 → 91.02 | 0.0 → 0.0 | 0.00 → 0.00 | 0.00 → 0.00 |
| flat 100000 top10 8 | 11658 → 11658 | 91.00 → 91.00 | 0.0 → 0.0 | 0.00 → 0.00 | 0.00 → 0.00 |
| flat 100000 filtered 1 | 116060 → 116060 | 732.00 → 732.00 | 0.0 → 0.0 | 0.00 → 0.00 | 0.00 → 0.00 |
| flat 100000 update 1 | 7449 → 7195 | 83.11 → 74.05 | 0.0 → 0.0 | 0.00 → 0.00 | 0.00 → 0.00 |
| flat 100000 mixed 10 | 1611 → 1585 | 16.34 → 15.44 | 0.0 → 0.0 | 0.00 → 0.00 | 0.00 → 0.00 |

## Full single-client report

One pass per version of the existing [13-workload report](cmd/report/main.go) using `-scale 1000 -samples 1000`, v1.3.0 first. Each pass starts with a fresh database and runs all phases in order. This suite uses 3D vectors and includes system sampling. Use these as coverage and a reference for future runs. Single passes cannot establish a speedup or isolate allocator effects. Rates are operations per second, p99 is in microseconds.

| Area | Operation | v1.3/s | v1.4/s | v1.3 p99 | v1.4 p99 |
|---|---|---:|---:|---:|---:|
| Relational | Point lookup | 16952.63 | 16797.58 | 220.700 | 227.000 |
| Relational | Filtered range scan | 2851.78 | 2884.31 | 814.200 | 871.200 |
| Relational | Write/update | 880.15 | 846.05 | 2136.900 | 2498.500 |
| Vector | Top-K similarity search | 61822.66 | 59967.86 | 67.000 | 63.500 |
| Vector | Filtered vector search | 1296.96 | 1123.41 | 1708.300 | 2485.200 |
| Vector | Insert | 667.41 | 683.05 | 2765.600 | 2730.800 |
| Graph | 1-hop traversal | 635.47 | 681.11 | 4944.100 | 2825.800 |
| Graph | Multi-hop traversal | 679.68 | 753.62 | 4360.500 | 2496.100 |
| Graph | Edge write | 2601.34 | 2712.03 | 901.500 | 1026.300 |
| Temporal | Point-in-time AS OF | 3062.97 | 2945.66 | 1021.600 | 1016.800 |
| Temporal | Time-range scan | 687.65 | 699.01 | 2644.000 | 2475.200 |
| Temporal | Timestamped append | 541.42 | 667.10 | 11181.700 | 2679.800 |
| Hybrid | Historical vector search | 1654.53 | 1670.52 | 1882.600 | 1726.700 |
