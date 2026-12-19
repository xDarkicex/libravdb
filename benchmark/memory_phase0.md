# Phase 0 · memory v1.3.0 and v1.4.1

## Profile-guided throughput recovery

[Full suite](memory_recovery.csv) · [Extended Get](memory_recovery_get.csv) · [Concurrent durable inserts](memory_recovery_wal.csv)

Each comparison ran six pairs on Windows amd64 with Go 1.27.5, alternating
which build ran first. Each fixture started in a fresh process. The base
binary used master 0128d017 and memory v1.3.0. The candidate (`next`) used
the working tree and memory v1.4.1. The table compares median rows/s for
ingest and calls/s for reads and mixed work.

| Workload | Master | Candidate | Change | Wins |
|---|---:|---:|---:|---:|
| Flat 10k ingest | 142,120 | 185,789 | +30.73% | 6/6 |
| Flat 100k ingest | 96,652 | 117,550 | +21.62% | 5/6 |
| Flat 100k Get, one reader | 1,097,249 | 1,117,941 | +1.89% | 4/6 |
| Flat 10k mixed | 8,980 | 20,978 | +133.61% | 6/6 |
| Flat 100k mixed | 8,635 | 20,677 | +139.46% | 6/6 |
| HNSW 10k mixed | 5,526 | 8,427 | +52.48% | 6/6 |
| HNSW 10k Get, one reader, 100k calls | 1,234,847 | 1,230,517 | −0.35% | 4/6 |
| HNSW 10k Get, eight readers, 100k calls | 2,699,377 | 2,576,698 | −4.54% | 2/6 |
| HNSW 10k Get, one reader, 1M calls | 1,509,851 | 1,543,338 | +2.22% | 6/6 |
| HNSW 10k Get, eight readers, 1M calls | 3,305,010 | 3,391,318 | +2.61% | 6/6 |

### What the profiles showed

CPU and blocking profiles were collected separately after the initial
schema and header optimizations. The timed comparisons ran without profiling.

- Flat 100k ingest spent 15.8% of CPU samples in the cumulative cost of
  checking earlier IDs for lock collisions. A 4096-bit set now identifies
  unique slots in one pass. Retries and unlock use the first token for each
  slot. Batch schema eligibility is checked once.
- On 3M HNSW Gets, copying a record accounted for 37.8% of CPU samples.
  A single-field map now finishes cloning after the first item. Get keeps
  the entry header on the stack, saving one allocation and 80 bytes per
  call versus master. Vectors and nested metadata remain private copies.
- In a 30k-call mixed profile, the writer waited for WAL completion for
  3.19 of 3.53 seconds on flat and 4.01 of 6.88 seconds on HNSW. After
  two isolated flushes the default flusher skips its grouping delay for
  a lone request. A group resets the streak. Every 32 solo flushes the
  default window returns to check for peers. Explicit targets, WAL sync,
  acknowledgments and publication order are unchanged.

### Interpretation and reproduction

Mixed uses one writer and nine readers with fixed call counts. Readers
can finish early, so writer latency dominates elapsed time. In a separate
`BenchmarkWALInsertConcurrent/durable` run with `-cpu=8 -benchtime=4096x`,
median ns/op changed from 141,887 to 134,427 with eight writers and
46,585 to 46,693 with 32. Both builds grouped about 8 and 32 entries per
transaction respectively. The mixed gains do not predict multiwriter gains.

Build the same report tests against both revisions by overlaying master's
production files and using its go.mod and go.sum for the base build.
The dependency-only runner holds database code constant. For the extended
comparison keep the usual HNSW 10k setup, warmup and 1,000 metadata calls,
set both Get counts to 1M, then stop after eight-reader Get.

The longer samples favor the candidate in every Get pair. Short windows
still show lower medians on several workloads, including flat 10k metadata
(−6.35%, two wins) and flat 100k eight-reader Get (−1.00%, three wins).
Six pairs on one machine cannot establish parity on every workload.

## Original dependency-only comparison

The 10k HNSW fixture retained less scannable heap after ingest (5.51 → 5.04 MiB) and less live heap (8.45 → 7.97 MiB). Extended metadata throughput was nearly unchanged (9,825 → 9,815 calls/s, three wins in six pairs), although median GC cycles rose from 250.5 to 259. Top-10 throughput changed by −0.3% with one reader and +1.0% with eight.

Before the database changes, flat 10k ingest lost all twelve pairs (−3.0% in the main suite and −1.7% during extended setup). Flat 100k single-reader Get lost all six pairs (−2.4%). Flat 10k metadata flipped from −13.2% in short runs to +6.2% in extended runs. There is no consistent overall speedup.

The [previous v1.4.0 report](https://github.com/xDarkicex/libraVDB/blob/0512d969/benchmark/memory_phase0.md) used separate runs. This comparison measures the whole upgrade from v1.3.0, so it cannot isolate the effect of the IDMap patch.

## Concurrent write finding

During the earlier v1.4.0 comparison, an exploratory 100k flat run on v1.3.0 failed with `flat generation changed before publication` during update. To reproduce the workload, change the mixed phase worker count from 10 to 8 while keeping the modulo-10 write schedule. Four workers then issue updates. Three follow-up runs of this variant passed on v1.4.0. The failure is intermittent. The delete path in [flatWrapper](../internal/index/interfaces.go) can surface a publication conflict, and this dependency change does not alter that code. The tables use fresh runs with a single writer on both versions. No failed calls were retried or counted as successes.

## Method

- Benchmark source `0512d969`, Windows amd64, Intel Core Ultra 5 236V, eight logical CPUs, Go 1.27.5, default GC and scheduler settings. Measurements were local on a shared machine. No CPU pinning.
- [PowerShell runner](run_memory_baseline.ps1) builds each test binary from the same source using separate temporary module files. It alternates which version goes first for six pairs. Each fixture starts in a fresh process with a fresh file and default synchronous durability. No workload runs in parallel with another fixture.
- [Workload](cmd/report/baseline_test.go) uses a fixed seed, 128-dimensional float32 vectors, L2, 100 equally populated indexed buckets, and 256 query vectors. HNSW uses M=16, efConstruction=100, efSearch=64. The flat fixtures cover 10k and 100k rows. HNSW covers 10k. These measurements do not establish million-row behavior.
- Ingest includes ID, metadata and vector construction and 1,000-row batch inserts. At 10k there are only ten batch observations per run, so p99 is the slowest batch. After loading, verify live cardinality and warm up lookup, top-10 and filtered search 16 times each.
- Metadata runs 1,000 equality lookups returning 1% of the collection each. Get issues 100,000 point reads per phase. Top-10 runs 1,000, 200 or 2,000 calls for flat 10k, flat 100k or HNSW respectively, doubled for eight readers. Filtered runs the single-reader call count with an equality predicate and a limit of ten. This checks returned predicates but does not measure recall.
- Update issues 500 writes across 100 IDs. Mixed runs a finite batch of 4,500 reads and 500 updates with nine readers and one writer released together. Readers can finish before the writer. This measures batch completion, not a sustained arrival rate.
- Throughput uses wall time from release of the workers to completion. Per-call timing uses QueryPerformanceCounter on Windows. Per-phase runtime counters include background work. The two explicit GCs surround the measurement window and are excluded from timed work. Live and scannable heap are sampled after the second GC. Scannable bytes are the runtime's estimate of heap eligible for scanning. GC CPU is an estimate and may update only at cycle boundaries. A zero pause measurement can reflect timer resolution.
- RSS is the Windows process working set or Linux VmRSS. Peak is the process high-water mark through that phase. These include resident mappings and runtime overhead. Subtracting heap usage does not isolate off-heap allocation. The allocator exposes per-pool statistics but LibraVDB has no aggregate counter for all active and reserved mappings.
- [Raw samples](memory_phase0.csv) include totals, phase counts and timings. Divide Bytes and Allocs by Calls × Units for normalized values. One sample per phase per process is the unit of comparison. The table uses descriptive statistics. Small differences and extreme percentiles need confirmation under controlled load.

[Extended samples](memory_phase0_reads.csv) use `-LongReads` for 10,000 metadata lookups and one million Gets per fresh 10k fixture after the same setup. Each table shows medians of six runs per version, with **v1.3.0 / v1.4.1** in each paired cell. Wins count higher v1.4.1 throughput. Ingest measures rows/s and batch latency. Other phases measure calls/s and call latency. Allocation figures are per row or call. GC figures cover a whole phase.

## Paired throughput and latency

| Fixture | Phase | Workers | Units/s | Change | Wins / 6 | p50 µs | p95 µs | p99 µs |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| flat 10k | filtered | 1 | 1589.19 / 1588.44 | -0.0% | 3 | 571.45 / 567.45 | 891.60 / 894.95 | 1088.10 / 1080.15 |
| flat 10k | get | 1 | 1316129.35 / 1289187.41 | -2.0% | 4 | 0.50 / 0.50 | 0.95 / 1.00 | 3.15 / 3.20 |
| flat 10k | get | 8 | 2901083.52 / 2810467.70 | -3.1% | 2 | 1.00 / 1.00 | 2.95 / 2.95 | 15.10 / 18.20 |
| flat 10k | ingest | 1 | 141904.65 / 137596.69 | -3.0% | 0 | 6879.30 / 7218.40 | 8761.25 / 9291.90 | 8761.25 / 9291.90 |
| flat 10k | metadata | 1 | 10784.98 / 9366.65 | -13.2% | 0 | 66.35 / 68.80 | 218.45 / 227.45 | 326.10 / 365.85 |
| flat 10k | mixed | 10 | 8966.64 / 8940.96 | -0.3% | 3 | 0.80 / 0.70 | 1059.50 / 1065.25 | 1454.45 / 1442.10 |
| flat 10k | top10 | 1 | 1914.38 / 1919.48 | 0.3% | 3 | 482.45 / 481.00 | 731.60 / 718.70 | 957.10 / 888.30 |
| flat 10k | top10 | 8 | 9951.09 / 9765.67 | -1.9% | 2 | 719.15 / 699.00 | 968.40 / 982.55 | 1934.70 / 1940.20 |
| flat 10k | update | 1 | 871.92 / 872.08 | 0.0% | 1 | 1068.35 / 1073.90 | 1610.05 / 1619.30 | 1856.25 / 2067.95 |
| flat 100k | filtered | 1 | 172.76 / 173.92 | 0.7% | 4 | 5709.15 / 5653.80 | 6327.65 / 6338.90 | 6578.90 / 6461.15 |
| flat 100k | get | 1 | 1092893.92 / 1066279.84 | -2.4% | 0 | 0.70 / 0.70 | 1.15 / 1.20 | 1.80 / 1.80 |
| flat 100k | get | 8 | 3363314.66 / 3447227.54 | 2.5% | 4 | 1.30 / 1.25 | 2.60 / 2.55 | 8.95 / 9.10 |
| flat 100k | ingest | 1 | 97206.38 / 95872.32 | -1.4% | 1 | 6898.20 / 6932.35 | 13646.50 / 14548.35 | 46035.45 / 50620.70 |
| flat 100k | metadata | 1 | 1039.65 / 1046.10 | 0.6% | 4 | 772.25 / 769.70 | 1887.40 / 1867.20 | 2572.50 / 2407.25 |
| flat 100k | mixed | 10 | 8858.19 / 8753.73 | -1.2% | 3 | 1.30 / 1.00 | 1073.40 / 1076.10 | 1473.05 / 1501.25 |
| flat 100k | top10 | 1 | 176.35 / 176.59 | 0.1% | 3 | 5566.85 / 5566.40 | 6241.20 / 6295.60 | 6533.90 / 6598.15 |
| flat 100k | top10 | 8 | 954.75 / 962.33 | 0.8% | 5 | 8281.25 / 8282.45 | 9134.70 / 9097.75 | 10289.90 / 9946.70 |
| flat 100k | update | 1 | 866.38 / 867.91 | 0.2% | 1 | 1070.60 / 1082.95 | 1649.30 / 1677.00 | 2121.65 / 2216.90 |
| hnsw 10k | filtered | 1 | 1350.60 / 1341.75 | -0.7% | 3 | 673.65 / 678.40 | 1080.55 / 1105.50 | 1359.10 / 1377.80 |
| hnsw 10k | get | 1 | 1228178.50 / 1286263.49 | 4.7% | 4 | 0.50 / 0.50 | 0.90 / 0.95 | 2.95 / 3.20 |
| hnsw 10k | get | 8 | 2966252.95 / 2860813.83 | -3.6% | 1 | 1.00 / 1.00 | 2.95 / 2.85 | 15.35 / 14.15 |
| hnsw 10k | ingest | 1 | 11100.73 / 10966.88 | -1.2% | 4 | 83226.65 / 85749.50 | 128516.25 / 131466.50 | 128516.25 / 131466.50 |
| hnsw 10k | metadata | 1 | 11236.79 / 10986.43 | -2.2% | 1 | 61.90 / 64.35 | 221.25 / 225.20 | 330.90 / 310.75 |
| hnsw 10k | mixed | 10 | 5551.34 / 5542.08 | -0.2% | 4 | 0.75 / 0.75 | 1779.10 / 1780.60 | 2237.60 / 2204.75 |
| hnsw 10k | top10 | 1 | 1694.62 / 1689.90 | -0.3% | 2 | 535.80 / 536.65 | 903.75 / 904.90 | 1122.95 / 1132.95 |
| hnsw 10k | top10 | 8 | 8396.89 / 8478.11 | 1.0% | 4 | 898.10 / 886.40 | 1191.95 / 1196.10 | 2173.10 / 2179.40 |
| hnsw 10k | update | 1 | 470.71 / 474.90 | 0.9% | 2 | 2039.60 / 2031.30 | 3091.70 / 3133.45 | 3723.10 / 3924.50 |

## Extended reads and setup

| Fixture | Phase | Workers | Units/s | Change | Wins / 6 | p50 µs | p95 µs | p99 µs |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| flat 10k | get | 1 | 1565841.35 / 1571970.57 | 0.4% | 5 | 0.40 / 0.45 | 0.85 / 0.80 | 1.85 / 1.70 |
| flat 10k | ingest | 1 | 141213.43 / 138852.17 | -1.7% | 0 | 6888.55 / 6958.50 | 8927.15 / 9379.95 | 8927.15 / 9379.95 |
| flat 10k | metadata | 1 | 9345.83 / 9923.38 | 6.2% | 5 | 66.90 / 66.80 | 220.65 / 216.95 | 325.65 / 306.20 |
| hnsw 10k | get | 1 | 1552290.70 / 1546077.54 | -0.4% | 3 | 0.50 / 0.50 | 0.90 / 0.90 | 1.85 / 1.80 |
| hnsw 10k | ingest | 1 | 11186.03 / 11190.79 | 0.0% | 3 | 81505.65 / 82799.60 | 129288.45 / 129601.35 | 129288.45 / 129601.35 |
| hnsw 10k | metadata | 1 | 9825.21 / 9814.99 | -0.1% | 3 | 65.50 / 66.30 | 220.05 / 216.90 | 317.10 / 305.90 |

## Heap and working set after ingest

| Fixture | Phase | Workers | Live MiB | Scannable MiB | Objects | RSS MiB | Peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| flat 10k | ingest | 1 | 7.66 / 7.65 | 4.99 / 4.98 | 50731 / 50716 | 39.22 / 39.35 | 41.51 / 41.43 |
| flat 100k | ingest | 1 | 61.09 / 61.07 | 45.59 / 45.57 | 531511 / 531427 | 420.66 / 424.22 | 468.21 / 469.63 |
| hnsw 10k | ingest | 1 | 8.45 / 7.97 | 5.51 / 5.04 | 50912 / 50854 | 60.99 / 59.57 | 60.99 / 59.57 |

## Allocation and GC costs

| Fixture | Phase | Workers | Bytes/unit | Allocs/unit | GC cycles | Pause ms | GC CPU ms |
|---|---|---:|---:|---:|---:|---:|---:|
| flat 10k | filtered | 1 | 115887.5 / 115887.4 | 731.79 / 731.79 | 16.0 / 16.0 | 0.252 / 0.733 | 42.67 / 46.95 |
| flat 10k | get | 1 | 967.9 / 967.9 | 8.99 / 8.99 | 12.0 / 12.0 | 0.286 / 0.166 | 27.48 / 25.25 |
| flat 10k | get | 8 | 968.0 / 968.0 | 8.99 / 8.99 | 9.0 / 9.0 | 0.500 / 2.162 | 35.09 / 48.42 |
| flat 10k | ingest | 1 | 2773.9 / 2772.8 | 12.33 / 12.32 | 6.0 / 6.0 | 0.517 / 0.255 | 11.42 / 8.41 |
| flat 10k | metadata | 1 | 209654.0 / 209651.7 | 830.02 / 830.02 | 27.0 / 27.0 | 1.529 / 0.515 | 61.07 / 67.58 |
| flat 10k | mixed | 10 | 1614.4 / 1562.9 | 16.34 / 14.53 | 1.0 / 1.0 | 0.000 / 0.000 | 4.67 / 4.23 |
| flat 10k | top10 | 1 | 11640.2 / 11640.2 | 90.97 / 90.97 | 2.0 / 2.0 | 0.000 / 0.078 | 0.30 / 4.47 |
| flat 10k | top10 | 8 | 11640.1 / 11640.1 | 90.97 / 90.97 | 3.0 / 3.0 | 3.808 / 3.169 | 20.25 / 17.04 |
| flat 10k | update | 1 | 7342.3 / 6831.9 | 83.11 / 65.02 | 0.0 / 0.0 | 0.000 / 0.000 | 0.00 / 0.00 |
| flat 100k | filtered | 1 | 116059.8 / 116059.8 | 732.00 / 732.00 | 0.0 / 0.0 | 0.000 / 0.000 | 0.00 / 0.00 |
| flat 100k | get | 1 | 968.0 / 968.0 | 9.00 / 9.00 | 2.0 / 2.0 | 0.000 / 0.000 | 52.94 / 51.82 |
| flat 100k | get | 8 | 968.0 / 968.0 | 9.00 / 9.00 | 1.0 / 1.0 | 0.000 / 0.000 | 27.58 / 31.64 |
| flat 100k | ingest | 1 | 5449.9 / 5449.1 | 12.16 / 12.15 | 19.0 / 19.0 | 1.564 / 0.555 | 217.36 / 176.26 |
| flat 100k | metadata | 1 | 2124707.8 / 2124707.5 | 8047.02 / 8047.01 | 40.0 / 39.0 | 1.165 / 2.199 | 1291.67 / 1293.01 |
| flat 100k | mixed | 10 | 1610.4 / 1559.4 | 16.34 / 14.53 | 0.0 / 0.0 | 0.000 / 0.000 | 0.00 / 0.00 |
| flat 100k | top10 | 1 | 11658.1 / 11658.3 | 91.02 / 91.02 | 0.0 / 0.0 | 0.000 / 0.000 | 0.00 / 0.00 |
| flat 100k | top10 | 8 | 11658.1 / 11658.1 | 91.01 / 91.01 | 0.0 / 0.0 | 0.000 / 0.000 | 0.00 / 0.00 |
| flat 100k | update | 1 | 7443.5 / 6946.9 | 83.06 / 65.07 | 0.0 / 0.0 | 0.000 / 0.000 | 0.00 / 0.00 |
| hnsw 10k | filtered | 1 | 123096.4 / 123085.1 | 830.96 / 830.94 | 31.5 / 34.0 | 1.460 / 1.080 | 108.12 / 90.96 |
| hnsw 10k | get | 1 | 967.9 / 967.9 | 8.99 / 8.99 | 11.0 / 12.0 | 0.000 / 0.000 | 31.37 / 25.65 |
| hnsw 10k | get | 8 | 968.0 / 967.9 | 8.99 / 8.99 | 8.0 / 9.0 | 1.676 / 2.465 | 33.04 / 25.76 |
| hnsw 10k | ingest | 1 | 2589.5 / 2589.5 | 12.31 / 12.31 | 6.0 / 6.0 | 0.000 / 0.000 | 4.20 / 12.58 |
| hnsw 10k | metadata | 1 | 209648.5 / 209648.6 | 830.01 / 830.01 | 24.5 / 26.0 | 0.000 / 1.759 | 62.24 / 61.14 |
| hnsw 10k | mixed | 10 | 1499.2 / 1501.7 | 13.11 / 13.11 | 0.0 / 1.0 | 0.000 / 0.000 | 0.00 / 2.47 |
| hnsw 10k | top10 | 1 | 12264.1 / 12264.1 | 100.00 / 100.00 | 4.0 / 4.0 | 0.497 / 0.000 | 8.12 / 9.14 |
| hnsw 10k | top10 | 8 | 12264.1 / 12264.1 | 100.00 / 100.00 | 6.0 / 6.0 | 4.118 / 3.625 | 30.72 / 41.31 |
| hnsw 10k | update | 1 | 6227.9 / 6230.0 | 50.81 / 50.81 | 0.0 / 0.0 | 0.000 / 0.000 | 0.00 / 0.00 |

## Full single-client report

One pass per version of the [13-workload report](cmd/report/main.go) using `-scale 1000 -samples 1000`, v1.3.0 first. Each pass uses a fresh database, 3D vectors and system sampling. Single passes provide coverage only. Rates are operations per second and p99 is in microseconds.

| Area | Operation | v1.3.0/s | v1.4.1/s | v1.3.0 p99 | v1.4.1 p99 |
|---|---|---:|---:|---:|---:|
| Relational | Point lookup | 18143.35 | 17248.67 | 173.700 | 198.700 |
| Relational | Filtered range scan | 2958.38 | 2956.95 | 794.200 | 802.400 |
| Relational | Write/update | 858.56 | 907.85 | 2101.500 | 1848.900 |
| Vector | Top-K similarity search | 63692.64 | 64786.56 | 56.200 | 52.700 |
| Vector | Filtered vector search | 1301.84 | 1274.64 | 1762.100 | 1614.700 |
| Vector | Insert | 664.91 | 683.37 | 2639.900 | 2554.000 |
| Graph | 1-hop traversal | 713.79 | 705.60 | 2570.900 | 2573.600 |
| Graph | Multi-hop traversal | 739.48 | 787.22 | 3118.300 | 2328.300 |
| Graph | Edge write | 2588.04 | 2999.70 | 881.500 | 663.400 |
| Temporal | Point-in-time AS OF | 3140.47 | 3067.30 | 942.500 | 1013.400 |
| Temporal | Time-range scan | 722.64 | 716.34 | 2334.800 | 2229.600 |
| Temporal | Timestamped append | 675.46 | 678.31 | 2549.600 | 2594.900 |
| Hybrid | Historical vector search | 1689.95 | 1738.30 | 1672.400 | 1587.700 |
