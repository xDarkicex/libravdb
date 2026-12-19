# HNSW distance costs after the memory changes

## Final confirmation

[Six alternating pairs](memory_hnsw_final.csv) compared the combined
changes against master 0128d017. Each fixture ran in a new process.
The 10k HNSW fixture used the full suite and flat 100k used the two
post-ingest Get bursts. Results show median throughput and median
per-run p99. Ingest throughput counts rows, with latency per 1,000-row
batch. All other phases count calls.

| Index | Rows | Phase | Workers | Master/s | Final/s | Change | Master p99 µs | Final p99 µs |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| hnsw | 10000 | ingest | 1 | 11030.4 | 19702.0 | 78.62% | 133275.75 | 74718.1 |
| hnsw | 10000 | metadata | 1 | 9703.8 | 19630.3 | 102.29% | 365.5 | 208.2 |
| hnsw | 10000 | get | 1 | 1252890.0 | 1651745.8 | 31.83% | 3.5 | 2.1 |
| hnsw | 10000 | get | 8 | 2611923.0 | 3132605.0 | 19.93% | 13.3 | 15.95 |
| hnsw | 10000 | top10 | 1 | 1607.6 | 2860.6 | 77.94% | 1191.95 | 803.85 |
| hnsw | 10000 | top10 | 8 | 8376.6 | 10620.3 | 26.79% | 2372 | 2033.9 |
| hnsw | 10000 | filtered | 1 | 1327.7 | 2530.7 | 90.6% | 1402.7 | 843 |
| hnsw | 10000 | update | 1 | 470.2 | 1188.0 | 152.68% | 4090.65 | 1838.8 |
| hnsw | 10000 | mixed | 10 | 5524.2 | 12387.6 | 124.24% | 2211.1 | 1091.8 |
| flat | 100000 | ingest | 1 | 96181.9 | 127827.2 | 32.9% | 48851.25 | 49711.5 |
| flat | 100000 | get-first | 8 | 3274100.8 | 3472582.5 | 6.06% | 10.65 | 6.45 |
| flat | 100000 | get-repeat | 8 | 3287968.9 | 3824890.6 | 16.33% | 11.15 | 6.05 |

Every phase above beat master on throughput in all six pairs. HNSW
live heap after ingest fell from 8.44 to 4.64 MiB. Flat 100k peak RSS
fell from 456.36 to 328.55 MiB and live heap from 61.09 to 27.53 MiB.
Some costs remained higher. In particular, HNSW eight-reader Get p99
rose from 13.30 to 15.95 µs in this short test. Flat 100k batch ingest
p99 rose 1.8%, and the first Get burst incurred 4,443 faults versus 933.

The [longer HNSW Get check](memory_hnsw_long_get.csv) used two million
calls split into two bursts after 10k ingest in each of six paired runs.
First-burst p99 fell from 9.80 to 9.00 µs and repeat p99 from 11.25
to 8.15 µs. Throughput rose 20.14% and 7.56% respectively. These bursts
start directly after the standard warmup, so the result does not rule
out a tail-latency cost in the shorter mixed sequence.

Short flat 10k metadata throughput was 12.70% below the AVX-only build
in the flat comparison below. The [longer flat check](memory_hnsw_long_flat.csv)
used 10,000 metadata calls and one million serial Gets per build in all
six orders. Metadata throughput was 0.92% below the AVX-only build and
92.55% above master. Serial Get was 1.04% and 16.81% higher, respectively.

## Investigation

The earlier [post-ingest comparison](memory_bursts.md) showed small HNSW
ingest and top-10 deficits. In this run the pre-fix medians varied around
master. A larger cost was present in both builds.

## Profile and changes

On the Core Ultra 5 236V, Go CPU profiles of the HNSW fixture attributed
30.9% of master samples and 33.5% of pre-fix samples directly to
L2DistanceAVX2 and L2Distance4AVX2 combined. In the generated amd64
assembly, both functions used YMM instructions then legacy MOVSS to
store results. Returning to SSE with dirty upper halves can stall the CPU.

The generator now emits VZEROUPPER after the last reduction and scalar
tail, before the first legacy SSE instruction. The six affected routines
cover dot product, L2, four-way L2, four- and eight-way pointer L2 and
the eight-way cutoff predicate. The low 128 bits holding each scalar
result survive. Graph construction, search parameters, candidate order,
durability and the on-disk format are unchanged.

A local differential check compared all 43,008 output words bit for bit
against the old assembly. It used seeded float32 inputs with distinct
offsets at every dimension from 1 through 2,048, including cutoff equality,
the next representable cutoff and NaN. All matched. The architecture test
now uses different data in each lane and covers short tails.

| 128-dimensional kernel | Before ns/call | After ns/call |
|---|---:|---:|
| L2 | 119.65 | 4.97 |
| L2 x4 | 142.55 | 17.93 |
| Dot product | 118.10 | 4.75 |

Four samples per build in ABBA order, medians. These hot-cache calls
include scalar Go accumulation. Actual graph traversal also pays for
neighbor selection, memory accesses and result materialization.
The improvement depends on CPU transition costs and AVX2/FMA support.

## Database measurements

Windows amd64, Go 1.27.5, fresh processes, six rounds using all permutations
of three builds. [Full raw measurements](memory_hnsw.csv) and
[post-ingest bursts](memory_hnsw_bursts.csv) use the same report harness.
Base is master 0128d017 with memory v1.3.0, prev is the previous local
build with label sharing and memory v1.4.1, and fix adds the generated
assembly change. The table shows median rows/s for ingest and calls/s
otherwise. Wins are paired against master. The fixture uses 128 dimensions,
squared L2, 100 distinct buckets and HNSW parameters 16, 100, 64.

| Index | Rows | Workload | Workers | Master | Previous | AVX fix | vs master | vs previous | Wins |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| hnsw | 10000 | ingest | 1 | 11194.7 | 11359.3 | 19238.8 | 71.86% | 69.37% | 6/6 |
| hnsw | 10000 | metadata | 1 | 9525.6 | 19753.5 | 19299.5 | 102.61% | -2.3% | 6/6 |
| hnsw | 10000 | get | 1 | 1227319.1 | 1401095.8 | 1664172.5 | 35.59% | 18.78% | 6/6 |
| hnsw | 10000 | get | 8 | 2581949.1 | 2836052.2 | 3184679.2 | 23.34% | 12.29% | 6/6 |
| hnsw | 10000 | top10 | 1 | 1620.0 | 1616.2 | 2919.2 | 80.2% | 80.63% | 6/6 |
| hnsw | 10000 | top10 | 8 | 8383.6 | 8236.5 | 10747.3 | 28.19% | 30.48% | 6/6 |
| hnsw | 10000 | filtered | 1 | 1337.0 | 1465.7 | 2529.1 | 89.15% | 72.55% | 6/6 |
| hnsw | 10000 | update | 1 | 472.1 | 690.6 | 1174.5 | 148.75% | 70.06% | 6/6 |
| hnsw | 10000 | mixed | 10 | 5545.9 | 8352.1 | 12253.5 | 120.95% | 46.71% | 6/6 |
| flat | 100000 | ingest | 1 | 97170.9 | 129005.8 | 128042.3 | 31.77% | -0.75% | 6/6 |
| flat | 100000 | metadata | 1 | 1040.5 | 1738.5 | 1749.0 | 68.1% | 0.6% | 6/6 |
| flat | 100000 | get | 1 | 1101444.6 | 1302444.4 | 1291411.6 | 17.25% | -0.85% | 6/6 |
| flat | 100000 | get | 8 | 3284450.2 | 3594848.4 | 3558523.4 | 8.34% | -1.01% | 5/6 |
| flat | 100000 | top10 | 1 | 180.3 | 187.7 | 184.5 | 2.32% | -1.7% | 5/6 |
| flat | 100000 | top10 | 8 | 961.5 | 972.2 | 952.1 | -0.98% | -2.07% | 2/6 |
| flat | 100000 | filtered | 1 | 178.5 | 186.4 | 185.5 | 3.96% | -0.49% | 6/6 |
| flat | 100000 | update | 1 | 858.7 | 2083.4 | 2021.3 | 135.38% | -2.98% | 6/6 |
| flat | 100000 | mixed | 10 | 8805.7 | 20981.1 | 21507.2 | 144.24% | 2.51% | 6/6 |
| flat | 10000 | ingest | 1 | 142261.8 | 188523.7 | 187288.0 | 31.65% | -0.66% | 6/6 |
| flat | 10000 | metadata | 1 | 9625.8 | 19535.1 | 19795.0 | 105.65% | 1.33% | 6/6 |
| flat | 10000 | get | 1 | 1368434.0 | 1660514.9 | 1508854.3 | 10.26% | -9.13% | 5/6 |
| flat | 10000 | get | 8 | 2928051.4 | 3130650.1 | 3066731.0 | 4.74% | -2.04% | 4/6 |
| flat | 10000 | top10 | 1 | 1908.3 | 1909.6 | 1884.6 | -1.24% | -1.31% | 4/6 |
| flat | 10000 | top10 | 8 | 8848.9 | 9669.9 | 9548.4 | 7.9% | -1.26% | 5/6 |
| flat | 10000 | filtered | 1 | 1538.3 | 1660.3 | 1640.6 | 6.65% | -1.19% | 6/6 |
| flat | 10000 | update | 1 | 875.1 | 2063.7 | 2024.0 | 131.29% | -1.93% | 6/6 |
| flat | 10000 | mixed | 10 | 8847.1 | 20770.7 | 20879.4 | 136% | 0.52% | 6/6 |
| flat | 100000 | get-first | 8 | 3231384.0 | 3395702.4 | 3438795.0 | 6.42% | 1.27% | 6/6 |
| flat | 100000 | get-repeat | 8 | 3294964.8 | 3842259.9 | 3813639.9 | 15.74% | -0.74% | 6/6 |

HNSW top-10 p99 fell from 1,203 to 722 µs with one reader and from
2,312 to 1,984 µs with eight. HNSW live heap after ingest was 4.65 MiB
versus 8.45 MiB on master and 4.64 MiB previously. Peak RSS through the
eight-reader search was 63.0 MiB versus 76.8 MiB on master.

Flat 100k ingest used 27.53 MiB of live heap versus 61.09 MiB on master.
Peak RSS fell from 461.4 to 330.0 MiB. The first Get burst won all six
pairs against master, with median p99 of 6.25 versus 11.05 µs. First-burst
faults remained elevated at 5,145 versus 772. The flat scan uses a
separate scalar distance loop.

## Flat scan follow-up

The scalar L2 loop now loads and subtracts four elements at a time.
It still adds each squared difference sequentially in the original order,
including the final zero to three dimensions. A test checks the result
bits against the old loop at every length from 0 through 1,025.

The [flat comparison](memory_hnsw_flat.csv) repeated all six build orders.
Here prev is the AVX fix and fix adds the scalar loop. This run used a Go
source overlay for the loop before formatting and comments. At 100k,
eight-reader top-10 p99 fell from 11.19 ms on master to 9.75 ms. After
ingest, peak RSS was 328.7 MiB versus 451.3 MiB and live heap was 27.53
versus 61.07 MiB.

| Index | Rows | Workload | Workers | Master | AVX fix | Both fixes | vs master | vs AVX fix | Wins |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| flat | 100000 | ingest | 1 | 94403.9 | 126888.9 | 126619.3 | 34.13% | -0.21% | 6/6 |
| flat | 100000 | metadata | 1 | 1036.3 | 1734.0 | 1719.5 | 65.92% | -0.84% | 6/6 |
| flat | 100000 | get | 1 | 1076307.1 | 1297629.5 | 1290182.5 | 19.87% | -0.57% | 6/6 |
| flat | 100000 | get | 8 | 3347577.4 | 3780573.5 | 3749535.5 | 12.01% | -0.82% | 5/6 |
| flat | 100000 | top10 | 1 | 173.9 | 185.8 | 189.1 | 8.74% | 1.82% | 6/6 |
| flat | 100000 | top10 | 8 | 941.5 | 953.1 | 1006.0 | 6.85% | 5.55% | 6/6 |
| flat | 100000 | filtered | 1 | 174.2 | 185.2 | 187.9 | 7.87% | 1.42% | 5/6 |
| flat | 100000 | update | 1 | 866.5 | 2043.5 | 2084.8 | 140.6% | 2.02% | 6/6 |
| flat | 100000 | mixed | 10 | 8866.4 | 20997.8 | 20551.3 | 131.79% | -2.13% | 6/6 |
| flat | 10000 | ingest | 1 | 141652.8 | 186161.7 | 183941.3 | 29.85% | -1.19% | 6/6 |
| flat | 10000 | metadata | 1 | 10667.3 | 19933.1 | 17401.0 | 63.12% | -12.7% | 6/6 |
| flat | 10000 | get | 1 | 1344572.2 | 1327962.4 | 1389970.4 | 3.38% | 4.67% | 3/6 |
| flat | 10000 | get | 8 | 2884681.2 | 2965048.3 | 3103463.1 | 7.58% | 4.67% | 6/6 |
| flat | 10000 | top10 | 1 | 1895.9 | 1909.2 | 1931.9 | 1.9% | 1.19% | 5/6 |
| flat | 10000 | top10 | 8 | 9182.5 | 9701.5 | 9783.0 | 6.54% | 0.84% | 5/6 |
| flat | 10000 | filtered | 1 | 1532.1 | 1664.1 | 1675.4 | 9.35% | 0.67% | 6/6 |
| flat | 10000 | update | 1 | 882.6 | 2110.3 | 2062.3 | 133.65% | -2.28% | 6/6 |
| flat | 10000 | mixed | 10 | 8988.3 | 21532.5 | 21026.5 | 133.93% | -2.35% | 6/6 |

## Reproduction

Use the same benchmark test files in each tree with that tree's own
dependency versions. Run the timed comparisons without profiling. For a
separate HNSW profile and microbenchmark, use PowerShell 7 from the root.

```powershell
$env:LIBRAVDB_BASELINE = 'hnsw'
$env:LIBRAVDB_ROWS = '10000'
go test -c -o report.exe ./benchmark/cmd/report
./report.exe -test.run='^TestMemoryBaseline$' -test.cpuprofile=hnsw.cpu -test.v
go tool pprof -top ./report.exe hnsw.cpu
go test ./internal/util/simd -run '^$' -bench '^BenchmarkAVX2DistanceReturn$' -benchtime 200ms -count 4
```
