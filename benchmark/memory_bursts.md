# Eight-reader Get after flat 100k ingest

On Windows amd64 (Core Ultra 5 236V, Go 1.27.5), the first burst beat
master in 11 of 12 paired runs across two experiments. The result applies
to this repeated-label workload. Unique labels and multi-field metadata
may see little benefit.

## Where faults appeared

In a diagnostic run, master entered Get with 151 MiB of idle, unreleased
Go heap. The earlier optimized build entered with 73 MiB after cutting
checkpoint allocations. At 119 MiB of cumulative read allocations that
build had exhausted its idle heap and incurred 1,432 faults. By 141 MiB
the fault count reached 7,662, HeapSys grew from 155 to 179 MiB and RSS
grew from 333 to 357 MiB. Sampling runtime.ReadMemStats during the run
perturbs timing so these samples are excluded from throughput results.
This points to touching more pages as the heap grows. Windows counts
soft faults too, so the counters cannot establish disk I/O or attribute
every fault to a specific allocation.

The storage engine now shares private immutable maps for repeated single
string labels during publication and recovery. Each collection retains up
to 256 distinct pairs, including deleted labels, until the collection is
discarded. Keys over 64 bytes and values over 128 bytes bypass the cache.
Updates replace maps. Public reads keep independent mutable copies.
The file format, durability settings and runtime GC policy are unchanged.

## Measurements

[Six rounds in all build orders](memory_bursts.csv) used master 0128d017
with memory v1.3.0 (base), the pre-sharing build (read) and the working
tree (fix), both with v1.4.1. Each process ingested 100 batches of 1,000
128-dimensional vectors with one indexed bucket field cycling through 100
strings. After the usual 16 metadata, search and filter checks, eight
workers issued one million Gets twice. The two get rows appear in order.
Each phase ends with an untimed GC for heap measurements. Results are
medians, with percentage changes computed from unrounded medians.

| Metric | Master | Before sharing | Working tree |
|---|---:|---:|---:|
| Ingest rows/s | 95,085 | 125,824 | 126,678 |
| Peak RSS at ingest, MiB | 449.2 | 374.2 | 330.7 |
| Live heap after ingest, MiB | 61.1 | 61.1 | 27.5 |
| Scannable heap after ingest, MiB | 45.6 | 45.6 | 17.4 |
| First Get calls/s | 3,156,766 | 2,944,587 | 3,470,456 |
| First Get p99, µs | 10.55 | 11.20 | 6.80 |
| First Get faults | 983.5 | 20,083 | 3,896 |
| First Get GC cycles | 10 | 9 | 18 |
| First Get GC CPU, ms | 288 | 295 | 283 |
| Repeat Get calls/s | 3,223,314 | 3,435,451 | 3,820,142 |
| Repeat Get p99, µs | 10.5 | 10.4 | 7.1 |

First-burst throughput improved 9.94% over master and 17.86% over the
previous build. Faults fell 80.6% versus the previous build but remained
above master. Allocations stayed at 888 B per Get versus 968 B on master.
The smaller heap collected more frequently with similar total GC CPU.

[Six additional alternating pairs](memory_bursts_check.csv) used the
permanent benchmark with explicit phase names and heap counters. First
Get rose from 3.270M to 3.420M calls/s (+4.56%, six wins), p99 fell from
10.5 to 6.9 µs, and repeat Get improved 14.85%. Median idle unreleased
heap before the first burst was 160 MiB on master and 60 MiB on the
working tree. First-burst faults were 872 and 5,180 respectively.

To reproduce, build the report test binary on both revisions using the
same benchmark/cmd/report test files and each revision's own go.mod.
Alternate process order each round. From each checkout in PowerShell 7 run

```powershell
$env:LIBRAVDB_BASELINE = 'flat'
$env:LIBRAVDB_ROWS = '100000'
$env:LIBRAVDB_BASELINE_GET_BURSTS = '1'
go test -count=1 -v -run '^TestMemoryBaseline$' ./benchmark/cmd/report
```

## Normal workload order

[Full measurements](memory_bursts_full.csv) use six rounds with fresh
processes per fixture. The additional prev control is an earlier read
optimization build before the final vector copy and lock padding changes.
The table compares base and fix only. Units are rows/s for ingest and
calls/s otherwise. Wins count paired throughput improvements.

HNSW ingest and three top-10 medians were below master by 0.75–1.77%.
Six pairs cannot establish equivalence. Flat 10k ingest also trailed
the earlier prev control by 5.08% while remaining 26.36% above master.

| Index | Rows | Phase | Workers | Master | Working tree | Change | Wins |
|---|---:|---|---:|---:|---:|---:|---:|
| flat | 10000 | ingest | 1 | 143198.0 | 180945.2 | 26.36% | 6/6 |
| flat | 10000 | metadata | 1 | 9631.3 | 19596.5 | 103.47% | 6/6 |
| flat | 10000 | get | 1 | 1289549.8 | 1381061.7 | 7.1% | 3/6 |
| flat | 10000 | get | 8 | 2868594.5 | 2987095.2 | 4.13% | 3/6 |
| flat | 10000 | top10 | 1 | 1879.3 | 1882.9 | 0.19% | 5/6 |
| flat | 10000 | top10 | 8 | 9336.7 | 9640.2 | 3.25% | 4/6 |
| flat | 10000 | filtered | 1 | 1560.9 | 1663.8 | 6.6% | 5/6 |
| flat | 10000 | update | 1 | 868.8 | 2109.8 | 142.84% | 6/6 |
| flat | 10000 | mixed | 10 | 8809.8 | 20626.3 | 134.13% | 6/6 |
| flat | 100000 | ingest | 1 | 96289.4 | 126114.8 | 30.97% | 6/6 |
| flat | 100000 | metadata | 1 | 1032.5 | 1750.3 | 69.53% | 6/6 |
| flat | 100000 | get | 1 | 1106081.6 | 1290665.8 | 16.69% | 6/6 |
| flat | 100000 | get | 8 | 3376043.8 | 3706327.1 | 9.78% | 6/6 |
| flat | 100000 | top10 | 1 | 178.5 | 185.6 | 3.97% | 6/6 |
| flat | 100000 | top10 | 8 | 959.8 | 952.5 | -0.76% | 2/6 |
| flat | 100000 | filtered | 1 | 172.6 | 181.9 | 5.37% | 4/6 |
| flat | 100000 | update | 1 | 880.2 | 2082.9 | 136.63% | 6/6 |
| flat | 100000 | mixed | 10 | 8950.6 | 21174.5 | 136.57% | 6/6 |
| hnsw | 10000 | ingest | 1 | 11197.7 | 11030.8 | -1.49% | 2/6 |
| hnsw | 10000 | metadata | 1 | 10456.5 | 19953.5 | 90.82% | 6/6 |
| hnsw | 10000 | get | 1 | 1254451.6 | 1312716.7 | 4.64% | 3/6 |
| hnsw | 10000 | get | 8 | 2625865.9 | 2650510.3 | 0.94% | 4/6 |
| hnsw | 10000 | top10 | 1 | 1620.7 | 1592.0 | -1.77% | 1/6 |
| hnsw | 10000 | top10 | 8 | 8315.2 | 8252.7 | -0.75% | 2/6 |
| hnsw | 10000 | filtered | 1 | 1339.5 | 1501.4 | 12.08% | 6/6 |
| hnsw | 10000 | update | 1 | 474.2 | 685.3 | 44.51% | 6/6 |
| hnsw | 10000 | mixed | 10 | 5536.5 | 8608.2 | 55.48% | 6/6 |
