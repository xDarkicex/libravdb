# Point reads with cached labels

On a four-processor Windows runner, short HNSW Get p99 was 4.25 µs
against 4.50 µs on master. The candidate beat master on p99 in nine
of twelve pairs. The [previous test](memory_get_tail.md) used a Core
Ultra 5 236V. The runner also measured the original PR below master
on p99, so this comparison cannot establish recovery on that Intel host.

## What changed

A row with an interned string label now stores its one-based index in
the collection's bounded label cache. Get copies the vector and builds
a caller-owned map from the cached field and boxed value, skipping map
iteration. Slot zero uses the ordinary deep copy, including for nested
values and cache overflow. Updates replace both fields together under
the engine lock. Snapshots omit the slot and recovery rebuilds it from
metadata. No change to the WAL, snapshot encoding or GC settings is
required.

## Windows comparison

[Raw measurements](memory_label_reads.csv) from [the Windows job](https://github.com/xDarkicex/libravdb/actions/runs/50442107074)
use Go 1.27.5 on AMD EPYC 9V45, four logical processors. Each build
uses its own production sources and dependencies with the same
TestMemoryBaseline fixture. The CSV labels are master (0128d017),
prev (9510ebbd, the reviewed compact PR), and slot (9261414).
Each fixture uses a fresh process. Six rounds cover all build orders.
Short runs repeat the orders twice, ending immediately after the
100,000 concurrent Gets following metadata and serial Get. Results
are medians of per-process measurements.

| Metric | Master | Reviewed PR | Label slots |
|---|---:|---:|---:|
| Short HNSW 10k, eight readers, calls/s | 2,935,212 | 2,989,654 | 3,182,295 |
| Short HNSW p99, µs | 4.50 | 4.35 | 4.25 |
| Short HNSW GC cycles | 8 | 15 | 14 |
| Full HNSW 10k, eight readers, calls/s | 2,833,415 | 2,790,187 | 3,112,429 |
| Full HNSW p99, µs | 4.90 | 4.45 | 4.30 |
| Flat 100k, eight readers, calls/s | 1,965,136 | 2,279,089 | 2,449,939 |
| Flat 100k, eight readers, p99 µs | 6.40 | 5.00 | 4.65 |
| Flat 10k serial, calls/s | 1,621,444 | 1,888,476 | 2,095,622 |
| Flat 100k live heap after ingest, MiB | 61.03 | 19.79 | 19.80 |
| Flat 100k peak RSS at ingest, MiB | 467.05 | 315.99 | 316.31 |
| Flat 100k first million Gets, calls/s | 1,938,852 | 2,394,232 | 2,593,540 |
| First burst process faults | 1,132.5 | 197 | 379.5 |
| Repeat burst process faults | 9.5 | 107.5 | 10 |

Flat 100k concurrent and flat 10k serial throughput beat both
comparators in all six pairs. First-burst faults remained below master
while increasing from the reviewed PR. In normal order the flat 100k
concurrent phase incurred 2,748.5 faults versus 5 on master and 2,990.5
on the PR. Windows counts soft faults. Flat 10k concurrent p99 rose
to 5.40 µs from 4.75 on master and 4.60 on the PR.

HNSW ingest and top-10 search improved over the reviewed PR by 3.1%,
7.3% (serial search) and 4.8% (eight readers). The eight-reader HNSW
search rate was still 2.3% below master on this runner. Flat 100k serial
search was 0.7% below master.

## Separate Linux diagnostics

One instrumented short run per build on a Core i3-10110U with Go
1.27.5 recorded 11.8, 12.4 and 13.7 ms of GC mark assist CPU for
master, reviewed PR and label slots respectively. Runtime traces showed
scheduler delays around GC start and mark completion. Mutex profiles
attributed under 0.4 ms of cumulative delay to Get in each run. Tracing
itself affected scheduling. These samples do not identify a single
cause for the Windows tail or show a reduction in GC assists.

## Earlier storage layout

The previous optimized local build in the original review has no commit.
For a [separate six-round check](https://github.com/xDarkicex/libravdb/actions/runs/50443347295)
on a Windows AMD EPYC 7763 runner with four logical processors, we
approximated it by restoring the vector slot storage, change blocks and
corresponding snapshot size calculation from 40470ea in 9510ebbd.
In [these data](memory_label_precompact.csv) only, prev denotes that
reconstruction. All runs stopped after concurrent Get. Compare builds
within the same job because the two hosts differ.

| Metric | Master | Reconstructed | Label slots |
|---|---:|---:|---:|
| HNSW 10k, eight readers, calls/s | 1,595,074 | 1,678,962 | 1,698,212 |
| HNSW p99, µs | 9.45 | 7.80 | 7.40 |
| Flat 100k, eight readers, calls/s | 1,515,251 | 1,719,452 | 1,718,460 |
| Flat 100k p99, µs | 9.00 | 8.05 | 7.55 |
| Flat 10k serial, calls/s | 976,490 | 1,109,872 | 1,239,657 |

Flat 100k concurrent throughput was within 0.06% of the reconstructed
build by median. Individual pairs ranged from −18.1% to +20.3%, with
two wins in six. This does not establish a consistent speedup. A separate
six-pair Linux check on the Core i3 measured 1.83M versus 1.94M calls/s
(−5.6%) for flat 100k and 2.32M versus 2.22M (+4.6%) for HNSW.
