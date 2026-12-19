# Page faults and short concurrent reads

See the [label slot follow-up](memory_label_reads.md) for later measurements on a different Windows host.

First-burst faults fell 84.8% from the previous build and 17.0%
from master in the six-round comparison. Short HNSW Get p99 remains
open. In the [final twelve-round check](memory_get_tail_check.csv),
the compact and previous builds both measured 17.50 µs versus 13.70
on master. The compact build completed 2.97M calls/s versus 2.66M on
master and 3.04M previously. It beat master in eleven throughput pairs.

| Final short HNSW check | Master | Previous | Compact |
|---|---:|---:|---:|
| Median latency, µs | 1.00 | 0.85 | 0.85 |
| p95, µs | 2.85 | 2.40 | 2.45 |
| p99, µs | 13.70 | 17.50 | 17.50 |
| Process faults | 2,205.5 | 1,411 | 1,315 |
| GC cycles | 8 | 13 | 14.5 |
| Allocated bytes/call | 968 | 888 | 888 |

Fewer faults did not eliminate the short HNSW tail. GC frequency
remains higher with a smaller live heap. These measurements do not
establish how much of p99 comes from GC, scheduling or contention.

## What the profiles showed

The earlier [HNSW comparison](memory_hnsw.md) found more faults in
the first million flat Gets and higher p99 in a much shorter concurrent
HNSW run. The two tests have different starting conditions. Flat runs
right after the ingest warmup. HNSW runs after metadata lookup and
100,000 serial Gets.

In a diagnostic run of the previous build, flat entered Get with about
58 MiB of idle unreleased Go heap. After 188 MiB of accumulated read
allocations, the process had incurred 1,543 faults. By 415 MiB it had
incurred 3,385. HeapSys stayed near 115 MiB while HeapReleased fell
from 17 to 6 MiB. The working set grew as previously released pages
came back into use. Windows counts soft faults too. These process
counters cannot identify a specific faulting instruction or prove disk I/O.

HNSW started with about 6 MiB of idle unreleased heap. In one 100,000-call
run, about 85 MiB was allocated and 12 collections completed. Repeating
the same reads with fewer faults still produced variable tails. Separate
diagnostics showed time spent assisting GC on allocating goroutines.
Sampling the heap during a phase changes its timing, so only the original
unmodified phase timer contributes to the comparisons below.

## Storage changes

The heap profile attributed about 6.6 MiB to appended change blocks and
3.6 MiB to vector-slot bookkeeping at 100k. The new storage layout keeps
a base pointer per slot and the actual aligned width per allocator segment.
The allocator can round up the requested size. Returning a slot uses the
width reported by the allocator that owns it.

For a complete block of 256 consecutive record puts in one collection,
the change feed stores the collection and starting LSN once. It packs
IDs into a string with 16-bit byte offsets. The existing column layout
handles partial blocks, mixed operations, missing LSNs, graph fields
and ID totals above 65,535 bytes. A reader holding a snapshot never
needs to observe a block changing representation.

The tests compare packed and unpacked snapshot bytes, check the decoded
changes and graph commit filter, and exercise slot replacement and
deletion across directory growth and multiple allocator segments.
The public Get ownership contract, GC settings, WAL and file format
are unchanged.

## Method

Windows amd64, Core Ultra 5 236V, Go 1.27.5. Each fixture runs in a
fresh process. Six rounds cover all permutations of master 0128d017
with memory v1.3.0 (base), the previous AVX2 and flat-loop build
(prev), and the working tree (fix). Both local builds use memory
v1.4.1. All use the same benchmark source. See the [runner
instructions](README.md) for environment variables. The dependency
runner alone varies only the module version, so use each revision's
own production sources to compare database changes.

## Storage comparison

The [full run](memory_get_tail.csv) covers the normal workload order.
Throughput is the median of six processes per build in rows/s for ingest
and calls/s otherwise. Wins count pairs faster than master.

| Index | Rows | Phase | Workers | Master | Previous | Compact | vs master | vs previous | Wins |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| hnsw | 10000 | ingest | 1 | 11050.0 | 18947.4 | 19927.8 | 80.34% | 5.17% | 6/6 |
| hnsw | 10000 | metadata | 1 | 10003.6 | 19199.4 | 19347.0 | 93.4% | 0.77% | 6/6 |
| hnsw | 10000 | get | 1 | 1255173.8 | 1663840.7 | 1645695.8 | 31.11% | -1.09% | 6/6 |
| hnsw | 10000 | get | 8 | 2685881.2 | 3095223.7 | 2945462.6 | 9.66% | -4.84% | 6/6 |
| hnsw | 10000 | top10 | 1 | 1609.1 | 2725.8 | 2836.0 | 76.24% | 4.04% | 6/6 |
| hnsw | 10000 | top10 | 8 | 8343.5 | 10608.2 | 10763.1 | 29% | 1.46% | 6/6 |
| hnsw | 10000 | filtered | 1 | 1326.4 | 2433.0 | 2602.4 | 96.2% | 6.96% | 6/6 |
| hnsw | 10000 | update | 1 | 472.4 | 1200.5 | 1199.0 | 153.83% | -0.12% | 6/6 |
| hnsw | 10000 | mixed | 10 | 5503.7 | 12378.9 | 12075.9 | 119.41% | -2.45% | 6/6 |
| flat | 100000 | ingest | 1 | 95105.8 | 127616.4 | 127506.9 | 34.07% | -0.09% | 6/6 |
| flat | 100000 | metadata | 1 | 1035.2 | 1738.9 | 1662.6 | 60.6% | -4.38% | 6/6 |
| flat | 100000 | get | 1 | 1084815.3 | 1288365.8 | 1276523.3 | 17.67% | -0.92% | 6/6 |
| flat | 100000 | get | 8 | 3335813.4 | 3627886.3 | 3403928.3 | 2.04% | -6.17% | 2/6 |
| flat | 100000 | top10 | 1 | 176.8 | 189.8 | 190.1 | 7.53% | 0.12% | 6/6 |
| flat | 100000 | top10 | 8 | 949.0 | 1005.8 | 982.0 | 3.48% | -2.36% | 4/6 |
| flat | 100000 | filtered | 1 | 172.9 | 188.6 | 187.7 | 8.55% | -0.46% | 6/6 |
| flat | 100000 | update | 1 | 861.6 | 2093.2 | 2130.3 | 147.26% | 1.78% | 6/6 |
| flat | 100000 | mixed | 10 | 8798.0 | 21534.5 | 21054.0 | 139.3% | -2.23% | 6/6 |
| flat | 10000 | ingest | 1 | 139882.5 | 187616.1 | 189057.2 | 35.15% | 0.77% | 6/6 |
| flat | 10000 | metadata | 1 | 9555.8 | 19946.1 | 19133.7 | 100.23% | -4.07% | 6/6 |
| flat | 10000 | get | 1 | 1483954.8 | 1401415.8 | 1432315.1 | -3.48% | 2.2% | 3/6 |
| flat | 10000 | get | 8 | 2923026.6 | 3100958.8 | 3018464.0 | 3.27% | -2.66% | 6/6 |
| flat | 10000 | top10 | 1 | 1924.0 | 1920.1 | 1941.8 | 0.92% | 1.13% | 5/6 |
| flat | 10000 | top10 | 8 | 9162.7 | 9348.0 | 10016.3 | 9.32% | 7.15% | 6/6 |
| flat | 10000 | filtered | 1 | 1536.4 | 1653.8 | 1673.7 | 8.93% | 1.2% | 6/6 |
| flat | 10000 | update | 1 | 882.8 | 2098.9 | 2090.6 | 136.81% | -0.4% | 6/6 |
| flat | 10000 | mixed | 10 | 8865.3 | 21054.5 | 21216.5 | 139.32% | 0.77% | 6/6 |

At flat 100k, live heap after ingest fell from 27.52 to 19.87 MiB
(61.09 on master), scannable heap from 17.36 to 10.59 MiB, and peak
RSS from 330.26 to 320.09 MiB. The smaller heap collected more often.
The compact build trailed the previous build on all six normal-order
flat 100k eight-reader Gets. The 10k serial flat Get median was 3.48%
below master, with three wins out of six.

[Separate first and repeat bursts](memory_get_tail_bursts.csv) used
one million calls each with eight workers. Each phase ends with an
untimed forced GC. The first burst beat master on throughput in six
pairs and incurred fewer faults in four.

| Flat 100k metric | Master | Previous | Compact |
|---|---:|---:|---:|
| First faults | 893 | 4,876.5 | 741.5 |
| First calls/s | 3,312,567 | 3,410,751 | 3,395,088 |
| First p99 µs | 10.50 | 7.05 | 5.55 |
| First GC cycles | 10 | 18 | 22.5 |
| Repeat faults | 37 | 826.5 | 34.5 |
| Repeat calls/s | 3,304,236 | 3,723,484 | 3,681,694 |

The [short confirmation](memory_get_tail_short.csv) repeats the same
10k HNSW ingest, warmup, metadata and serial reads, then stops after
100,000 eight-reader Gets. It omits subsequent unrelated workloads.
The short p99 result was sensitive to the run.

| HNSW Get, eight readers | Master | Previous | Compact |
|---|---:|---:|---:|
| Full run p99 µs | 13.95 | 12.40 | 13.65 |
| Short confirmation p99 µs | 14.30 | 14.55 | 18.65 |
| Full run calls/s | 2,685,881 | 3,095,224 | 2,945,463 |
| Short confirmation calls/s | 2,775,528 | 3,004,951 | 2,972,491 |

## Rejected experiments

Grouping record headers reduced the object count but increased scannable
heap. Reordering payload copies and cloning singleton maps did not reliably
improve both latency and throughput. A direct lookup for the one indexed
field improved serial reads but produced 19.95 µs p99 versus 14.10 µs
on master across twelve short runs. It was removed. Go's default clock
reported zero for most individual reads on this host, so the comparisons
retain the Windows performance counter used in the original suite.
