# Mixed graph reads and durable edge inserts

**Per-node invalidation gave the best mixed median on this branch.** In the initial runs it reduced median reads from 345.5 to 292.6 µs. Incremental maintenance brought that to 305.4 µs. The latter still beat FalkorDB's paired 677.3 µs read, but a slower durable insert left the complete pair at 2.749 ms versus 2.325 ms for FalkorDB. There is no demonstrated end-to-end gain from incremental maintenance over per-node invalidation here.

## Changes and safety

- **Before** uses the [previous packed adjacency cache](adjacency-gather.md) with a graph-wide revision and exact snapshot tag.
- **Per-node** tracks generations in bounded direct-mapped source slots. Eviction retains the generation. A hash collision may force a retry. Rows can cross later snapshots only if validation found no future outgoing version boundary. Readers recheck generations after copying from pages.
- **Incremental** keeps the above checks and stages one append or swap-delete for an eligible cached row. The staged row cannot hit until its key and operation are confirmed by a temporal event. The commit weight and LSN govern the published row. Ambiguous edits, unsupported properties, historical rows, page overflow and node retirement fall back to invalidation. The cached row still occupies 160 bytes on amd64. Durability settings and the file format are unchanged.

## Workload and measurement

Intel Core Ultra 5 236V under Ubuntu WSL2, Go linux/amd64, FalkorDB 6.4.0. Each run uses a private copy of the [100k-user, 600k-friendship fixture](four-hop.md#reproduce) or a newly seeded FalkorDB graph. After warming 16 anchors, one client alternates 1,000 individual committed inserts with 1,000 filtered four-hop reads. This tests sequential read-after-write behavior. It does not measure concurrent throughput.

For round i, seed = i mod 16 and k = floor(i/16). Following three edges with offsets 1 + floor(k/36), 1 + floor(k/6) mod 6 and 1 + k mod 6 gives a unique source s. Add the seventh edge to (7s + 7) mod 100000. The next query starts at the same seed, filters age >= 18 and returns up to 100 distinct IDs.

LibraVDB uses synchronous durability and SQL INSERT INTO GRAPH_EDGES. The local FalkorDB server uses AOF with appendfsync always after loading and a Cypher MATCH/CREATE statement. The clients differ, with in-process Go versus local Python server transport. The measurements include application and storage costs and do not establish identical crash-recovery guarantees.

Nearest-rank µs, 1,000 observations per operation. Pair latency sums the insert and read of the same round before ranking. The p99.9 is the second slowest value. Master f2046052 used a Go overlay with the same harness. Every FalkorDB row is a fresh timing run following the branch stage above it. Go allocations and bytes are mean process-wide runtime counter deltas sampled immediately outside each timed call. Server allocation counts come from separate repeats with the [glibc counter](four-hop.md#reproduce), excluding Python and including background server activity. They are not equivalent to Go heap allocations.

### Filtered read

| Stage | p50 | p95 | p99 | p99.9 | Go B/op | Go allocs/op | Server calls/op |
|---|---:|---:|---:|---:|---:|---:|---:|
| Master | 113138.640 | 129510.804 | 145033.068 | 174316.865 | 120792446.8 | 424865.09 | — |
| Branch before | 345.500 | 469.530 | 533.313 | 771.307 | 104534.1 | 513.57 | — |
| FalkorDB | 739.091 | 921.955 | 1054.767 | 1522.539 | — | — | 628.678 |
| Per-node | 292.581 | 448.349 | 569.361 | 694.768 | 104534.3 | 513.57 | — |
| FalkorDB | 674.833 | 870.735 | 941.694 | 1368.229 | — | — | 628.616 |
| Incremental | 305.367 | 523.602 | 628.581 | 1299.901 | 104534.3 | 513.57 | — |
| FalkorDB | 677.262 | 890.328 | 1040.708 | 1451.783 | — | — | 626.173 |

### Durable insert

| Stage | p50 | p95 | p99 | p99.9 | Go B/op | Go allocs/op | Server calls/op |
|---|---:|---:|---:|---:|---:|---:|---:|
| Master | 3113.122 | 3862.718 | 14976.287 | 46286.160 | 73735.4 | 48.45 | — |
| Branch before | 2357.730 | 3084.529 | 3742.047 | 13088.976 | 70727.9 | 43.15 | — |
| FalkorDB | 1747.602 | 2231.866 | 2894.054 | 6300.117 | — | — | 501.209 |
| Per-node | 2376.474 | 3161.373 | 3570.515 | 20971.540 | 70709.2 | 43.13 | — |
| FalkorDB | 1558.469 | 2039.264 | 2797.416 | 5687.413 | — | — | 501.365 |
| Incremental | 2420.078 | 3325.769 | 3789.224 | 20567.545 | 70706.5 | 43.10 | — |
| FalkorDB | 1636.924 | 2139.05 | 2620.405 | 5758.308 | — | — | 503.73 |

### Insert plus read

| Stage | p50 | p95 | p99 | p99.9 | Go B/op | Go allocs/op | Server calls/op |
|---|---:|---:|---:|---:|---:|---:|---:|
| Master | 116631.753 | 133270.213 | 153603.499 | 188370.259 | 120866182.3 | 424913.55 | — |
| Branch before | 2719.104 | 3457.052 | 4097.614 | 13860.283 | 175262.0 | 556.72 | — |
| FalkorDB | 2491.422 | 3107.783 | 3987.893 | 7822.656 | — | — | 1129.887 |
| Per-node | 2684.378 | 3480.051 | 3912.976 | 21300.582 | 175243.5 | 556.70 | — |
| FalkorDB | 2237.871 | 2853.729 | 3550.196 | 7055.642 | — | — | 1129.981 |
| Incremental | 2749.185 | 3674.301 | 4223.671 | 21104.856 | 175240.8 | 556.67 | — |
| FalkorDB | 2324.502 | 2978.841 | 3521.105 | 7342.936 | — | — | 1129.903 |

## Timing-only repeats

Six fresh fixtures per variant, 1,000 pairs each. These cells are the median of six run-level percentiles, not percentiles of pooled observations. Repeats disabled Go heap sampling and alternated the order in blocks of four. The per-node control used a temporary Go overlay replacing physical staging and temporal publication with source invalidation.

| Operation | Variant | p50 | p95 | p99 | p99.9 |
|---|---|---:|---:|---:|---:|
| insert | pernode | 2386.0 | 3262.7 | 3644.3 | 18397.4 |
| insert | incremental | 2405.4 | 3299.7 | 3688.1 | 28190.2 |
| read | pernode | 287.8 | 421.7 | 503.2 | 689.7 |
| read | incremental | 296.7 | 457.3 | 564.8 | 786.6 |
| pair | pernode | 2689.6 | 3584.0 | 4019.7 | 18784.2 |
| pair | incremental | 2724.1 | 3615.0 | 4039.5 | 28653.4 |

The incremental variant's pair p99.9 was 52.5% higher across the repeats. Median insert latency dominates the pair. These runs cannot distinguish sync latency, OS scheduling and cache maintenance as causes of the outliers. The data supports profiling the durable commit path before attributing the tail to cache code.

## Validation

All timed results were checked after measurement against independent relationship-unique DFS at the corresponding mutation prefix. The three FalkorDB timing runs reported no walk-only discrepancies. A further final run compared the full unfiltered, unlimited result sets for all 16 anchors to avoid missing edges hidden by LIMIT. The original 20,000 static seed checks also passed. Targeted graph tests exercise unrelated commits, pending visibility, swap-delete ordering, future changes, repeated edits, node drops, capacity overflow and concurrent historical readers.

## Reproduce

Start with the fixture and Python environment in [four-hop.md](four-hop.md#reproduce). Preserve the original file and set LIBRA_SCALE_DIR to its directory. The Go test copies it before writing.

```bash
export LIBRA_MIXED=1
go test ./libravdb -run '^TestGraphMixedScale$' -count=1 -v -timeout 30m
LIBRA_MIXED_TIMING_ONLY=1 go test ./libravdb -run '^TestGraphMixedScale$' -count=1 -v
python benchmark/falkor_scale.py
d=$(mktemp -d)
gcc -O2 -shared -fPIC benchmark/testdata/falkor_alloc.c -o "$d/count.so"
FALKOR_ALLOC_COUNTER="$d/calls" FALKOR_ALLOC_LIB="$d/count.so" python benchmark/falkor_scale.py
```
