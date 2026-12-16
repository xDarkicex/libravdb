# Graph path traversal on Windows

Windows amd64, Intel Core Ultra 5 236V, Go 1.27.5, eight logical processors.
Median of three 150 ms samples. The comparison uses the same benchmark
functions on master (9cbcb1f3, via Go source overlay) and the final code.

| Workload | Master | Final | Bytes/op before → after | Allocations/op before → after |
|---|---:|---:|---:|---:|
| Converging two-hop paths | 40.22 µs | 35.83 µs | 35,752 → 20,680 | 154 → 22 |
| 256-hop chain | 558.01 µs | 33.74 µs | 2,013,031 → 74,496 | 784 → 21 |
| 256 neighbors | 82.05 µs | 50.35 µs | 188,745 → 79,849 | 550 → 31 |
| Eight-node cycle, 256 hops | 730.61 µs | 34.63 µs | 2,013,033 → 74,496 | 784 → 21 |
| Nearly full queue, one pop and push | 254.8 ns | 1.69 ns | 0 → 0 | 0 → 0 |

The path benchmarks use in-memory adjacency and stop at terminal collection.
Full path output still costs linear time in the path length. The queue test
deliberately stresses compaction. Neither measures end-to-end SQL latency.
Byte counts can vary slightly across samples.

## Intermediate measurements

Median µs/op from successive development runs. Short samples varied with
machine load. Use the paired master comparison above for overall changes.

| Stage | Converging | Chain | Wide | Cycle |
|---|---:|---:|---:|---:|
| Parent arena, eager terminal reconstruction | 39.54 | 41.91 | 71.53 | 36.98 |
| Deferred reconstruction | 36.15 | 33.24 | 49.38 | 35.11 |
| Compact visited keys | 34.54 | 34.29 | 51.51 | 36.22 |
| Bounded capacity reservation | 34.52 | 33.74 | 48.69 | 36.16 |

The circular queue is independent of path collection. Its initial stress
measurement was 523 ns per operation and the ring median was 1.67 ns.
Compact keys saved 10,400 bytes per chain traversal. Reserving space for
accepted neighbor batches cut wide traversal from 101,352 to 79,848 bytes.
The traversal reads one adjacency list at a time, preserving callback order.

```sh
go test ./libravdb ./internal/graph -run '^$' -bench 'HotGraphPaths|TraversalArena|FrontierChurn' -benchmem -benchtime=150ms -count=3
```

The differential test compares against the original traversal on every
directed three-node topology including self-loops, three band patterns and
five hop limits. It checks the first path to each terminal, including edge
metadata. This is bounded equivalence coverage, not a proof for all graphs.

## End-to-end SQL and Cypher after executor optimization

Median of five 300 ms runs on the Windows host above. Each timed operation
calls QueryWithParams and checks the row count. The same benchmark harness
ran first against master 9cbcb1f3 via a Go overlay, then against the branch.
The two versions ran sequentially. CPU frequency and background activity
can affect this comparison.

| Query | Master µs | Branch µs | Bytes/op before → after | Allocations/op before → after |
|---|---:|---:|---:|---:|
| SQL JOIN MATCH | 74.41 | 60.86 | 65,061 → 53,221 | 457 → 451 |
| Named paths | 318.95 | 192.09 | 186,200 → 113,432 | 1,711 → 952 |
| shortestPath, all endpoints | 324.91 | 187.68 | 186,232 → 113,459 | 1,711 → 951 |
| Historical JOIN MATCH | 269.77 | 179.59 | 103,281 → 101,745 | 1,012 → 948 |
| Historical EXISTS | 717.96 | 582.21 | 425,552 → 425,552 | 3,833 → 3,833 |

The endpoint query returned 32 paths before the fix (310.23 µs) and one
correct path afterward (114.93 µs). Different cardinalities prevent a fair
speed comparison. Regression tests also check missing destinations, property
filters, combined WHERE conditions, shared prefixes and edge names.

The initial combined pprof run attributed about 30% of allocated bytes to
loading visible records, and 10.7% of CPU samples to historical neighbor
lookup including its callees. Path formatting now fills output slices
directly from parent indices and shares resolved names within one live query.
Historical lookup rejects unrelated endpoints before checking edge direction
and the set of already emitted edges. At this stage it still scanned the
temporal edge map. The following indexing pass removes that scan.

## Historical adjacency indexing

An isolated SQL rerun used the same executor with the pre-index store via
Go overlay, then the final store. Medians of five 400 ms samples were
177.08 → 123.49 µs for the historical join (30.3% lower) and
679.62 → 642.95 µs for correlated EXISTS (5.4% lower). Allocation counts
were unchanged. The smaller EXISTS difference varied across runs.

```sh
go test ./libravdb -run '^$' -bench '^BenchmarkTraversalQuery$/Historical' -benchmem -benchtime=400ms -count=5
```

The baseline here is the optimized executor immediately before indexing.
Each column is a successive change on the same Windows host. Values are
medians of three 200 ms samples. The Go runner can run the two packages
concurrently, so treat small timing differences as indicative.

| Workload | Scan | Indexed reads | Indexed drops | Paged heads |
|---|---:|---:|---:|---:|
| Outbound, 128 keys (ns) | 1,246 | 447 | 449 | 446 |
| Inbound, 128 keys (ns) | 1,168 | 439 | 434 | 440 |
| Outbound, 32,768 keys (ns) | 240,291 | 443 | 449 | 445 |
| Inbound, 32,768 keys (ns) | 236,229 | 428 | 440 | 431 |
| Drop lookup, 32,768 closed keys (ns) | 222,059 | 223,796 | 18.37 | 15.68 |
| Replay 4,096 new keys (µs) | 666 | 1,009 | 1,114 | 629 |
| Historical SQL join (µs) | 144.85 | 115.76 | 114.88 | 124.60 |
| Historical correlated EXISTS (µs) | 758.41 | 766.57 | 741.52 | 630.45 |

The microbenchmark uses a chain, two incident edges and one matching
neighbor at LSN 15. All keys were added at 10 and removed at 20. The drop
case measures finding already closed histories, excluding WAL and live graph
updates. SQL uses the smaller end-to-end fixture described below.

Replay measures in-memory registration of sequential IDs, excluding disk
I/O. Allocated bytes increased from 947,818 to about 1,407,800 with a map
of list heads, then fell to 1,147,171 with pages. This is cumulative allocation,
not retained heap. Sparse IDs can still require the map. Both inbound and
outbound reads visit all historical keys incident to the node, including
closed keys and opposite directions. Visibility checks still depend on
version chain length. The following pass specializes hub reads, version
lookup and centrality.

```sh
go test ./internal/graph ./libravdb -run '^$' -bench '^(BenchmarkHistoryAdjacency|BenchmarkHistoryBuild|BenchmarkTraversalQuery)$/^(Out|In|Drop|Replay|HistoricalJoin|HistoricalExists)' -benchmem -benchtime=200ms -count=3
```

## Hubs, version chains and centrality

Windows amd64, same machine as above. Medians of three 120 ms samples.
The baseline includes historical adjacency indexing. All times below are
µs per operation unless the column heading says ns. The first four stages
were measured separately, then the live reader was optimized.

| Stage | 4,096 outgoing | Reverse, empty (ns) | Old version (ns) | Middle (ns) | Latest (ns) | Build 4,096 versions | Same LSN centrality (ns) | Alternating LSN centrality |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Indexed baseline | 193.72 | 55,667 | 5,643 | 2,961 | 450 | 4,057 | 386,908 | 393.38 |
| Directional hub lists | 108.40 | 403 | 4,707 | 2,416 | 460 | 3,985 | 342,756 | 334.39 |
| Upper-bound version lookup | 128.37 | 406 | 455 | 464 | 454 | 4,074 | 315,794 | 367.16 |
| Close only the last version | 129.57 | 409 | 462 | 464 | 465 | 327 | 328,526 | 321.61 |
| Cache one centrality snapshot | 129.66 | 404 | 453 | 455 | 462 | 329 | 14.67 | 97.73 |
| Final including live reads | 134.61 | 246 | 277 | 275 | 278 | 324 | 14.64 | 98.72 |

The first workload registers historical keys directly, without live pages.
The next one uses 1,024 live edges added through a transaction at LSN 10.
Its baseline was taken after the centrality change.

| Live reader stage | Outbound µs | Reverse, empty µs | Outbound allocations |
|---|---:|---:|---:|
| Both tables | 216.02 | 42.20 | 33 |
| Skip unused direction for directed graphs | 205.45 | 0.257 | 33 |
| Reserve for live edges | 147.79 | 0.254 | 8 |
| Shared reader, reserve on first visible edge | 150.55 | 0.252 | 9 |
| Final combined rerun | 166.34 | 0.251 | 9 |

These are repeated in-memory operations. The first read of a node with
more than 64 incident keys builds direction lists. New keys or changed
direction definitions trigger rebuilding on the next read. The lists retain
pointers to existing version chains. A dense output still requires linear
work. Hub reads count visible candidates before allocating output.

Version visibility uses half-open intervals and the last start at or before
the requested LSN. Current lookup and closing the live interval take constant
time. Older lookup takes logarithmic time on the ordered chain.

In this earlier pass, historical centrality counted each visible key once at its stored target,
normalized by the maximum count. The first read after a write or LSN change
scans all keys. Repeated reads at that LSN reuse the same map under the
temporal mutex. This retains space proportional to the largest set of targets
seen. The 14.64 ns result is a cache hit, excluding the cost of building the
snapshot. Neither centrality benchmark includes SQL execution.

```sh
go test ./internal/graph -run '^$' -bench 'BenchmarkHistory(Scale|Build|Adjacency|LiveHub)' -benchmem -benchtime=120ms -count=3
```

## Incremental historical centrality

Windows amd64, three 150 ms samples per stage, medians below. The baseline
is the single-snapshot cache from the preceding pass. One target has degree
one and the other gains then loses 4,096 incoming edges, one per commit.
Each timed lookup checks the normalized score against the expected peak.
These are in-memory graph operations, excluding SQL and disk I/O.

| Operation | Baseline | Degree histories | Incremental writes | Capacity hints |
|---|---:|---:|---:|---:|
| First read, µs | 75.48 | 64.94 | 67.00 | 67.28 |
| First two distinct snapshots combined, µs | 122.47 | 1,237.03 | 1,319.55 | 1,001.12 |
| Warm adjacent snapshots, ns | 75,809 | 18.04 | 17.75 | 17.85 |
| Warm distant snapshots, ns | 60,779 | 18.11 | 17.75 | 17.88 |
| Warm permuted snapshots, ns | 72,679 | 70.37 | 70.45 | 70.40 |
| Edge change and latest read, ns | 45,966 | 39,415 | 105.90 | 99.40 |
| Same LSN on previous hub fixture, ns | 15.85 | 14.45 | 14.37 | 14.14 |

The first read scans the keys. A second distinct snapshot builds the
timeline while holding the graph's temporal mutex. This two-read workload
costs about 8.2 times as much as the baseline. The final build allocated
604 KB cumulatively, down from 1.77 MB in the first implementation.
Repeated snapshot changes amortize that cost. Warm reads allocated zero
bytes. The write case alternates adding and removing a single edge, including
version storage. It starts after timeline construction.

Each visible interval contributes +1 at its beginning and −1 at its
exclusive end. Contiguous replacements do not change degree. Per-target
histories and a separate maximum history retain the final value at each
LSN. A histogram of positive degrees tracks ties for the current maximum.
Historical lookup uses upper bounds on the two histories. A write older
than the timeline tail discards the index for reconstruction from the
per-key versions. The index is in memory and grows with degree changes.

```sh
go test ./internal/graph -run '^$' -bench 'Benchmark(CentralityTimeline|HistoryScale)/(SameSnapshot|ChangingSnapshot|Cold|Build|Near|Far|Random|Writes)' -benchmem -benchtime=150ms -count=3
```

## Reducing centrality construction time and memory

This pass supersedes the construction policy above. The baseline is a fresh
run of the incremental timeline. The fan-in fixture uses the 4,096 additions
and removals above. The spread fixture uses 4,096 distinct targets, one
insertion per target, with LSNs spaced 10,000 apart.

Three 120 ms samples per intermediate step. The final row uses five 200 ms
samples. Times are medians in µs. Direct builds measure the builder alone,
with available layout hints. The two-read column resets centrality state
and includes both queries. It excludes graph ingestion, as do direct builds.

| Stage | Fan-in build | Spread build | First two fan-in reads | Fan-in allocated bytes per pair |
|---|---:|---:|---:|---:|
| Previous timeline | 1,047.61 | 1,284.63 | 1,351.94 | 603,995 |
| Shared history storage | 860.26 | 949.04 | 959.07 | 524,881 |
| Dense difference arrays | 136.30 | 983.61 | 171.57 | 107,536 |
| Collect shape on first read | 91.74 | 937.77 | 145.05 | 107,536 |
| Collect shape during writes | 89.19 | 1,008.15 | 94.97 | 107,344 |
| Select signed counter width | 84.46 | 943.37 | 87.09 | 58,208 |
| Skip sorting independent insertions | 83.11 | 460.78 | 86.21 | 58,208 |
| Final rerun | 85.30 | 479.99 | 88.99 | 58,208 |

Two independent scans of the same keys took 106.95 µs in the final run.
The final fan-in first read alone took 89.38 µs and allocated 58,208 bytes,
compared with 86.60 µs and 192 bytes before this pass. Dense graphs now
pay the index cost on the first request. A single snapshot therefore uses
more memory. Warm permuted reads fell from 70.44 to 14.82 ns with zero
allocations. Replay of 4,096 sequential keys measured 691 µs before and
631 µs after layout tracking in short samples, with similar allocation.

| Direct build | Previous allocated | Final allocated | Previous retained | Final retained |
|---|---:|---:|---:|---:|
| Fan-in | 603,803 B | 58,208 B | 311,713 B | 58,208 B |
| Spread | 951,748 B | 787,947 B | 459,201 B | 393,712 B |

Retained sizes estimate the change in live Go heap after GC across 24
simultaneously held indexes sharing the same source graph. This excludes the
graph and its fixed layout hint. These are estimates, not process RSS.

The dense builder tracks up to eight distinct targets and bounds the
rectangle by eight counters per historical key, including a maximum row.
It sums signed changes at interval boundaries, then takes prefix sums.
At most one net transition per key is possible at a boundary. Up to 32,767
keys use signed 16-bit counters, with 32-bit counters for larger eligible
graphs. The final LSN seeds the regular incremental timeline so subsequent
writes can update the same commit. Wider ranges and larger target sets
use sparse histories. The spread fast path requires exactly one transition
per target. General sparse histories still require sorting.

```sh
go test ./internal/graph -run '^$' -bench 'Benchmark(CentralityTimeline|CentralityTwoScans|HistoryBuild)$' -benchmem -benchtime=200ms -count=5
```

## Single-snapshot allocation

This pass replaces eager dense construction. Medians of five 200 ms
samples on the same Windows host and fan-in fixture. The first read
resets centrality state, keeping the graph and adjacency index resident.
The two-read measurement includes the first request and a second LSN.

| Stage | One read | Bytes for one read | First two reads | Warm near | Warm far | Warm permuted | Write + read |
|---|---:|---:|---:|---:|---:|---:|---:|
| Eager timeline | 92.42 µs | 58,208 | 95.54 µs | 16.19 ns | 15.79 ns | 16.28 ns | 110.8 ns |
| Build using target adjacency | 34.93 µs | 58,208 | 34.36 µs | 14.92 ns | 14.62 ns | 15.11 ns | 102.7 ns |
| Inline first snapshot, then promote | 12.06 µs | 0 | 44.57 µs | 14.97 ns | 14.50 ns | 15.09 ns | 104.4 ns |

The final design stores eight integer counts and a cache flag on each
graph. Queries on a single LSN with up to eight historical targets need
no heap allocation for centrality. More targets use the existing map.
Changing LSN builds the timeline, so the two-read workload still allocates
about 58 KB. The second pass over adjacency costs about 10 µs compared
with the intermediate eager implementation. Warm reads allocate zero bytes.

The target lists contain both directions. Both the initial count and
the dense timeline builder select only the stored target of each edge.
Self-loops count once and parallel edge kinds count independently.
The regression tests exercise same-LSN writes, backward promotion, dense
counter widths, and the transition to a ninth target.

```sh
go test ./internal/graph -run '^$' -bench 'BenchmarkCentralityTimeline/(Cold|Build|Near|Far|Random|Writes)$' -benchmem -benchtime=200ms -count=5
```

## Intermediate executor medians before indexing in µs

Three 200 ms samples per stage. Profiling was enabled for the first row.
The short runs include noise, especially for historical EXISTS. Pointer
lookups saved 7,424 bytes per live query. Reserving record capacity saved
about 4,416 more. Queue reuse removed 64 allocations from the historical join.

| Stage | SQL | Path | Endpoint | Shortest | Historical join | Historical EXISTS |
|---|---:|---:|---:|---:|---:|---:|
| Endpoint fix | 62.9 | 234.5 | 114.9 | 240.3 | 233.6 | 598.5 |
| Direct path rendering and caching | 64.1 | 203.7 | 155.2 | 202.7 | 275.0 | 747.3 |
| Delay ID cache until second path | 60.5 | 183.8 | 133.5 | 184.0 | 271.6 | 759.3 |
| Record pointers | 59.0 | 193.3 | 159.1 | 193.8 | 255.7 | 735.6 |
| Record capacity hint | 57.5 | 195.6 | 136.3 | 186.8 | 281.3 | 761.0 |
| Historical endpoint checks first | 57.1 | 171.4 | 134.4 | 220.7 | 188.7 | 734.1 |
| Historical queue reuse | 59.6 | 181.6 | 127.6 | 194.9 | 186.7 | 702.0 |

```sh
go test ./libravdb -run '^$' -bench '^BenchmarkTraversalQuery$/(SQLJoin|CypherPath|CypherShortest|HistoricalJoin|HistoricalExists)$' -benchmem -benchtime=300ms -count=5
```

## Earlier end-to-end measurements with the arena alone

Each sample includes QueryWithParams and a result count check. Database setup
is outside the timer. The new fixture adds a 64-edge chain and removes the
middle edge after pinning the historical LSN. The mixed CTE uses the original
four-record parity fixture. All runs use the same test code with the production
sources from master 9cbcb1f3 or this branch.

Median of five 250 ms runs, master first. Times are µs per query.

| Query | Rows | Master | Branch | Allocations before → after |
|---|---:|---:|---:|---:|
| SQL JOIN MATCH | 16 | 80.95 | 79.34 | 457 → 457 |
| Cypher named paths | 32 | 255.72 | 304.34 | 1,711 → 1,678 |
| Cypher shortestPath to each reachable endpoint | 32 | 285.11 | 290.88 | 1,711 → 1,678 |
| Historical JOIN MATCH | 64 | 252.86 | 256.34 | 1,012 → 1,012 |
| Historical correlated EXISTS | 66 | 669.71 | 663.18 | 3,833 → 3,833 |
| Historical CTE, graph and vector filter | 3 | 50.46 | 50.78 | 447 → 447 |

In a second comparison with the branch first and five 750 ms samples,
named paths took 315.07 → 309.46 µs and shortestPath took 322.70 → 324.34 µs.
The initial named-path slowdown did not reproduce. Both series saved about
5,800 bytes per Cypher query. There is no consistent latency win here.

```sh
go test ./libravdb -run '^$' -bench '^(BenchmarkTraversalQuery|BenchmarkSQLGraphParityMixedSnapshot)$' -benchmem -benchtime=250ms -count=5
go test ./libravdb -run '^$' -bench 'TraversalQuery/Cypher' -benchmem -benchtime=750ms -count=5
```
