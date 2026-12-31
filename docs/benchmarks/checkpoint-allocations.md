# Native graph checkpoint allocations

## Compact record storage in v1.6.83

This focused comparison isolates fresh metadata inserts. It uses the
same number of rows and transactions as the symbol windows below, with
synthetic three-column JSON and sequential IDs. It does not include the
libra-code frontend, edge ingestion or the original symbol payloads.
Use the v1.6.82 column here as the control for these measurements.

| Median of three fresh processes | v1.6.82 (2b52be3a) | Scratch reuse only | v1.6.83 |
| --- | ---: | ---: | ---: |
| Go heap traffic, BEGIN through COMMIT | 1,428,890,688 B | 355,060,968 B | 39,869,008 B |
| Go allocations | 2,274,630 | 119,147 | 107,492 |
| Time in transaction windows | 2.770 s | 2.362 s | 2.002 s |
| Peak process working set | 955.0 MB | 814.2 MB | 637.6 MB |
| CPU samples in background marking | 4.42% | 2.52% | 0.33% |

Go 1.27.5 on Windows amd64, Core Ultra 5 236V, eight logical CPUs.
Each process used a new file, 260 batches of 4,096 rows and a final
batch of 2,021 rows. The Go benchmark timer excludes input generation,
DDL and close. The CPU and allocation profiles cover the entire test
including setup and close. Background marking is the inclusive share
of `runtime.gcBgMarkWorker.func2`. Each v1.6.83 profile recorded only
one 10 ms sample there, so the percentage is approximate. The Windows process peak
includes resident native pages. Heap counters exclude native allocations.
The original full-index GC share needs a separate full CLI run.

Copy `libravdb/packed_bench_test.go` into the control checkout to run
the same harness. Run once per fresh process and keep separate profiles.

```sh
go test ./libravdb -run '^$' -bench '^BenchmarkPackedSymbolVolume$' -benchtime=1x -benchmem -count=1 -memprofile puts.mem -cpuprofile puts.cpu
go tool pprof -top -alloc_space puts.mem
go tool pprof -top -cum puts.cpu
```

An initial control profile attributed about 200 MiB to storage operations,
156 MiB to the prepared directory and 80 MiB to staging feed mutations.
Windows environment lookups for per-row tracing also cost about 248 MiB
inclusive. Transaction preparation now reads the trace setting once.
After scratch reuse, record headers, map growth and the ordinal-to-ID
slice dominated ingestion. The final build replaces those allocations
for eligible batches. Its remaining allocations include the Go ID string
and B-tree page bookkeeping. The full profile also includes JSON generation,
B-tree serialization and the sorted ID slice at close.

* After WAL sync, consecutive fresh ordinals share an immutable record
  segment. Numeric headers and a growing hash table use
  `github.com/xDarkicex/memory` arenas. Each segment shares one commit LSN,
  page region and immutable key string. Ordinals resolve to positions
  within a segment. Updates and deletes move individual rows into the
  mutable map and retain prior versions. Mixed writes, nonconsecutive
  ordinals or failed arena reservations use ordinary publication.
* Snapshots pin a fixed prefix of segments. The shared hash table checks
  both the prefix and the full ID. Rehashing releases the previous arena
  under the index lock. Readers keep immutable segments alive until the
  last reference disappears. A segment can remain resident after some
  of its rows have been updated or deleted.
* A transaction owns a sorted arena of 32-bit row positions and ordinals.
  The B-tree copies one key and value at a time from this directory into
  private pages. Rebuilds can still materialize independent entries.
* Mutation headers, maps and storage operations contain Go pointers.
  Sessions clear and reuse staging memory. Four Go pool sizes from 1,024
  through 8,192 rows recycle cleared storage views after publication or
  abort. Larger batches bypass these pools.
* Consecutive single-collection puts of at least 1,024 rows use an
  immutable arena for ID bytes and offsets. Full feed blocks share it.
  Boundary fragments and IDs returned to callers are copied. Snapshots
  retain the owner until the last reader is gone. Checkpoints write
  the original reference format directly from the arena. Sparse,
  mixed and oversized runs retain the general path.

## Packed native IR ingestion

The saved pre-change binary and the final build indexed the same source
tree. This table uses the later control run, which was also the faster one.
The final build reused split scratch and WAL descriptors. An intermediate
build without those two changes took 28.52 s and allocated 9.96 GB.

| Measurement | Saved control | Packed |
| --- | ---: | ---: |
| Full native IR index | 55.47 s | 28.67 s |
| Retired instructions | 501.32 billion | 254.82 billion |
| Peak process footprint | 7.58 GB | 5.89 GB |
| Full CLI heap traffic | 13.35 GB | 9.47 GB |
| Full CLI allocations | 112,151,596 | 71,740,220 |
| Symbol phase allocations | 44,887,306 | 4,483,836 |
| Symbol phase heap traffic | 5.294 GB | 1.681 GB |
| Symbol ingestion | 20.95 s | 8.80 s |
| CLI edge grouping | 2.45 s | 2.70 s |
| Graph staging | 2.18 s | 1.42 s |
| Commit and lookup index | 7.26 s | 5.06 s |
| Writer close | 17.57 s | 4.95 s |
| Commit and close heap traffic | 250.02 MB | 204.98 MB |
| Commit and close allocations | 38,723 | 37,136 |

### Timing diagnosis

The same saved executable took 168.61 s and 55.47 s in two complete runs.
It retired 508.48 and 501.32 billion instructions respectively. Even the
CLI edge grouping step took 15.68 s and 2.45 s with roughly 34.78 million
allocations both times. The machine's effective throughput changed enough
to reproduce a threefold swing. The profiles do not establish a specific
OS or hardware cause. No power or GC settings were changed. An interrupted
control whose directory was moved during close is excluded.

There was also avoidable database work. Inclusive CPU samples in paged
snapshot encoding fell from 16.24 s to 1.74 s and graph page ordering
and emission fell from 3.66 s to 0.69 s. Background GC marking went from
10.83 s to 7.79 s, increasing as a share of the smaller total from 18.8%
to 27.2%. A separate allocation profile still attributed about 199 MiB
to storage operation slices and 163 MiB to the prepared insert directory.
Those structures contain Go pointers. Off-heap storage remains outside
the Go allocator's statistics.

### Allocation attribution

A separate instrumented run sampled the process counters immediately
before BEGIN and after COMMIT for all 261 symbol batches. Across 1,066,981
rows those windows measured 379,927 allocations (0.356 per row) and
1,213,839,888 bytes. They include overlapping runtime and background work.
The rest of the 4.48 million symbol-phase events occurred predominantly
in the client, including symbol ID formatting and JSON construction.
The CLI had already allocated 32.41 million objects before database setup.
Edge grouping added another 34.77 million. The heap profile identifies
libra-code's relationSites and string construction as the main grouping
costs. These counts are not a measure of retained memory.

### Verification

The saved control, packed writer and earlier reference returned identical
CLI summaries with 984,246 IR nodes, 4,022,346 typed relations and two
source-loading errors. Both readers returned byte-identical results for
all ten sampled slice queries on the final file, matching the saved
outputs. The compacted file was 2,001,902,562 bytes.

The utility, B-tree, single-file storage, library and integration suites
passed. After the final scratch reuse changes the B-tree suite and
targeted storage and library tests passed again. Targeted race checks
covered the new packed tests, checkpoints, secondary indexes and B-tree
publication. The packed tests exercise overlay isolation, rollback,
caller-buffer reuse, forced GC, graph remapping, WAL replay, canonical
wire encoding and stable ordering.

### Implementation and limits

* Native, unsharded B-tree metadata tables can ingest fresh JSON batches
  of at least 1,024 rows as immutable page slots. The writer checks the
  schema once, checks the IDs against both live and historical state and
  checks freshness again while committing. Duplicate IDs, nulls, existing
  rows, value-dependent constraints and mixed transactions use ordinary
  validation or materialize metadata for the overlay.
* Each batch owns an arena from github.com/xDarkicex/memory. Only wire
  bytes live there. WAL encoding, snapshot writing and direct text index
  creation consume those bytes. Reads that need a map decode on demand.
  Cleanup follows the last live page owner, including retained snapshots.
  This trades immediate release for safe ownership across concurrent reads.
* For packed bulk writes the writer uses the 256 MiB WAL byte threshold
  and encodes the live directory under the writer lock. This avoids
  repeatedly copying it at 65,536 operations. It can increase the count
  of small records replayed after a crash and block writers during a
  threshold checkpoint. Explicit checkpoints and WAL sync still apply.
  Ordinary background checkpoints and standalone backups retain their
  snapshot isolation machinery.
* The B-tree stages leaf cells in one reusable buffer per prepared
  mutation. The engine reuses bounded, cleared WAL frame and put headers.
  Go pointers remain in managed memory, including transaction headers,
  record blocks, ID strings and the JSON decoder's slice descriptors.
* Dense graph directories use a stable counting sort with an arena-backed
  numeric column. Sparse IDs retain the comparison sort. Large synced
  packed loads with frozen primary indexes can publish a compacted file
  directly at close, avoiding a second build of the adjacency directory.
  The new file still goes through the existing sync and replacement path.

### Measurement method

All runs used the same archived tree and disposable instrumented CLI module.
Each timed run created a fresh index with CPU sampling. Heap profiles used
a separate invocation with forced GC at the phase markers. Allocation
counts come from runtime.MemStats.Mallocs and byte totals from TotalAlloc.
Both are cumulative and exclude arena bytes. Peak process footprint
comes from /usr/bin/time -l. GB and MB are decimal. CPU percentages are
inclusive and can overlap.

## Follow-up native IR profile

The repeat allocated **251 MB on the Go heap during commit and close**
and **13.10 GB across the full CLI process**. Peak footprint was 7.64 GB.
Both final builds were slower than the earlier 72.17 s local repeat.
The allocation reductions reproduced. A wall-time improvement did not.

| Measurement | Final | Final repeat |
| --- | ---: | ---: |
| Full index (s) | 235.67 | 223.85 |
| Symbol ingestion (s) | 92.31 | 88.09 |
| Commit and lookup index (s) | 27.24 | 29.62 |
| Writer close (s) | 51.72 | 46.74 |
| Verification through status (s) | 0.50 | 0.55 |
| Commit and close allocations (MB) | 250.64 | 250.71 |
| Commit and close allocation count | 38,911 | 38,803 |
| Full CLI allocations (GB) | 13.19 | 13.10 |
| Full CLI allocation count | 112,146,070 | 112,146,194 |
| Peak footprint (GB) | 7.78 | 7.64 |
| Retired instructions (billions) | 522 | 520 |
| Compacted file (GB) | 2.00 | 2.00 |

The CLI counts end after printing the summary and before CPU profiler
shutdown. The repeat used a fresh database after package tests finished.
It spent 15.2% of sampled CPU in background marking, 33.4% in checkpoint
publication and 21.0% in symbol ingestion. The CLI analyzer and grouping
code together accounted for about 67 million allocation events. Symbol
ingestion accounted for another 44.9 million.

### Comparison with the starting checkout

The starting checkout included the local patch described below.
A fresh instrumented run confirmed 5.56 GB at commit and 2.16 GB at
writer close. Forced collections at the phase markers make this run
useful for allocation attribution only. It recorded 17.82 million heap
allocations from the start of commit through writer close.

Measurements use the same archived input and the local libra-code checkout
in a disposable module. The CLI markers surround symbol ingestion, edge
grouping, AddGraphEdges, graph commit including lookup-index creation,
writer close and the remainder of the process. The timed runs use CPU
sampling without forcing GC. Intervals include overlapping background work.
The original released and first-patch timings below were collected in a
different session. The same-session baseline used forced GC, so this is
not a controlled comparison of elapsed time.

| Go heap traffic, decimal GB | Local starting point | Revised |
| --- | ---: | ---: |
| Symbol ingestion | 11.085 | 5.125 |
| Graph staging | 1.050 | 0.500 |
| Commit and lookup index | 5.561 | 0.104 |
| Writer close | 2.160 | 0.147 |
| Commit through close | 7.722 | 0.251 |

Commit through close used 38,911 Go allocations, down 99.78% by count and
96.75% by bytes. For the full run, 4.38 GB had already been allocated
before database setup and 2.91 GB went to grouping edges in libra-code.
Symbols still account for most of the remaining database-side traffic.
An intermediate profile identified row metadata, background snapshot
copies and record transaction state as major sources. Pointer-bearing
maps, strings and slice headers remain in managed storage.

An intermediate build without the compacted page directory allocated
1.66 GB per reopen. The reader profile showed eager index loading,
graph row and property copies, and change-feed slot growth. Preserving
the existing page directory increased the compacted file from 1.215 GB
to 2.002 GB. In exchange, snapshot verification and status together
allocated 18 MB, down from 3.33 GB. A read of a single vertex can still
load the corresponding pages. Broad queries can materialize more.

The first of these two CPU profiles attributed 13.9% of samples to background
GC marking, 34.9% to checkpoint publication and 21.7% to symbol ingestion.
These are inclusive CPU shares. The original patched repeat retired 719 billion instructions.

The original and revised binaries printed identical index summaries,
including 984,246 IR nodes, 4,022,346 typed relation sites and the same
two package loading errors. Both binaries read the new file and returned
the same output as the old reader on the prior file for all ten behavior
benchmark slice queries. This is sampled traversal parity.

### Regression checks

The package run exposed a reverse B-tree cursor repeating a deleted
pivot’s successor. A deterministic deletion test reproduced it. The
cursor now keeps its selected key until movement and checks the page
identity and key before trusting a cached position. The deletion test
and concurrent cursor test passed 50 repetitions. Graph, B-tree,
single-file storage, library and integration packages passed the final
rerun, as did targeted race checks. Standard vet still reports four
existing unsafe-pointer conversions in the graph and B-tree registries
and B-tree page code. The remaining vet checks passed.

### What changed in the second pass

* The v10 writer seals the payload first, then walks the same sorted IDs
  to append the directory to the final image. Each address comes from the
  preceding slot length. Synchronous compaction reuses that image, including
  the offsets needed to build a lazy directory from frozen primary indexes.
* Native epochs pass homogeneous runs of edge additions directly to the WAL
  codec. Every row retains its own logical LSN. Mixed collections use the
  scalar operation path. ID remapping copies the ordered log only if an
  endpoint changes.
* The initial dense, add-only epoch uses the existing checkpoint reader.
  One arena holds numeric rows, property bytes, links in both directions
  and visibility flags. Graph close frees it under the lifecycle lock.
  Reading a vertex materializes its pages and temporal versions. A full
  historical degree scan can still materialize all versions. Sparse IDs,
  existing graphs and mixed mutations retain the mutable path.
* A bounded arena cache resolves qualified single-table endpoints using
  positions in the caller's string columns. The cache is released at the
  end of the statement. Full change-feed blocks share three numeric
  columns. Snapshots can outlive the writer, so their last reference
  owns the arena via Go runtime cleanup, like mapped snapshot pages.
* Secondary postings sort numeric references and ordinals, then write
  contiguous runs into a sized arena. A direct text column borrows existing
  strings and writes the common prefix during encoding. JSON row batches
  preallocate mutation capacity and transfer newly constructed scalar maps
  on insert. Public writes still detach caller-owned metadata.

The focused publication benchmark excludes graph creation, staging,
checkpoint I/O and shutdown. Publishing 65,536 property-bearing edges
took 288 Go heap bytes and three allocations per iteration over three
iterations. The graph page encoding benchmark used 380,765 bytes and
386 allocations. These measurements exclude native memory.

```sh
go test -run '^$' -bench '^Benchmark(InitialBulkEpoch|CheckpointGraphPages)$' -benchmem -benchtime=3x ./internal/graph ./internal/storage/singlefile
```

## Original comparison

| Measurement | v1.6.81 first run | v1.6.81 repeat | Patched | Patched repeat |
| --- | ---: | ---: | ---: | ---: |
| Full index wall time (s) | 514.12 | 87.42 | 297.21 | 72.17 |
| Time to database setup (s) | 95.5 | 4.4 | 30.0 | 4.6 |
| Symbol ingestion (s) | 108.74 | 23.47 | 119.08 | 22.90 |
| Commit (s) | 151.43 | 32.33 | 98.51 | 25.77 |
| Writer close (s) | 123.29 | 16.86 | 14.12 | 10.57 |
| Commit Go allocations (GB) | 15.91 | 15.91 | 5.55 | 5.56 |
| Writer close Go allocations (GB) | 15.10 | 15.10 | 2.16 | 2.16 |
| Total Go allocations (GB) | 55.36 | 55.52 | 30.56 | 30.60 |
| Peak process footprint (GB) | 30.11 | 27.07 | 25.30 | 23.38 |
| Retired instructions (billions) | 970 | 860 | 737 | 719 |

Commit through writer close allocated 7.71 GB on the Go heap, down 75%
from 31.01 GB in each released run. These phases include graph publication
and other work in addition to checkpoints. Across the full index, heap
traffic fell about 45%. Peak footprint fell 13.6% between the two repeat
runs. All GB values are decimal.

The repeat runs spent similar time in analysis and symbol ingestion.
The patched repeat finished 15.25 seconds earlier, with 12.85 seconds
saved between commit and writer close. The shared machine showed large
timing variation even before database setup. Treat these observations
as individual measurements. In the patched repeat CPU profile, background
GC marking accounted for 26.2% of samples, checkpoint publication 21.2%,
in-memory graph application 15.6% and symbol ingestion 15.5%. These are
inclusive shares.

## Workload and measurement

The input was a clean archive of LibraVDB at `9ad38755` (v1.6.80). The two
libra-code binaries used the same Go 1.27.1 build and instrumentation on
an Apple M2 with 24 GB RAM. Only the embedded library changed, from
v1.6.81 (`ba9b086`) to the local checkout via a temporary Go module
replacement. Each run started with no index and forced full native IR
with tests and VTA. The OS file cache was left intact between runs.

```sh
/usr/bin/time -l libra-code index -root "$tree" -force -native-ir
```

The CLI reported 873 files, 82,735 symbols, 984,246 IR nodes and 4,022,346
typed relation sites grouped into 3,779,532 native edges. Both builds
reported a partial snapshot with two load errors and zero reused bodies.

Stage measurements used differences in `runtime.MemStats.TotalAlloc` at
phase boundaries. This counts cumulative Go heap traffic, including
memory already freed. It excludes mapped arenas. Peak footprint comes
from macOS `time -l` and covers the whole process. A separate run took
heap profiles at phase boundaries to attribute allocations without
including the forced collections in the reported wall times.

## Checkpoint ownership

The writer uses the existing memory package for large pointer-free WAL,
graph image, adjacency sort and page buffers. It releases temporary sort
columns per owner and retains output through synchronous writes. Buffers
under 64 KiB and allocation failures use the heap. Pointer-bearing
metadata stays in Go memory. Graph plans borrow property bytes from
validated WAL frames. Both adjacency lists reuse encoded graph rows.
The writer computes checksums across ordered segments and writes the
existing file format without joining the entire index in memory.

## Focused regression benchmark

```sh
go test -run '^TestCheckpoint(Segment|Graph|Demand)' -bench '^BenchmarkCheckpointGraphPages$' -benchmem -benchtime=3x -count=1 ./internal/storage/singlefile
```

Building both directions for 65,536 property-bearing edges used 380,712
Go heap bytes and 386 allocations per iteration. The benchmark excludes
input generation, WAL publication and file I/O.

## Allocation profile before the follow-up

In the separate heap profile, four large allocation sites from the release
disappeared from the top twelve for commit through close. These were
demand page growth (8,780 MiB), graph row materialization (3,435 MiB),
joining the index block (2,635 MiB) and collecting graph WAL (1,844 MiB).
The largest remaining flat allocation samples were binary encoder string
and uint64 writes (946 and 931 MiB), graph temporal state (828 MiB) and
the final epoch operation slice (663 MiB). These samples exclude mapped
storage. Avoiding the second operation slice still leaves one Go slice
with pointer-bearing operations.

Symbol ingestion also warrants separate work. Its allocation profile
includes SQL insert execution, metadata cloning, snapshot capture and
paged state encoding. This phase can trigger storage checkpoints before
the final graph transaction.

## Compatibility

The patched writer's CLI summary matched the released build byte for
byte. The v1.6.81 and patched readers returned identical output on the
patched file for ten `slice -snapshot` queries drawn from libra-code's
behavior benchmark. This checks those traversals only.
