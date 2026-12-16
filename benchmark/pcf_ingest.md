# PCF ingestion on Apple Silicon

## Checkpoint latency across consecutive replays

Run the fixture below with `native 1024 --replays 3` or `neo 1024 --replays 3`.
[Raw timings](pcf_checkpoint.csv) cover four alternating sequences per build
on the M2 after two Neo4j warmup pairs. Iteration zero is fresh ingestion.
Each replay uses the same open store. Times are medians in milliseconds.
The three-replay column sums each sequence before taking its median.

| Build | Fresh total | Replay 1 total | Replay 2 total | Replay 3 total | Three replays |
|---|---:|---:|---:|---:|---:|
| 9c8f65c | 1,528.4 | 1,159.5 | 1,817.6 | 1,361.7 | 4,330.0 |
| Optimized | 1,573.6 | 1,161.3 | 1,211.6 | 1,317.0 | 3,679.6 |
| Warm Neo4j 5.26 | 2,181.9 | 1,674.4 | 1,647.1 | 1,600.0 | 4,934.1 |

| Build | Replay 1 commit/close | Replay 2 commit/close | Replay 3 commit/close | DB close | Reopen, verify and close |
|---|---:|---:|---:|---:|---:|
| 9c8f65c | 55.1 | 649.6 | 166.7 | 1,138.7 | 623.6 |
| Optimized | 66.2 | 59.1 | 72.8 | 685.7 | 596.8 |
| Warm Neo4j | 12.1 | 11.4 | 8.1 | — | — |

Neo4j consumes MERGE results during row writing and still leads on isolated
commit. First replay commit varied from 53 to 86 ms on the new build.
Fresh total regressed 3%. The native sequence including opening, all count
checks, shutdown and verified reopen fell from 8.512 to 7.454 seconds.
Neo4j stayed running, so its sequence excludes server restart and recovery.
Four samples cannot establish tail latency.

### Where commit time went

Separate diagnostic timings on 9c8f65c reproduced a 54 ms first replay.
Routing and field merge took 13.4 ms, storage and graph preparation 3.3 ms,
overlapping B-tree preparation and exact comparison 15.2 ms, frame construction
and encoding 3.3 ms, append and sync 8.2 ms, feed preparation 1 ms, record
application 8.4 ms and publication 0.8 ms.

The 647 ms second replay included 191 ms of index and comparison work.
A separate probe isolated 188 ms in B-tree mutation preparation. Starting
page allocation in the last successful segment avoided repeated reclamation
scans of full pools and reduced preparation to 5.7 ms in a follow-up probe.
Checkpoint estimation took 147 ms, encoding 184 ms, snapshot append 33 ms,
index work 5 ms and metadata publication with sync 48 ms.

A synced bulk metadata commit can now schedule one worker after WAL sync,
version and feed publication. It freezes records and history under the engine
lock, estimates and encodes outside that lock, then rechecks the local state
and locked file identity and length before publication. A local write can
trigger one retry. At twice the dirty threshold, commits fall back to synchronous
checkpointing. Snapshot capture, publication and sync can still contend with
other writers. Background snapshots omit derived indexes, which rebuild on
reopen. Automatic compaction can reuse the encoded snapshot. Close waits
for the worker and checkpoints outstanding changes.

## Shared ID prefixes and bulk updates

[Raw timings](pcf_prefix.csv) cover four fresh/replay pairs per build on
the same M2 and PCF fixture, with 1,024-row batches, alternating order
and two Neo4j warmup pairs. Values are medians in milliseconds. Rows plus
close is computed per run before taking the median.

| Build | Fresh total | Fresh close | Replay rows | Replay close | Replay rows plus close | Replay total |
|---|---:|---:|---:|---:|---:|---:|
| f700ec6 | 1,502.3 | 324.3 | 458.8 | 90.0 | 537.8 | 1,143.8 |
| Optimized | 1,508.4 | 320.2 | 460.5 | 53.2 | 518.2 | 1,126.7 |
| Warm Neo4j | 2,087.9 | 296.8 | 913.2 | 11.0 | 923.2 | 1,605.8 |

Replay close fell 40.9% versus f700ec6. The separate diagnostic runs
measured 3,475,240 WAL bytes versus 7,420,695 for the replay transaction,
a 53.2% reduction. Neo4j consumes MERGE results during row writing.
It still leads on isolated replay close.

In a diagnostic run, preparing the storage operations took 2.5 ms.
Bulk updates sort unique IDs once and merge omitted fields in parallel.
Exact comparison and B-tree delta preparation ran concurrently and took
about 16 ms together. The comparison is discarded if refresh changes the
state, LSN or applied WAL offset. Frame encoding took 0.5 ms, sync took
6.2 ms, and applying records took 7 ms. These single observations explain
the work inside close and should not be added to the medians.

### WAL compatibility and history

V5 repeat puts store an ID suffix after the common prefix of the preceding
repeat in the same transaction and collection. Each run starts with a
full v4 identity and refreshes it at least every 64 puts. Both checksums
are verified before reconstructing IDs for recovery and the change feed.
Each operation retains its own LSN and exact base identity checks. Update
all processes sharing the file before using this writer. Older binaries
cannot replay v5. Existing v4 and full records remain readable.

### Consecutive replay commits

Run `python benchmark/pcf_heap.py RUN_DIR --commit-only --replays 3`.
The table compares single Go heap probes before and after the checkpoint
and history changes, using the same fixture. It excludes mapped memory,
the Python process and the Neo4j JVM.

| Replay | Allocations at 40d09ed | Allocations after | MB at 40d09ed | MB after |
|---|---:|---:|---:|---:|
| First | 949 | 808 | 41.0 | 41.1 |
| Second, synchronous checkpoint | 192,885 | 736 | 154.0 | 55.9 |
| Third | 38,140 | 837 | 52.3 | 53.5 |

Short histories grow in bounded blocks with capacity-limited slices.
Large snapshots use temporary mapped memory, released after the write.
This moves the snapshot buffer off the Go heap. It still costs memory
and I/O. B-tree page serialization uses fixed-width fields, verified
byte-for-byte against the original encoding. Backup capture copies the
history intervals so that live pruning cannot modify the backup.

The second replay took 663 ms to close in this probe, versus 668 ms before
the checkpoint changes. The probe shown observed one GC cycle on each of
the second and third replays. Another run recorded 806, 725 and 839 allocations
with no GC cycles during replay commits. The Neo4j comparison measures the
first replay only. The baseline close varied from 71 to 130 ms across
the four pairs, versus 51 to 67 ms for the optimized build. Fresh total
increased by 0.4%. These samples describe one workload.

## Compact WAL for repeated metadata

[Raw timings](pcf_repeat.csv) cover four fresh/replay pairs per build on
the same M2 and PCF fixture, with 1,024-row batches, alternating order
and two Neo4j warmup pairs. Values are medians in milliseconds. Rows plus
close is computed per run before taking the median.

| Build | Fresh total | Fresh close | Replay rows | Replay close | Replay rows plus close | Replay total |
|---|---:|---:|---:|---:|---:|---:|
| 5f93ec3 | 1,539.1 | 324.4 | 466.2 | 104.1 | 573.6 | 1,194.9 |
| Compact WAL | 1,522.1 | 324.8 | 461.2 | 78.5 | 549.0 | 1,178.0 |
| Warm Neo4j | 2,155.7 | 331.9 | 910.1 | 8.5 | 920.3 | 1,601.6 |

Replay commit and close fell 24.6%. Neo4j consumes MERGE results
before commit and still leads on close. The replay transaction wrote
7,420,695 WAL bytes versus 29,006,885 at 5f93ec3 (74.4% less), measured
at the append boundary with separate diagnostic builds. This excludes
checkpoints and schema work. In one instrumented compact commit, frame
construction, comparison and layout took 15.2 ms together, encoding
0.6 ms, append 2.2 ms and sync 8.4 ms. These are single observations.

### Recovery and compatibility

Single-file B-tree epochs can encode an unchanged metadata row as a v4
record put. The reference identifies its collection, ID, ordinal, graph
node, base version and base update LSN. Each update still has a separate
frame and LSN. Readers apply the usual history, version, index and feed
operations. A wrong or missing base fails recovery. Older readers cannot
replay these frames. Upgrade all processes sharing a database before
using the new writer. Full puts and snapshots keep their existing formats.

Workers compare exact values while the commit thread assigns LSNs and
builds frames under the same refreshed write lock. Changed rows, vector
rows, unsupported values and batches with ambiguous key ordering use
full puts. No sync or checksum is skipped.

Two separate commit-only probes measured 46.8 MB of Go heap allocation
on replay, up from 46.2 MB. Both builds allocated about 38.7k objects
and ran zero GC cycles in that interval. Compact commit samples ranged
from 74 to 108 ms. Abrupt process exit and reopen reproduced the earlier
row and relationship hashes. This check does not simulate power loss.

## Replay commit profile

[Four fresh/replay pairs per engine](pcf_replay.csv) used the same M2,
fixture, warmups, transaction boundaries, alternating order and 1,024-row
batches as the durable epoch comparison below. The baseline library is
11d7bf1. Times are medians in milliseconds. Rows plus close uses the sum
within each sample before taking the median.

| Build | Fresh total | Fresh close | Replay rows | Replay close | Replay rows plus close | Replay total |
|---|---:|---:|---:|---:|---:|---:|
| 11d7bf1 | 1,519.7 | 333.5 | 463.9 | 127.0 | 598.8 | 1,233.0 |
| Optimized | 1,563.0 | 323.7 | 471.6 | 104.9 | 580.3 | 1,208.6 |
| Warm Neo4j | 2,194.4 | 310.4 | 942.3 | 9.0 | 951.0 | 1,636.7 |

Replay commit and close fell 17.4%. Neo4j still leads at
transaction exit. Its driver consumes each MERGE result during row writing.
LibraVDB stages rows and performs merge, index preparation and WAL work at
exit. Both timings include the context manager closing the transaction.

### Inside a replay commit

These are single diagnostic runs with temporary wall timers around
`commitTxWithGraphReceipt` and single-file `commitTx`. They explain the
costs without assuming every run matches the median. The append interval
includes checksums, the file write and change-feed staging.

| Milliseconds | Before | After |
|---|---:|---:|
| Routing and locks | 1.4 | 1.4 |
| Build state, merge and validate | 18.7 | 17.9 |
| Sort and prepare storage operations | 10.0 | 9.8 |
| Apply ordinals and prepare graph operations | 2.6 | 2.6 |
| Prepare index | 15.7 | 4.7 |
| Build WAL frames | 2.8 | 1.4 |
| Size and lay out WAL spans | 8.6 | 8.2 |
| Encode WAL payloads | 16.1 | 15.8 |
| Append | 9.0 | 8.9 |
| WAL sync | 19.7 | 18.7 |
| Record pending commit, apply records and publish indexes | 10.8 | 10.9 |

Adjacent equal-width updates can reuse a private B-tree leaf after exact
key comparison. A mismatch returns to normal traversal. The transaction
allocates base and update headers in blocks of up to 256 and skips a
record lookup when a graph ID is already available. The WAL format,
version history, sync and publication order are unchanged.

The separate commit-only heap probe recorded 38,732 and 38,733 Go
allocations on replay, down from 114,259 and 114,255. Allocated bytes
changed little (46.6 to 46.2 MB). Neither build collected during those
replay commits. Fresh total time increased 2.8% in this sample even
though median fresh close decreased. These four pairs do not establish
whether that change is repeatable.

## Durable epoch commit

[Raw samples](pcf_commit.csv) cover four fresh/replay pairs per engine on the
same M2 and PCF fixture with 1,024-row batches. After two Neo4j warmup pairs,
the order was Neo4j, baseline, optimized, optimized, baseline, Neo4j, then
Neo4j, optimized, baseline, baseline, optimized, Neo4j. Neo4j retained its
constraints. Process RSS includes both phases and excludes the Neo4j server.

| Median milliseconds | Fresh total | Fresh commit and close | Replay total | Replay commit and close |
|---|---:|---:|---:|---:|
| 560a92a | 1,639 | 380 | 1,434 | 344 |
| Optimized | 1,596 | 338 | 1,225 | 124 |
| Warm Neo4j | 2,208 | 350 | 1,649 | 10 |

Native replay commit and close fell 64%. Neo4j still finished that phase
faster. The phases include different amounts of client and server work.
These measurements cover one workload. Small fresh differences may be noise.

Separate diagnostic timers put baseline replay WAL sync at about 8 ms and
record application at 193 ms. Skipping empty vector slots reduced application
to about 11 ms in a diagnostic run. Allocation profiles also showed about
56 MiB of metadata cloning and 46 MiB of WAL buffer growth. The optimized
path transfers private epoch metadata for eligible B-tree writes and encodes
directly into disjoint WAL spans. Sync, checksums and checkpoint policy remain
in place. Reopening after abrupt process exit reproduced the earlier row and
edge hashes. This check does not simulate power loss.

Run `python benchmark/pcf_heap.py RUN_DIR --commit-only` with the same probe
in each checkout. Two separate processes per build gave the following rounded
Go heap deltas during epoch exit. These exclude mapped memory and Python.
GC counts are observations for this interval only.

| Phase | Allocated MB | Allocations | GC cycles |
|---|---:|---:|---:|
| Fresh baseline | 324.4 | 1,434k | 2 |
| Fresh optimized | 128.8 | 543k | 1 |
| Replay baseline | 199.1 | 1,081k | 1 |
| Replay optimized | 46.6 | 114k | 0 |

## ApexJSON v2.1.0

The [four fresh/replay pairs per engine](pcf_apex21.csv) used the
same alternating order, two Neo4j warmup pairs and 1,024-row batches as the
previous run. Native median time was **26.6% lower on fresh ingestion and
12.0% lower on replay** than warm Neo4j on this Apple M2. The change in native
replay time from 1.438 s to 1.436 s is within run-to-run variation.

| Median milliseconds | Native fresh | Neo4j fresh | Native replay | Neo4j replay |
|---|---:|---:|---:|---:|
| Check schema | 89.7 | 7.2 | 0.4 | 5.7 |
| Look up existing edges | 0.1 | 1.1 | 0.1 | 0.9 |
| Load graph | 469.9 | 415.1 | 405.7 | 455.9 |
| Upsert graph rows | 366.4 | 979.1 | 467.2 | 930.1 |
| Add outgoing edges | 29.2 | 171.2 | skipped | skipped |
| Commit and close | 381.8 | 323.5 | 344.1 | 8.1 |
| **Total including preprocessing** | **1,583.5** | **2,156.7** | **1,435.8** | **1,631.0** |

With one decoder per SQL session, the CGo adapter borrows input for the
duration of each batch. The executor owns retained strings before the
decoder resets. The heap probe below measured 1,725 MB, 12.20 million
allocations and seven collections across three replays in each of two
processes. Compared with 9098084, allocated bytes fell 5.6% and object
count fell 3.6%. Median peak RSS of the four native PCF Python processes
was 997 MB including the embedded engine. Neo4j runs in a separate JVM.

### Isolating the module upgrade

[Five samples per benchmark](apex21_consumer.csv) use the
[ApexJSON consumer overlay](https://github.com/xDarkicex/apexJSON/blob/v2.1.0/v2/testdata/libravdb/apex_consumer_test.go)
on each build with its own pinned go.mod. Times are medians in microseconds.
The last column shows allocations per operation before and after migration.

| Operation | v2.0.4 at 9098084 | v2.1.0 at c32067d | Migrated | Allocations |
|---|---:|---:|---:|---:|
| Encode graph statistics | 39.73 | 10.69 | 10.77 | 528 → 6 |
| Decode graph statistics | 17.16 | 9.14 | 8.94 | 270 → 14 |
| Raw membership, 64 keys | 65.37 | 16.27 | 15.82 | 1 → 0 |
| SQL membership, 1 key | 515.19 | 525.99 | 270.19 | 760 → 564 |
| SQL membership, 64 keys | 628.32 | 607.37 | 368.87 | 892 → 696 |

The 64-key SQL query allocated 1,332,568, 1,332,565 and 728,774 bytes
per operation respectively. Live single-file reads now project before copying
and transfer owned fields into SQL rows. Epoch, sharded and temporal reads
retain their previous isolation paths. The raw 64-key case still averaged
2 bytes per operation despite rounding to zero allocations. Peak RSS of
the benchmark processes was 47.7, 35.2 and 38.9 MB respectively. Other
tests ran on the machine during parts of the series, so timings are
indicative and allocation counts are the more stable comparison.

To reproduce, follow the [upgrade guide](https://github.com/xDarkicex/apexJSON/blob/v2.1.0/v2/LIBRAVDB_HANDOFF.md)
and omit the local replacement from its overlay script. Use the same overlay
for all three checkouts, with Go 1.25.7, eight logical CPUs, 350 ms per
benchmark and five samples. The PCF pairs preceded the final nested-key
guard and SQL allocation refinements. The heap and recovery probes were
repeated after those changes.

## Follow-up on allocation costs at 9098084

Across [four pairs per engine](pcf_after.csv), native batches took **23.6%
less time on fresh ingestion and 10.5% less on replay** than warm Neo4j.
Each group of four ran Neo4j, native, native, Neo4j after two Neo4j warmup
pairs. Both used 1,024 rows per batch and the fixture below. All four native
totals beat all four Neo4j totals in each phase. Individual stages varied.

| Median milliseconds | Native fresh | Neo4j fresh | Native replay | Neo4j replay |
|---|---:|---:|---:|---:|
| Verify integrity | 20.0 | 20.0 | 19.7 | 20.3 |
| Check schema | 87.4 | 6.8 | 0.5 | 6.3 |
| Look up existing edges | 0.2 | 1.3 | 0.1 | 0.9 |
| Load graph | 476.8 | 412.6 | 397.9 | 453.3 |
| Upsert graph rows | 384.2 | 964.5 | 477.9 | 909.9 |
| Add outgoing edges | 28.4 | 163.8 | skipped | skipped |
| Commit and close | 364.2 | 291.6 | 345.8 | 7.7 |
| Other work | 233.4 | 210.7 | 198.1 | 205.8 |
| **Total** | **1,602.8** | **2,097.0** | **1,437.5** | **1,606.9** |

Fresh native runs create schema in an empty database. Neo4j retains its
constraints. Graph loading and verification include shared PCF code. The
commit gap includes work that Neo4j performs while consuming statements.

A separate Go runtime probe measured three consecutive replays after one
fresh ingest per process. The two runs at 60c5831 averaged 1,915 MB and
13.13 million allocations. Two follow-up runs averaged 1,827 MB and 12.65
million allocations, down 4.6% and 3.7%. The baseline recorded seven GC
cycles both times and the new build recorded eight and seven. These are
cumulative Go allocations in decimal MB. Python, off-heap allocations and
peak memory are outside these counters. GC time remains an open question.

Run `"$P" benchmark/pcf_heap.py "$R"` on macOS with the environment below.
It builds a temporary SDK with a Go overlay to read runtime.MemStats.
For encoding and metadata copy costs alone, run
`go test ./internal/storage/singlefile -run '^$' -bench ParallelPutFrames -benchmem`.

## Initial comparison at 60c5831

LibraVDB with native epoch batches took **20.1% less time on fresh ingestion**
and **8.3% less on replay** than warm Neo4j on the December 16 local run.
The SQL path alone still trailed Neo4j on replay.

| Adapter | Graph row batch | Pairs | Fresh median | Elements/s | Replay median | Rows/s |
|---|---:|---:|---:|---:|---:|---:|
| Native epoch batches | 1,024 | 6 | 1.628 s | 46,259 | 1.468 s | 25,834 |
| Neo4j UNWIND + MERGE | 1,024 | 6 | 2.037 s | 36,967 | 1.601 s | 23,682 |
| Patched LibraVDB SQL | 128 | 3 | 1.855 s | 40,590 | 1.846 s | 20,541 |

[Final phase timings](pcf_paired.csv) include every timed run. Pair numbers
identify successive fresh/replay pairs. Each group of four used Neo4j, native,
native, Neo4j in that order, with a new Python process for each pair. The three
SQL pairs ran afterward in one process. Native won every comparison. Native
replay ranged from 1.450 to 1.486 s and Neo4j from 1.582 to 1.650 s.
These are observations on one machine and one document.

[Earlier exploratory runs](pcf_ingest.csv) measured stock 1.6.46 at medians
of 2.194 s fresh and 5.948 s replay. Indexing transaction-local mutations by
collection and ID brought replay to 2.631 s. Those earlier trials had fewer
repetitions and different warmup conditions.

## Where replay time went

The Python profile of the indexed build measured 725 ms in epoch exit,
569 ms loading the graph and 72 ms in standalone database calls. Profiling
added overhead. The Go allocation profile showed substantial copying of
nested metadata, JSON canonicalization, parameter construction and snapshot
buffer growth. The initial containment query loaded unrelated graph tables.

| Final replay stage | Native median | Neo4j median |
|---|---:|---:|
| Verify integrity | 20 ms | 20 ms |
| Check schema | 0.4 ms | 5 ms |
| Look up existing edges | <0.1 ms | 0.8 ms |
| Load graph | 401 ms | 450 ms |
| Upsert graph rows | 476 ms | 913 ms |
| Commit and close epoch | 375 ms | 9 ms |
| Remaining work including row conversion and small writes | 195 ms | 205 ms |

Stage medians need not sum to the total. PCF preprocessing varies between
runs. The median per-run sum of schema, lookup, row writes and commit was
854 ms native versus 930 ms Neo4j. Neo4j's driver consumes each statement
before commit. Comparing commit times alone would miss that work.

## Scope and correctness

The fixture is RUN-20261215T005626Z-27ada9ae. PCF materialize_run includes
file reads, SHA-256 verification, schema checks, model conversion, staging and
commit. Opening the store, loading the registry, count checks, reopening and
shutdown are outside the timer. Fresh ingestion writes 37,912 rows and 37,373
edges. Replay upserts all rows but skips edge creation when PCF finds the
existing containment edge. Both adapters use these same boundaries.

The 528 relationship records are nodes on Neo4j, mirroring the PCF table.
Neo4j uses unique IDs per label, JSON text for nested metadata, and edge MERGE.
LibraVDB stores JSONB. Native batches bypass SQL text generation and binding,
then enter the SQL insert executor with an ID conflict plan. Existing fields
absent from a batch are preserved. PCF supplies complete rows for this test.
The adapters check node and relationship counts on each pass. Neo4j retains
its constraints and warm JVM between pairs. Each LibraVDB pair creates a
temporary database and rechecks counts after a clean reopen.

The separate [recovery test](pcf_recovery.py) exits the writer without closing
the database after the replay commit. It reopens each file and compares sorted
row hashes including metadata and versions, plus every typed endpoint pair,
between native and SQL. This caught a pre-existing graph identity defect.
Epoch updates could reserve a new ID for the WAL while retaining the old one
in memory. Preparing existing records with their durable IDs fixes future
updates. This change does not repair prior WAL records. WAL sync, checkpoints,
history and version increments remain enabled. Parallel workers encode payloads
and prepare private metadata copies. The commit thread assigns IDs and LSNs and waits before writing the WAL.
The test covers process exit after acknowledgment. It does not simulate power
loss or establish property or durability equivalence across engines.

## Reproduction

Use the sibling Pupate certification framework with the fixture and registry.
The local test used macOS arm64, Python 3.14.6, Neo4j Community 5.26.0,
Corretto 21, a 1 GiB heap, 512 MiB page cache and Python driver 5.28.2.
Use a dedicated empty Neo4j database at 127.0.0.1 port 17687 and export
NEO_PASSWORD. The benchmark removes its nodes after each pair. Warm the server
before collecting the alternating runs. The SDK is built in a temporary path.

```sh
set -e
F=../pupate/certification/framework
R=$F/../runs/RUN-20261215T005626Z-27ada9ae
P=$F/.venv/bin/python
D=$(mktemp -d)
uv pip install --python "$P" --target "$D" neo4j==5.28.2
cp -R sdk/python/libravdb "$D/"
go build -buildmode=c-shared -o "$D/libravdb/ext/libravdb.dylib" ./sdk/cgo
export PYTHONPATH="$D"
"$P" benchmark/pcf_ingest.py "$R" neo 1024 1024
for engine in neo native native neo neo native native neo neo native native neo
do
    "$P" benchmark/pcf_ingest.py "$R" "$engine" 1024
done
"$P" benchmark/pcf_ingest.py "$R" libra 128 128 128
"$P" benchmark/pcf_recovery.py "$R"
```

The [Native adapter](pcf_ingest.py) overrides only write_graph_rows.
Use the rebuilt [Python SDK](../sdk/python/README.md) and pass each slice
of up to 1,024 dictionaries to session.upsert_rows inside the existing
epoch. The installed wheel and sibling PCF checkout were left unchanged.
