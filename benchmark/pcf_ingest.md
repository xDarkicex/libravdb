# PCF ingestion on Apple Silicon

## Follow-up on allocation costs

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
