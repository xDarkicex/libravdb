# Graph edge batches

Each row represents one directed insertion with weight 1. Create the endpoint
records and edge types first. An epoch can reference records it just staged.
Use explicit table names when an ID occurs in more than one table.

## SQL

```sql
INSERT INTO GRAPH_EDGES (source_table, source, type, target_table, target, properties)
VALUES ('runs', 'r1', 'CONTAINS', 'docs', 'a', '{"page":2}'),
       ('docs', 'a', 'CITES', 'docs', 'b', '{}');
```

For IDs unique across graph tables, positional tuples also work.

```sql
INSERT INTO GRAPH_EDGES VALUES ('r1', 'CONTAINS', 'a'), ('a', 'CITES', 'b');
```

Use the same column count in all tuples. Parameter binding works per row.
The affected count is the number of input edges. Outside an epoch, SQL
commits the batch in one graph transaction. Inside an epoch the edges
participate in savepoints, commit and rollback.

## Go and C

Use `SQLSession.AddGraphEdges(GraphEdgeBatch{...})` in an active epoch.
Populate `SourceTables`, `Sources`, `Kinds`, `TargetTables`, `Targets` and
optionally `Properties` (one JSON object as bytes or nil per row).
In Go the two table columns can also both be nil for unambiguous IDs.

Build the C library with `go build -buildmode=c-shared -o libravdb.dylib ./sdk/cgo`
on macOS, or use the platform's shared library extension. Include the generated
header. For an existing session with an active epoch, the equivalent C call is

```c
const char *st[] = {"runs", "docs"}, *src[] = {"r1", "a"};
const char *kind[] = {"CONTAINS", "CITES"}, *tt[] = {"docs", "docs"};
const char *dst[] = {"a", "b"}, *props[] = {"{\"page\":2}", NULL};
#define COL(a) ((LibraEdgeColumn){.data=(a), .count=sizeof(a)/sizeof((a)[0])})
char *error = DatabaseSessionAddGraphEdges(session, COL(st), COL(src),
    COL(kind), COL(tt), COL(dst), COL(props));
if (error) {
    fprintf(stderr, "%s\n", error);
    FreeString(error);
}
#undef COL
```

The five required columns have equal counts of nonempty UTF-8 strings.
Pass a zero-initialized last descriptor to omit properties. Each column
can use either a pointer array or a packed buffer. For packed input leave
`data` null and set `packed`, `bytes` and `count`. The buffer contains exactly
`count` NUL-terminated strings, including the final terminator, and at most
2,147,483,647 bytes. An empty packed property means no properties. Keep
each buffer and pointer valid and unchanged until the call returns.
Success returns NULL. Errors use the session SQL error JSON format.

## Ordering and cost

The resolver validates the entire batch before extending the mutation log.
A malformed row, invalid property object, unknown kind, missing or ambiguous
endpoint, or incompatible graph namespace leaves prior staged work intact.
All endpoints must belong to the same graph namespace. The engine retains
input order and each source collection in the shared transaction log. Existing
storage commit, recovery and duplicate-edge semantics still apply.

For B rows, U distinct (table, ID) pairs and K distinct types, qualified
batches use U logical endpoint lookups and K registry lookups. Unqualified
resolution can inspect all graph tables for each distinct ID. Property
decoding costs depend on the JSON payload. The epoch reuses the row buffer
and maps, clearing references after each call to avoid stale results.

Run the staging benchmark from the repository root with

```sh
GOMAXPROCS=1 go test -p 1 ./libravdb -run '^$' -bench '^BenchmarkGraphEdgeIngest$' -benchtime=20x -benchmem
```

Each operation stages 128 edges in a fresh epoch against committed records.
Setup, rollback, commit, disk synchronization and client marshalling are
outside the timer. Compare these results separately from end-to-end loads.

After building the Python SDK against the current native library,
`GOMAXPROCS=1 python3 sdk/python/benchmark_graph_edges.py` compares client
staging times on an isolated temporary database. It uses 128 mixed edges
with pre-encoded JSON properties and prebuilt SQL strings. It times the
SDK call including marshalling, alternates test order, drops two warmups
and reports the median of 50 trials per method. Each trial rolls back.

## Session staging measurements

In an active epoch, SQLSession.Exec and SQLSession.Query recognize the
qualified column order shown above, with or without the final properties
column. Simple quoted literal tuples go directly to the columnar resolver.
A parameter, a literal that requires unescaping, a different column layout,
or unrecognized syntax falls back to regular SQL parsing before any row is
staged. Outside an epoch SQL still uses the regular execution path.

The session reuses cleared scratch space across epochs for batches with
row capacity up to 1,024. The SQL lexer buffer also has a 64 KiB retention
limit. Endpoint IDs, kind resolutions and property references do not carry
over. For add-only transactions the add list is already in replay order.
Removing an edge, dropping a node or remapping provisional IDs materializes
a separate history before changing the list.

SQLSession also retains one private graph transaction buffer and an empty
transaction map. Successful rollback and synchronous commit release graph
references, clear the staged add array and keep up to 4,096 slots. Beginning
another transaction assigns a fresh transaction ID and snapshot. Public
EpochTx handles remain independent. Savepoint reconstruction or another
graph namespace can require an additional transaction.

Packed C columns borrow immutable bytes during the call. The C adapter
clears borrowed views on both successful and failed calls. The graph log
contains collection-owned names, numeric endpoints and types, and owned
normalized property bytes. Pointer-array strings still use C.GoString.

### Reproduction

Run from the repository root. To measure scratch setup, run the native
subbenchmark alone for one iteration in a fresh process.

```sh
GOMAXPROCS=1 go test ./libravdb -run '^$' -bench 'GraphEdgeIngest|EdgeEpochLifecycle|VectorWriteStage' -benchmem -benchtime=300x -count=5
GOMAXPROCS=1 go test ./libravdb -run '^$' -bench '^BenchmarkGraphEdgeIngest$/^native$' -benchmem -benchtime=1x
GOMAXPROCS=1 go test ./libravdb -run '^$' -bench '^BenchmarkVectorBatchWrite$' -benchmem -benchtime=20x -count=5
```

The edge staging timer excludes BEGIN and ROLLBACK. EdgeEpochLifecycle
includes them. VectorWriteStage creates a record transaction, stages 128
128-dimensional vectors with nil metadata and rolls back. VectorBatchWrite
uses Collection.InsertBatch with a metadata field, new keys and default
durability. Filesystem latency can dominate that measurement.

### Vector ownership and durability

The C vector entry points borrow float32 input for a bulk copy. A batch
uses one Go-owned vector block with capacity-limited row views. Repeated
transactional inserts and upserts use bounded blocks for copied vectors.
InsertOwned still transfers ownership directly. Metadata remains private.

For ordinary vector collections, the write path checks both collection
configuration and the current catalog for the implicit ID-only schema.
Other schemas go through defaults and constraint validation. Batch inserts
prepare metadata once and partition flat pointer storage by shard.

With the default group-commit policy a single storage request of at least
128 rows (half the normal 256-row group) triggers an immediate flush.
Smaller requests can still coalesce. An explicit WAL group target keeps
its usual policy. A logical batch may split into smaller shard requests.
All paths wait for the storage result. Earlier flushing can trade fewer
opportunities to combine concurrent writes for lower single-batch latency.

### Apple M2 measurements

Medians of five runs per build with GOMAXPROCS=1, alternating build
order. The baseline is the local three-allocation implementation before
session transaction reuse. All rows use 128 inputs per operation.

| Path | Before | After | Allocations before → after | Bytes after |
| --- | ---: | ---: | ---: | ---: |
| Native edge staging | 38.6 µs | 27.8 µs | 3 → 0 | 0 |
| Multi-row edge SQL | 63.9 µs | 50.1 µs | 3 → 0 | 0 |
| Prebuilt individual edge SQL | 164.6 µs | 127.0 µs | 10 → 0 | 0 |
| Individual edge SQL including string construction | 189.3 µs | 160.4 µs | 138 → 128 | 18,432 |
| BEGIN, native edge batch, ROLLBACK | 47.5 µs | 33.4 µs | 14 → 10 | 3,583 |
| Transactional vector insert staging | 88.3 µs | 34.0 µs | 777 → 146 | 103,936 |
| Transactional vector upsert staging | 75.3 µs | 29.9 µs | 777 → 146 | 103,936 |
| Durable vector batch | 6.61 ms | 5.24 ms | 2,246 → 1,094 | 301,436 |

Zero allocations applies to the measured warmed session with qualified
edges, committed endpoints and no properties. The first native batch
measured 10 allocations and 33,112 bytes. Larger batches, staged records,
timeouts, JSON encoding, result construction and durable commits can all
allocate. The Python benchmark with mixed JSON edges measured 137.1 to
110.5 µs for native calls, 133.5 to 111.7 µs for multi-row SQL and 837.8
to 813.7 µs for individual SQL on one 50-sample run per build.

### Durable graph writes

The head adjacency page stores registry slots for the current edge and
property tails. The slots fit in the unused space following the 158 overflow
entries. Appending finds the destination page in constant time. Writing a
property still costs time proportional to its byte length. An edge points to
the page and local offset where its length prefix starts. Deleting the last
edge on an overflow page moves the tail back before retiring that page.

Both direct graph commits and SQL epoch commits encode consecutive adds for
one collection as columns in an edge-add WAL frame. A block contains up to
4,096 edges and 8 MiB of property data. A collection change, removal, label
or record mutation ends the run. A singleton uses the existing scalar format.
A common source, kind and weight are stored once for homogeneous fanout.
Property end offsets index one byte slab. Each row retains its own logical
mutation LSN and the transaction shares one commit LSN.

Opening an older v2 database automatically upgrades its signature to
`LIBRASOA`, even if the application never writes a graph edge. The first
open requires space for a temporary copy in the same directory. Existing
scalar records remain readable alongside new block payloads (0x81).

Before first open, stop older applications and back up the database.
Upgrade every application that shares the file. v1.6.42 rejects the new
signature with `invalid database file magic`. Compaction preserves the
graph WAL. To roll back, restore the pre-upgrade backup. Changes made
after the backup will be absent from the restored file.

Direct graph requests now contribute to the group flush threshold. Under
default settings, a single request with 128 graph mutations or 1 MiB of
properties triggers immediate flushing. Smaller requests can coalesce.
Mixed SQL epochs retain their own synchronous transaction boundary.
Neither path publishes an acknowledged commit before synchronous WAL
completion when synchronous durability is configured.

Run these commands from the repository root on each build. For an older
checkout, copy the two graph_durable_bench_test.go files into their
respective packages first.

```sh
go test ./libravdb -run '^$' -bench '^BenchmarkDurableFanout$' -benchtime=1x -count=3 -cpu=1
go test ./internal/storage/singlefile -run '^$' -bench '^BenchmarkGraphGroupCommit$' -benchtime=128x -count=3 -cpu=1
```

The fanout benchmark times 32,768 distinct edges, including 128 SQL session
epoch begins, native staging calls, synchronous commits and graph publication.
Endpoint setup and database close are excluded. The group benchmark isolates
128-edge requests through the direct storage queue and includes WAL sync
and change capture, without graph publication. Compare WAL bytes using the
write counters. File growth also includes checkpoints and file replacement
during automatic compaction.

#### Apple M2 durable results

Medians of three runs with one Go CPU, baseline 6b597f8 and the same
benchmark sources on both builds. Each epoch fanout run has 128 commits.

| Workload | Before | After | WAL bytes/edge before → after | Allocations per run before → after |
| --- | ---: | ---: | ---: | ---: |
| Epoch fanout, plain | 34,713 edges/s | 44,194 edges/s | 97.54 → 8.887 | 417,757 → 178,877 |
| Epoch fanout, JSON | 26,342 edges/s | 37,338 edges/s | 142.5 → 57.89 | 779,682 → 442,468 |
| Direct queue, one 128-edge commit | 6.54 ms | 4.35 ms | 98.07 → 9.773 | 265 → 10 |

The baseline crossed the automatic compaction threshold, registering two
checkpoint counter increments versus one after the change. File growth
during the timed interval was 159.4 → 172.0 bytes per plain edge and
204.4 → 221.0 with properties. These runs include that difference in
maintenance work and do not establish a steady-state file size reduction.
