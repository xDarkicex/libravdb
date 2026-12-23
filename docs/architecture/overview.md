# How LibraVDB executes a query

LibraVDB runs inside the application. [Open](../../libravdb/database.go)
creates a database handle over the single-file storage engine. Collections
hold records with IDs, metadata and optional vectors. Graph tables also
associate records with graph vertices. The same data can be accessed from
collection methods, SQL and graph patterns.

## From client to result

1. **Choose an entry point.** [Collection.Search](../../libravdb/collection.go)
   takes a query vector and neighbor count. [Database.QueryWithParams](../../libravdb/sql.go)
   accepts SQL and Cypher-style statements. The [PostgreSQL listener](../../pgwire/api.go)
   delegates protocol work to [internal/pgwire](../../internal/pgwire).
   [SQLSession](../../libravdb/sql_session.go) holds connection-local state.
2. **Parse and bind.** The SQL entry point uses the lexer, [SQL helpers](../../internal/sqlparse)
   and [optimizer](../../internal/optimizer). Named Go parameters and decoded
   protocol values are bound separately from the statement text. The
   [catalog](../../internal/catalog) supplies schema information.
3. **Choose a read view.** A current read sees committed state. An epoch
   also sees its staged changes. An AS OF query resolves a retained point.
   A history CTE evaluates its own bounded range. See [snapshot rules](../queries/temporal.md).
4. **Execute.** Depending on the statement, execution can scan records,
   look up an index, traverse edges or combine intermediate results.
   Use [EXPLAIN ANALYZE](../queries/sql.md#explain-analyze-for-graph-queries)
   on a read to inspect actual work. Native queries return `SearchResults`.
   Column names matter when projecting more than one binding.

## Identities and access paths

| Data | Lookup and implications |
| --- | --- |
| Records | A record ID belongs to a collection. Qualify both endpoints when the same ID occurs in multiple [graph tables](../queries/mixed.md#linking-rows-across-graph-tables). |
| Graph | [Graph structures](../../internal/graph) represent typed edges. Each matching path can produce a separate row. Use an existence predicate when only membership matters. |
| Vectors | [Flat, HNSW and IVF-PQ](../../internal/index) serve neighbor searches. [Scoring joined bindings](../queries/vector.md#ranking-graph-bindings) computes distances on those rows. Repeated destinations can occupy several top results. |
| History | [The history planner](../../libravdb/temporal_plan.go) can skip unrelated edge-only commits for eligible changes and intervals. VERSIONS must visit every requested state. |

## A mixed read

In [historical evidence retrieval](../unified-query-cookbook.md#retrieve-historical-evidence),
SQL selects eligible records at a retained snapshot. The final seed CTE
supplies bindings to MATCH. Traversal expands each seed and the query
ranks the resulting evidence. Limiting seeds restricts which paths can
be reached. Limiting the final result restricts only what is returned.

An optional match can yield a missing destination. Handle its null score
explicitly. If the output should contain unique documents, group by the
destination before applying a global limit. The [binding tests](../../libravdb/scored_join_bindings_test.go)
cover the interaction of filtering, distance and row identity.

See [storage and transactions](storage.md) for publication and recovery.

## Single-file retention and WAL compaction

The default retention duration is zero, which keeps all historical versions.
With a positive `WithTemporalRetention`, calling `CompactHistory` computes
the cutoff, limits it to the oldest pinned snapshot on the handle and
publishes the retained state using the storage engine's compaction path.
Plan for a full snapshot rewrite when explicitly pruning history.
To avoid lock inversion with concurrent queries, explicit history
compaction captures synchronous B-tree images before taking the
engine publication lock. Other primary indexes rebuild on reopen.

For ordinary synchronous writes on a paged checkpoint, every fourth
incremental checkpoint also attempts a lossless rewrite of the WAL tail.
It keeps transaction boundaries, commit timestamps and graph operations,
compresses eligible record puts, and copies only reachable checkpoint
pages. The writer leaves the previous packed WAL prefix intact.

This fast path uses filesystem cloning on macOS and reflinks on Linux.
A temporary sibling holds the new generation during the rewrite. The
writer truncates that copy, syncs it, replaces the database atomically and
syncs the parent directory. Existing readers keep their original mappings.
The database needs no persistent sidecar. Without clone support, or when
the section to rewrite exceeds 64 MiB, the writer skips this optimization.

### Incremental packing and startup

On large paged snapshots, the first lossless promotion from the original
snapshot can add an optional copy of the root with a fixed-width payload
page table. The entry lives inside a directory chunk at the start of the
retained stream. Open validates its checksum and snapshot identity. If the
hint or copy is missing, the original root remains authoritative. Already
sealed files keep their existing layout until a new base is built.

After a seal, the first three eligible writers in each four-run cycle can
prepare compressed copies of the preceding intervals. Each copy immediately
follows the original interval inside the database. The next ordinary open
skips these copies and replays the short, uncompressed suffix. The fourth
writer checks both the source and prepared bytes and packs the remaining
interval. Missing or damaged copies fall back to compression from the
original frames. The replacement discards the staging data. This trades
additional temporary bytes and write traffic for less work on the writer
that publishes the checkpoint. Read-only opens skip output encoding.

### Historical point reads

On a paged database with unlimited retention, each eligible lossless pack
adds an optional history index inside the same file. Each page covers one
interval of committed transactions. It records commit times, row versions,
deletions and offsets into the existing WAL. The directory stores the LSN
and timestamp bounds and a small key filter per interval. A point read
checks the selected index page and the referenced record before decoding
it. A request newer than the last indexed commit can build a temporary
index of the unsealed suffix, limited to 16 MiB and cached until a write.

New synchronous paged snapshots also index the commit catalog, row creation
times and archived versions. These indexes reference the existing snapshot
payloads. Use `GetAtLSN` or a historical SQL query with an exact string ID
predicate to read a single row. Additional predicates still apply. Numeric
ID comparisons, disjunctions and general scans retain scan semantics.

An older file needs no conversion. Unindexed history, unsupported encodings
such as repeat anchors, pruned history and large uncovered tails can require
full materialization. A new vacuum can index older versions, subject to the
snapshot size limit. The optional pages use the existing directory framing.

### Automatic checkpoints and reclamation

With the default unlimited retention, a synchronous paged writer promotes
each successful lossless pack to a durable checkpoint. The clone keeps
the original snapshot and all transaction frames preceding the previous
sealed directory. Packing starts at that directory, discards superseded
directories and copies the new transactions and reachable pages. The
header records the new directory bounds and preserves the existing
history floor, even when switching from positive retention. Only bytes
after this durable checkpoint count toward the 64 MiB fallback. Ordinary
reopen uses the directory and replays its suffix. If no history index covers a read, the engine can still reconstruct it
from the original snapshot and retained frames.
Storage grows with history even when the live key set stays constant.

With positive retention, a synchronous paged writer measures the entire
tail after the base image, including compressed WAL and incremental
directories. Starting at 32 MiB, the first single-transaction reopen
after packing can promote the consolidated directory to a durable base.
The writer tries again at 64 MiB. This requires positive retention,
clone support, a pinned directory with at most 2 MiB of trailing writes,
and a reduction of at least 25% in the measured tail.

The replacement shares the immutable snapshot and indexes via the
filesystem clone. It copies the live pages and uncheckpointed suffix.
The recovery stream keeps transaction order, changefeed identities,
graph operations and the row visible at the retention floor. Superseded
puts retain their identity and version transition with empty payloads.
A checksummed header stores the retention floor and directory location.
Newer checkpoints cannot recycle this directory. Losing the current
hint falls back to the durable base and a longer replay.

At 64 MiB or more, if incremental replacement cannot proceed, the writer
freezes primary indexes and rewrites the retained snapshot under lock.
The threshold applies across process restarts. A single transaction or
a long-running handle can exceed it before close. Read-only activity
does not trigger the rewrite. A synchronous paged close can skip a
redundant sync only when the same file and append position were already
synced by the commit. Catalog and community changes use the
regular checkpoint path.

The writer validates replay through the committed frontier before
publishing. With positive retention, it keeps the last commit at or
before the cutoff and all newer versions. The earliest pin on this
handle limits pruning. If the pin lock is busy, the rewrite preserves
all history. With zero retention this full rewrite moves all versions
into the snapshot.
Eligible expired graph transactions that added an edge from a new
source and then dropped that source are removed as a pair. The graph
WAL needed to reconstruct other topology and history remains in the
base. Changefeed entries and retired node identities survive.

Budget for a temporary sibling large enough for the replacement, and
for full fallback latency proportional to database size. The writer
syncs the new file, atomically replaces the old generation and syncs the
parent directory. Check close errors. The existing 2 GiB snapshot chunk
limit still applies. Live data, retained history, graph operations and
the changefeed can grow the database even as the active tail resets.
Use `Vacuum` to request a full rewrite explicitly.

**Compatibility.** Before upgrading writers, upgrade all readers that
share a database. A packed WAL can upgrade the file header to version 3.
Expiring checkpoints use header version 4. Lossless history checkpoints
require version 5, which permits a floor at or before the snapshot LSN.
Older readers reject these headers. Retain a pre-upgrade backup for rollback.
