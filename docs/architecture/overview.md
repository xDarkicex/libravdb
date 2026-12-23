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
Use `Vacuum` for a full rewrite.

**Compatibility.** Before upgrading writers, upgrade all readers that
share a database. A packed WAL can upgrade the file header to version 3.
Older readers reject that header. Retain a pre-upgrade backup for rollback.
