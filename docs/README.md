# LibraVDB documentation

[Run your first query](getting-started.md) to create a disposable database
and search two vectors from Go. For an end-to-end example that combines
all four query models, start with the [unified query cookbook](unified-query-cookbook.md).
Its recipes share a fixture and build on earlier commits.

## Supported queries

### Combining query models

[Run the incident investigation](queries/combinations.md) to see which
evidence qualified at each commit and why the winner changed.

[Vector + graph](queries/combinations.md#vector-and-graph) · [Vector + SQL](queries/combinations.md#vector-and-sql) ·
[Graph + SQL](queries/combinations.md#graph-and-sql) · [Graph + causality](queries/combinations.md#graph-and-causality) ·
[Graph + temporal](queries/combinations.md#graph-and-temporal) ·
[All five in one statement](unified-query-cookbook.md#rank-historical-evidence-by-causal-lineage)

### Language references

| Reference | Use it to check |
| --- | --- |
| [SQL](queries/sql.md) | DDL, writes, joins, CTEs, windows, full text, JSON, transactions and PostgreSQL compatibility |
| [Graph and Cypher](queries/graph.md) | Patterns, paths, optional matches, WITH, mutations and traversal limits |
| [Vector](queries/vector.md) | Distance operators, score direction, joined candidates and reciprocal rank fusion |
| [Temporal](queries/temporal.md) | Snapshot selection, versions, changes, intervals, event paths, lineage and validity |
| [Combining SQL and Cypher](queries/mixed.md) | Which forms compose, when to enable grouped traversal and how to link graph tables |

For SQL graph clauses start with [Graph SQL](queries/sql.md#graph-sql).
For a statement beginning with MATCH start with [graph entry points](queries/graph.md#query-entry-points).
Check the [client matrix](queries/sql.md#client-compatibility) before porting a query.

## APIs and configuration

- [Go API](api/go.md) covers database and collection lifecycles, sessions,
  transactions, query builders, batches, errors and observability.
- [Committed change feed](api/change-feed.md) explains checkpoints, ordering and pagination.
- [Gemini batch operations](gemini-batch-operations.md) covers Python vector and edge ingestion.
- [Configuration](configuration/configuration.md) covers storage, write admission and index selection.
- [Quantization modes](configuration/quantization-modes.md) compares raw vectors, PQ, SQ and FSQ.

## Architecture

- [Query execution](architecture/overview.md) follows a request from the client to a result.
- [Storage and transactions](architecture/storage.md) explains atomic writes, checkpoints, WAL replay and retained history.

## Benchmarks

These are workload-specific measurements and reproduction instructions.
Check the hardware, fixture and revision before comparing runs.

| Workload | Guide or data |
| --- | --- |
| SQL ingestion | [Regression checks and memory costs](benchmarks/sql-ingestion.md) |
| Graph edge batches | [SQL, Go and C contracts and measurements](benchmarks/graph-edge-batches.md) |
| HNSW and storage | [Construction, durable writes and restart](benchmarks/hnsw-and-wal.md) |
| Semantic HNSW recall | [External fixture and benchmark setup](benchmarks/semantic-scale.md) |
| Change feed | [Raw benchmark output](benchmarks/change-feed.txt) |
| Windows storage and HNSW | [Method and results](benchmarks/windows-performance.md), [cold reads](benchmarks/windows-cold-io.csv), [adaptive reads](benchmarks/windows-adaptive-io.csv) |
