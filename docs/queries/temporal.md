# Temporal queries

| Question | Read |
| --- | --- |
| What was committed at a point? | [AS OF](#historical-snapshots) by timestamp or [exact LSN](#exact-lsn-relation-snapshots) |
| Which versions of a record existed? | [VERSIONS OF](#version-ranges) |
| When did a graph result change? | [MATCH history](#querying-graph-history) |
| Could events connect in time order? | [Temporal paths](#time-respecting-paths) |
| Which events declare a dependency? | [Causal lineage](#explicit-causal-lineage) |
| Which facts applied then, given what we knew? | [Bitemporal reads](#bitemporal-graphrag-retrieval) |

The graph examples use [the cookbook setup](../unified-query-cookbook.md#set-up-the-example)
and a positive `WithCypherMultiPathMatch` budget. Bind `$lo` and `$hi` to
retained commit positions in ascending order. Use separate SQL CTEs to
[compare two points](../unified-query-cookbook.md#compare-two-independently-pinned-sql-snapshots).
A mixed point read shares one snapshot across graph and relational stages.

## Historical snapshots

`AS OF TIMESTAMP` evaluates a relation against a retained historical snapshot.
The same snapshot is used for record data, vector values, and graph adjacency
when those sources are combined:

```sql
SELECT d.title,
       d.embedding <-> $query_vector AS distance
FROM documents AS OF TIMESTAMP $snapshot d
WHERE MATCH (d)-[:RELATES]->(target)
ORDER BY distance
LIMIT 10;
```

The timestamp may be a literal or a typed parameter. An `AS OF` source may be
used inside a bounded CTE as shown earlier. Historical queries are subject to
the configured retention window; a valid but expired snapshot returns a
retention-expired error rather than silently returning current data.

`AS OF TIMESTAMP` is not allowed inside an active epoch transaction. Use a
normal database query for historical reads and an epoch transaction for staged
current-state work.

## Exact-LSN relation snapshots

SQL can select a relation at an exact durable commit position with `AS OF LSN`:

```sql
SELECT id, title
FROM documents AS OF LSN $snapshot_lsn
ORDER BY id;
```

The bound may be a decimal LSN literal or a typed integer/text parameter. The
same syntax works with vector operators and graph traversal, so one token
selects a coherent record, vector, and graph snapshot:

```sql
SELECT d.id,
       d.embedding <-> $query_vector AS distance
FROM documents AS OF LSN $snapshot_lsn d
WHERE MATCH (d)-[:RELATES]->(target)
ORDER BY distance
LIMIT 10;
```

An exact-LSN source can also be used inside a bounded CTE. The input limit is
applied to the historical rows before the outer query runs:

```sql
WITH bounded AS (
    SELECT id, title
    FROM documents AS OF LSN $snapshot_lsn
    ORDER BY id
    LIMIT $input_limit
)
SELECT id, title
FROM bounded
ORDER BY id;
```

`AS OF LSN` validates the requested commit against retention and recovery
state. An unknown or future LSN returns an unknown-snapshot error; a previously
valid LSN below the retained history returns the normal retention-expired
error. The syntax is not available inside an active epoch transaction.

## Exact commit LSN tokens

LibraVDB exposes the storage engine's exact durable commit LSN as the snapshot
token. This is the same value used by the native snapshot APIs; there is no
second timestamp- or application-generated token.

| Surface | Access | Result |
| --- | --- | --- |
| Native Go | `db.LatestCommitLSN(ctx)` | `uint64` exact latest commit LSN |
| Native Go snapshot | `db.SnapshotAtLSN(ctx, lsn)` | Pinned `TemporalSnapshot` at that exact commit |
| Native SDKs | `latest_commit_lsn()` / `latestCommitLSN()` | Available in every official SDK; exact numeric type where safe, otherwise the decimal LSN string |
| SQL | `SELECT LIBRAVDB_LATEST_COMMIT_LSN()` | One `BIGINT` value |
| PostgreSQL wire | Startup `ParameterStatus` key `libravdb_latest_commit_lsn` | Exact LSN observed when the connection started |

The dedicated SDK getter is available with the following idiomatic spelling
and exact return representation:

| SDK | Method | Return type |
| --- | --- | --- |
| Python | `latest_commit_lsn()` | `int` |
| Rust | `latest_commit_lsn()` | `u64` |
| TypeScript | `latestCommitLSN()` | `bigint` |
| C++ | `latest_commit_lsn()` | `uint64_t` |
| C# | `LatestCommitLSN()` | `ulong` |
| Dart | `latestCommitLSN()` | decimal `String` |
| Java | `latestCommitLSN()` | `BigInteger` |
| Kotlin Native | `latestCommitLSN()` | `ULong` |
| Lua | `latest_commit_lsn()` | decimal string |
| Perl | `latest_commit_lsn()` | decimal string |
| PHP | `latestCommitLSN()` | decimal `string` |
| R | `latest_commit_lsn()` | decimal character string |
| Ruby | `latest_commit_lsn()` | `Integer` |
| Swift | `latestCommitLSN()` | `UInt64` |
| Odin | `latest_commit_lsn()` | decimal string |

All wrappers call the same `DatabaseLatestCommitLSN` C ABI export. The string
forms preserve values above the signed 64-bit range without rounding.

```go
lsn, err := db.LatestCommitLSN(ctx)
if err != nil {
    return err
}
snapshot, err := db.SnapshotAtLSN(ctx, lsn)
if err != nil {
    return err
}
defer snapshot.Close()
```

The SQL function reads the live latest commit position and is therefore useful
when a long-lived pgwire connection needs to refresh its token:

```sql
SELECT LIBRAVDB_LATEST_COMMIT_LSN() AS snapshot_lsn;
```

The token is an exact commit position, not a wall-clock timestamp. It can be
used with `SnapshotAtLSN` for native historical reads and compared with commit
receipts. Retention still applies: after temporal compaction, an expired LSN
returns the normal retention-expired error.

## Version ranges

Retained versions are exposed through the `VERSIONS OF` virtual relation:

```sql
SELECT id, version, title, version_start, version_end
FROM VERSIONS OF documents
BETWEEN TIMESTAMP $start AND TIMESTAMP $end
ORDER BY version;
```

Version rows include record metadata and version information. The current
version has a SQL NULL `version_end`.

## Traversal across committed snapshots

```sql
MATCH (a {id: 'b'})-[:CITES]->(b)
VERSIONS BETWEEN LSN $lo AND $hi
RETURN b.id AS target ORDER BY target
```

Bind both bounds to retained commit LSNs. This read returns
the lower snapshot and subsequent committed states through the inclusive
upper bound. Each row includes `snapshot_lsn`. An unchanged match can
appear at multiple commits. Ordering and limits apply per snapshot.
The output contains no rows for snapshots without matches.

The reader pins the lower bound and uses the commit index or change feed to find intermediate
commits. The range must fit within available change history. Traversal work
shares one budget across snapshots. A range cannot run inside an existing
transaction or a pinned `QueryAtLSN` call. Use a point read for one snapshot.

See the [pipeline tests and benchmarks](../../libravdb/graph_pipeline_test.go)
and [pgwire tests](../../internal/pgwire/graph_ddl_test.go).

## Querying graph history

Use these read-only clauses after the pattern and before WHERE or RETURN.
Both `BETWEEN LSN $lo AND $hi` and `BETWEEN TIMESTAMP $start AND $end`
accept parameters. Timestamps resolve to the latest retained commit at or
before each bound. PostgreSQL binary timestamps have microsecond precision.
Use LSNs to identify exact commits when timestamps have finer precision.

| Clause | Meaning | Additional columns |
| --- | --- | --- |
| `VERSIONS` | Every matching row at every sampled commit, including the lower bound | `snapshot_lsn` |
| `CHANGES` | Use the lower bound as a baseline. Emit removals followed by additions at each later commit through the upper bound. | `snapshot_lsn`, `change_kind` (`removed` or `added`) |
| `INTERVALS` | One row per uninterrupted period of visibility inside the requested range | `valid_from_lsn` inclusive, `valid_until_lsn` exclusive |

The first interval starts at the lower bound if a match is already visible.
A null end means the match was visible at the upper bound. The actual
creation or deletion may lie outside the observed range. Equal bounds
yield one snapshot, zero changes, and one open interval per matching row.

These clauses compare the **projected query results** at each commit.
Returning an updated property emits a removal and an addition. Omitting
that property can keep the result unchanged. A match leaving a top-K
result is a removal even if the underlying edge still exists. Include
source, destination and relationship identity when you need to distinguish
paths. Duplicate rows retain their multiplicity. When identical copies
decrease in number, the newest observed copies close first.

History CTEs are independent read-only sources. Each supplies its own
bounds and shares the statement work budget. The outer SQL can join,
group, rank or filter the materialized rows. A regular table joined
outside a history block uses the outer read's snapshot. Project historical
values inside MATCH when they must come from the same commit as the edge.
Single-file storage seeks into the sorted commit index at the lower bound.
VERSIONS visits every committed state. For CHANGES and INTERVALS, an
eligible single-pattern query with one named edge kind skips commits that
only changed other edge kinds. Record writes and mixed transactions remain
candidates for evaluation. A traversal filter disables this pruning. Other
storage engines can use the change-feed fallback. Narrow ranges still help
when many commits affect the pattern.

## Time-respecting paths

Use `temporal_paths('events', $origin [, max_hops])` to traverse an event
CTE. The first argument names a relation in the same WITH clause. Each row
supplies text IDs `src` and `dst` and an `event_time`. If the column is
absent, `snapshot_lsn` supplies commit order. Use one clock throughout the
input. Supported clocks are integer ticks, RFC3339 timestamps, or typed
timestamps. Each hop must occur strictly later than the previous hop.

```sql
WITH events AS (
  MATCH (a)-[:CITES]->(b)
  CHANGES BETWEEN LSN $lo AND $hi
  RETURN a.id AS src, b.id AS dst
)
SELECT target, hops, path_ids, path_times
FROM temporal_paths('events', $origin) p
ORDER BY hops, target
```

For a source with `change_kind`, removed rows are skipped. The lower
snapshot is the baseline for CHANGES, so preexisting edges do not count
as new events. VERSIONS instead treats every observation as an event.
For application event time, project it explicitly. A late write can
appear earlier in application time than a record committed before it.

The output includes the final event's columns plus `origin`, `target`,
`hops`, `path_ids` and `path_times`. The ID list includes the origin. The
time list has one entry per hop. The traversal returns all nonempty walk
prefixes and preserves distinct histories to the same destination. A
vertex can recur at a later time. Without a hop limit the input size
bounds depth. Branching can still produce exponentially many results.
Enable `WithCypherMultiPathMatch(maxWork)` and use a hop limit when
appropriate. The engine charges input rows and path construction against
the work budget. An outer LIMIT is applied after traversal.

## Explicit causal lineage

Use `causal_lineage('events', $cause [, max_hops])` for downstream links
declared by the application. Each event needs a unique nonempty text
`event_id`, a text `cause_id` (null or empty for roots), and optionally
`provenance`. Each event has at most one declared parent in this model.
The starting cause can be outside the input. A reachable cycle or a
duplicate event ID produces an error. The same traversal budget applies.

```sql
WITH events AS (
  SELECT event_id, cause_id, provenance
  FROM signals AS OF LSN $known
)
SELECT target, hops, path_ids, path_provenance
FROM causal_lineage('events', $cause) l
ORDER BY hops, target
```

The result carries the terminal event's columns. The provenance list
contains one entry per child on the path, starting with the first effect.
Cause IDs determine propagation even for out-of-order ingestion. This
retrieves declared dependencies. It does not infer causal effects from
correlations or commit order.

## Bitemporal GraphRAG retrieval

A fact can be valid at a business time and only recorded or corrected
later. Use `AS OF LSN` for what the database knew and
`valid_at('facts', $at)` for which application-defined facts applied.
The CTE must project `valid_from` and can project `valid_until`. The lower
bound is inclusive. The upper bound is exclusive, with null or absent
meaning open-ended. Use the same clock format for bounds and the point.
Invalid intervals and mixed clock formats produce errors.

```sql
WITH facts AS (
  SELECT doc_id, valid_from, valid_until
  FROM policies AS OF LSN $known
), seeds AS (
  SELECT doc_id FROM valid_at('facts', $at) f
), evidence AS (
  MATCH (a {id:seeds.doc_id})-[:CITES]->(b)
  RETURN a.id AS seed, b.id AS target, b.kind AS provenance,
         b.vec AS embedding
)
SELECT seed, target, provenance, embedding <=> $q AS distance
FROM evidence ORDER BY distance, target LIMIT 1
```

The policy, graph traversal, properties, and vector values use the same
retained database snapshot. The application validity check here applies
to policies only. If edges or documents have their own effective times,
include those checks in the query too. Hold `$at` fixed and vary `$known`
to audit how a correction changed the evidence. The query returns evidence
for a caller to use in generation.

See the [temporal relation tests](../../libravdb/temporal_relation_test.go)
and [history index comparison](../../libravdb/graph_history_index_test.go).
The latter compares the indexed and feed paths on the same database with
32 unrelated edge commits and two relevant commits. Run it with
`go test ./libravdb -run '^TestGraphHistoryIndexParity$' -bench '^BenchmarkGraphHistoryIndex$' -benchmem`.

## Event and graph analytics

Each function takes the name of an earlier CTE as its first argument. The
linked examples show the required columns and ordering for each input.

| Function | Result |
| --- | --- |
| [`temporal_stats`](../unified-query-cookbook.md#when-did-the-entity-match-a-semantic-threshold) | State durations up to a supplied horizon |
| [`event_pattern`](../unified-query-cookbook.md#detect-a-receive-send-and-close-sequence) | Ordered events within a time window |
| [`temporal_routes`](../unified-query-cookbook.md#compare-earliest-arrival-with-minimum-duration) | Routes by arrival time or duration |
| [`impact_at`](../unified-query-cookbook.md#measure-downstream-changes-with-provenance) | Before and after values and their difference |
| [`graph_reach`](../unified-query-cookbook.md#remove-one-dependency-for-a-single-reachability-query) | Reachable vertices with an optional excluded edge |
| [`graph_metrics`](../unified-query-cookbook.md#compare-historical-graph-structure) | Per-snapshot graph measures |
