# SQL and native Cypher parity

See the [unified query cookbook](unified-query-cookbook.md) for worked
examples combining SQL, Cypher, vector ranking, and temporal history.

The shapes below use the SQL engine's epoch snapshot, graph record identities,
and grouped traversal operator. Enable them with
`libravdb.WithCypherMultiPathMatch(maxWork)` and a positive work limit.
Basic SQL graph shapes continue to use their existing optimized plans.
The published lexer v0.1.17 covers Stage 4 and Stage 5. The `lexer_ref`
workflow input remains available for verifying a paired pre-release lexer
revision before updating the published dependency.

| Workload | SQL | Native Cypher | Behavior and limits |
| --- | --- | --- | --- |
| Graph-to-row projection | `GRAPH_TABLE(g MATCH ...)`; `JOIN MATCH` | Grouped `MATCH ... RETURN` | Grouped, quantified, and named paths use the same traversal rules. An SQL relation alias in a graph pattern binds the source row's node identity. The named `GRAPH_TABLE` source sets the collection. |
| Optional traversal | `FROM ... OPTIONAL MATCH` | `OPTIONAL MATCH` chains and grouped clauses | An unmatched clause extends only its new bindings with nulls. Qualified SQL projection preserves a missing alias even when another binding has a column with the same name. Mixed SQL sorts by projected columns, with nulls last ascending and first descending. |
| Quantified and shortest paths | `GRAPH_TABLE` or `JOIN MATCH` with a quantified or named path | Named and quantified paths, `shortestPath()` | Relationship uniqueness applies within a clause, including reverse traversal. The existing shortest-path restrictions apply. |
| Point-in-time reads | Relations and CTEs with `AS OF LSN` or `AS OF TIMESTAMP` | `MATCH ... AS OF LSN` or `AS OF TIMESTAMP`; `QueryAtLSN` | One resolved LSN covers graph edges and properties, rows, and vectors. Conflicting snapshots return `22023`. An older record incarnation without a retained node identity returns `55000`. Edge visibility follows the committed graph history. |
| Temporal ranges | SQL `VERSIONS OF` for supported relational reads | `VERSIONS`, `CHANGES`, or `INTERVALS` with LSN or timestamp bounds | Use a standalone MATCH or a history CTE. Each range evaluates committed snapshots in order. Graph names and labels use the current catalog. |
| Similarity and distance | `SIMILARITY`, `VECTOR_DISTANCE`, `ARRAY_COSINE_SIMILARITY` | Same functions in grouped predicates and projections | Mixed scalar scoring uses the SQL distance kernels. A known first-operand collection supplies its metric. Unowned vectors use cosine. SQL ANN plans remain available on their existing entry points. Mixed/native traversal has no ANN seed lowering. |
| Relational and native pipelines | SQL CTE followed by native `MATCH`, or a `MATCH` body inside a CTE; `SELECT` over a graph source | `WITH`, aggregation, ordering, paging, `DISTINCT`, `UNWIND` | The final CTE in a chain can feed qualified columns such as `recent.pk` directly into the graph pipeline. A native `WITH` replaces scope with its output aliases. Project an aggregate with an alias before composing its output into a list or map. |
| Correlated graph blocks | `EXISTS { MATCH ... }`, `COUNT { MATCH ... }`, `FROM/JOIN CALL { ... } alias` | `EXISTS`, `COUNT`, and `CALL`; `UNION [ALL]` within a block | Read-only graph blocks reuse the incoming bindings, snapshot, and work counter. `CALL` exports the returned columns. Mutating blocks, general procedure invocation, and arbitrary SQL in a graph block fail at parsing or binding. |
| Nulls and collection values | SQL null predicates and expressions in mixed reads | Three-valued boolean logic, `CASE`, `coalesce`, list membership, list/map operations, path/list functions | Native `IN` takes a list. Use `key IN keys(map)` to test map keys. Native string predicates include `STARTS WITH`, `ENDS WITH`, `CONTAINS`, and whole-string `=~` using Go's RE2 syntax. |
| Writes | Existing SQL record and edge mutations, graph `MERGE` | Grouped `MERGE` with `ON CREATE` and `ON MATCH`; terminal `CREATE`, property `REMOVE`, `SET`, map replacement/merge, and `DELETE` | A read prefix can include `WITH` or `UNWIND`. One savepoint covers staged changes. Conflicts return `40001`. The terminal sequence is `CREATE`, then property changes, then deletion. Explicit AS OF on a mutation, reads after a mutation, label removal, and `EXPLAIN ANALYZE` of writes fail closed. |
| Cross-collection and sharded writes | Shared SQL graph namespace | Grouped writes on bindings in the same graph namespace, including sharded collections | Each mutation uses its record or relationship's owner. One epoch commits all owners. An edge between separate graph namespaces is unsupported. |
| Plans and bounds | `EXPLAIN [ANALYZE]` on a mixed read | Same mixed plan for a CTE feeding MATCH; grouped traversal plans for native-only reads | Mixed plans report the statement snapshot and graph stages. Analysis includes actual rows and graph work. Snapshot resolution, traversal, and stage buffers share the statement lifetime. Budget exhaustion returns `54000`. Buffers are in memory, ordering is heuristic, and cross-statement grouped read caching remains limited to parameterless plans. |

## Mixed query fixtures

The test suite covers a point snapshot shared by relational filtering, vector
distance, and a two-hop graph traversal.

```sql
WITH recent AS (
  SELECT pk, vec FROM docs AS OF LSN $lsn WHERE tenant = $t
)
MATCH (n {id: recent.pk})-[:LINK*1..2]->(m)
WHERE vector_distance(m.vec, recent.vec) < 0.3
RETURN recent.pk, m.id
ORDER BY m.id
LIMIT 50
```

A relational record can also supply the anchor and predicate values inside a
correlated graph block.

```sql
SELECT d.pk
FROM docs d AS OF TIMESTAMP $ts
WHERE EXISTS {
  MATCH (d)-[:LINK*1..2]->(x)
  WHERE x.tenant = d.tenant AND x.kind = 'invoice'
}
```

[Mixed snapshot and write tests](../libravdb/sql_graph_parity_test.go) change
vectors and edges after the selected snapshot, check the plan and work limit,
and reopen the database after writes. [Reference fixtures](../libravdb/sql_graph_expression_parity_test.go)
compare nulls, scalar values, optional paths, correlated blocks, and property
mutations with Neo4j 5.26. The [pgwire fixture](../internal/pgwire/graph_ddl_test.go)
executes both mixed statements with positional parameters. The reference test uses a synthetic database given
by `LIBRAVDB_NEO4J_HTTP`.

## Linking rows across graph tables

SQL graph tables share a graph. Each endpoint identifies a row by table and
record ID, so both rows below can have the same ID. This single-path MATCH
works with the default configuration. Execute each statement separately.

```sql
CREATE GRAPH TABLE IF NOT EXISTS pcf_runs (id TEXT PRIMARY KEY, name TEXT);
CREATE GRAPH TABLE IF NOT EXISTS pcf_documents (id TEXT PRIMARY KEY, title TEXT);
CREATE EDGE TYPE IF NOT EXISTS PCF_CONTAINS;

INSERT INTO pcf_runs (id, name) VALUES ('1', 'Import');
INSERT INTO pcf_documents (id, title) VALUES ('1', 'Report');

INSERT INTO GRAPH_EDGES (source_table, source, type, target_table, target, properties)
VALUES ('pcf_runs', '1', 'PCF_CONTAINS', 'pcf_documents', '1', $props);

MATCH (r:pcf_runs)-[e:PCF_CONTAINS]->(d:pcf_documents)
RETURN r.name AS run_name, d.title AS title, e.page AS page;
```

Bind `$props` to a JSON object such as `{"page": 3}` or its JSON text.
Table names can also be bound parameters. Supply both table columns or omit
both. Bare IDs must each identify exactly one graph row across the database.
An existing SQL graph table name used as a vertex label restricts the vertex
to that table. Private graphs in separate namespaces cannot be connected.

`IF NOT EXISTS` also works on ordinary `CREATE TABLE`. Repeating a guarded
declaration leaves the existing schema, records and edge direction intact.

## Ranking graph bindings

Qualify the vector with its binding and give repeated column names distinct
aliases. The same destination can appear once for each matching path. Filters
apply before ranking and an unmatched optional destination has a null score.
This single-path example works with the default configuration.

```sql
SELECT d.id AS seed, m.id AS target, VECTOR_DISTANCE(m.vec, $q) AS dist
FROM docs d JOIN MATCH (d)-[:STAGE5_LINK]->(m)
WHERE d.pk = 'a' AND m.tenant = 'local'
ORDER BY dist LIMIT 1
```

Joined rows support squared L2 distance (`<->`), negative inner product
(`<#>`) and cosine distance (`<=>`). Scoring evaluates the bound rows
exactly. Standalone ANN queries retain their indexed plans.

Enable `WithCypherMultiPathMatch(maxWork)` for the following pipeline.
The last CTE supplies the incoming bindings. Earlier CTEs feed later stages.
The snapshot and work budget cover the entire mixed statement.

```sql
WITH eligible AS (
  SELECT pk, vec FROM docs AS OF LSN $before WHERE tenant = 'local'
), ranked AS (
  SELECT pk, vec <=> $q AS dist FROM eligible ORDER BY dist, pk LIMIT 1
)
MATCH (d {id: ranked.pk})-[:STAGE5_LINK]->(m)
RETURN m.id AS target, m.vec <=> $q AS dist ORDER BY dist, target
```

To feed graph results back into SQL, use a SELECT over a CALL block.
Mixed UNION and UNION ALL combine SQL SELECT branches by position using
the first branch's column names. Place ordering and paging at the end.

```sql
SELECT r.target AS value
FROM CALL { MATCH (a {id:'a'})-[:STAGE5_LINK]->(b) RETURN b.id AS target } r
UNION ALL
SELECT pk AS other FROM docs WHERE pk='b'
ORDER BY value
```

A relational query can compare two snapshots independently. This example
returns records present in both snapshots whose vectors changed.

```sql
WITH past AS (SELECT pk, vec FROM docs AS OF LSN $before),
     present AS (SELECT pk, vec FROM docs AS OF LSN $after)
SELECT p.pk AS value, p.vec <-> n.vec AS drift
FROM past p JOIN present n ON p.pk = n.pk
WHERE p.vec <-> n.vec > 0 ORDER BY drift DESC
```

## Graph CTEs and correlated top-K

Enable `WithCypherMultiPathMatch(maxWork)` for the examples below. A
read-only MATCH block can supply a named SQL relation. Give expressions
and duplicate property names distinct aliases. A qualified reference to
the immediately preceding CTE runs the block once per input row, so its
ordering and limit apply separately to each seed.

```sql
WITH seeds AS (
  SELECT pk, vec FROM docs WHERE tenant = 'local'
), nearest AS (
  MATCH (a {id: seeds.pk})-[:STAGE5_LINK]->(b)
  RETURN seeds.pk AS seed, b.id AS target, b.vec <=> seeds.vec AS dist
  ORDER BY dist, target LIMIT 1
)
SELECT seed, target FROM nearest ORDER BY seed
```

A seed without a matching neighbor produces no row. To retain all paths
and assign a rank in SQL, use a window over the exported columns.

```sql
WITH paths AS (
  MATCH (a)-[:STAGE5_LINK]->(b)
  RETURN a.id AS seed, b.id AS target
)
SELECT seed, target,
       ROW_NUMBER() OVER (PARTITION BY seed ORDER BY target) AS rn
FROM paths ORDER BY seed, target
```

The same CTE supports `SELECT seed, COUNT(*) AS cnt FROM paths GROUP BY seed`.

## Hybrid ranking over graph results

Use RRF in the SQL projection over graph bindings. Each signal contributes
`1 / (60 + rank)` starting at rank one. Distances rank ascending, similarity
and numeric columns rank descending, and a zero lexical match contributes
nothing. Null signals are skipped. Each path participates independently.

```sql
WITH paths AS (
  MATCH (a)-[:STAGE5_LINK]->(b)
  RETURN a.id AS seed, b.id AS target, b.vec AS vec, b.kind AS kind
)
SELECT target, RRF(VECTOR_DISTANCE(vec, $q), FTS_RANK(kind, 'invoice')) AS score
FROM paths ORDER BY score DESC, target
```

To include graph structure as a third signal, count incoming paths and
join those counts back to the candidate rows. The query keeps each path
as a separate candidate and gives a higher count a better rank.

```sql
WITH paths AS (
  MATCH (a)-[:STAGE5_LINK]->(b)
  RETURN a.id AS seed, b.id AS target, b.vec AS vec, b.kind AS kind
), counts AS (
  SELECT target, COUNT(*) AS links FROM paths GROUP BY target
)
SELECT p.target AS target,
       RRF(p.vec <=> $q, FTS_RANK(p.kind, 'invoice'), c.links) AS score
FROM paths p JOIN counts c ON p.target = c.target
ORDER BY score DESC, target
```

## Traversal across committed snapshots

```sql
MATCH (a {id: 'b'})-[:STAGE5_LINK]->(b)
VERSIONS BETWEEN LSN $lo AND $hi
RETURN b.id AS target ORDER BY target
```

Bind both bounds to retained commit LSNs. This read returns
the lower snapshot and subsequent committed states through the inclusive
upper bound. Each row includes `snapshot_lsn`. An unchanged match can
appear at multiple commits. Ordering and limits apply per snapshot.
The output contains no rows for snapshots without matches.

The reader pins the lower bound and uses the change feed to find intermediate
commits. The range must fit within available change history. Traversal work
shares one budget across snapshots. A range cannot run inside an existing
transaction or a pinned `QueryAtLSN` call. Use a point read for one snapshot.

See the [pipeline tests and benchmarks](../libravdb/graph_pipeline_test.go)
and [pgwire tests](../internal/pgwire/graph_ddl_test.go).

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

### Trace a sequence that never formed a simultaneous path

This query finds an observed addition from A to B followed at a later
commit by an addition from B to C. It still finds the sequence if A to B
was removed before B to C appeared. Strict ordering excludes two links
written in the same commit. Use an edge type that records the domain
relationship you care about, such as a reply or an explicit dependency.

```sql
WITH events AS (
  MATCH (a)-[:STAGE5_LINK]->(b)
  CHANGES BETWEEN LSN $lo AND $hi
  RETURN a.id AS src, b.id AS dst
)
SELECT e.src AS origin, e.dst AS via, f.dst AS destination,
       e.snapshot_lsn AS sent, f.snapshot_lsn AS received
FROM events e JOIN events f ON e.dst = f.src
WHERE e.change_kind = 'added' AND f.change_kind = 'added'
  AND e.snapshot_lsn < f.snapshot_lsn
```

Commit order establishes database observation order. It cannot establish
real-world event order or prove causation. For delayed ingestion, return
and compare application event times or explicit cause IDs. To require
simultaneous connectivity, put the entire path inside one MATCH.

### Find links that appeared and remained visible

```sql
WITH periods AS (
  MATCH (a)-[:STAGE5_LINK]->(b)
  INTERVALS BETWEEN LSN $lo AND $hi
  RETURN a.id AS src, b.id AS dst
)
SELECT src, dst, valid_from_lsn FROM periods
WHERE valid_until_lsn IS NULL AND valid_from_lsn > $lo
```

### Detect semantic drift among connected records

The window compares each target's vector with its previous observation.
This example assumes one binding per target per snapshot. For repeated
paths, include path identity in the partition or deduplicate first.
A gap in visibility makes LAG compare across the gap.

```sql
WITH history AS (
  MATCH (a {id:'a'})-[:STAGE5_LINK]->(b)
  VERSIONS BETWEEN LSN $lo AND $hi
  RETURN b.id AS target, b.vec AS vec
), shifts AS (
  SELECT target, snapshot_lsn, vec,
         LAG(vec) OVER (PARTITION BY target ORDER BY snapshot_lsn) AS prior_vec
  FROM history
)
SELECT target, snapshot_lsn, vec <-> prior_vec AS drift
FROM shifts WHERE vec <-> prior_vec > 0 ORDER BY drift DESC
```

The [history tests](../libravdb/graph_history_test.go) also cover multiple
history CTEs, changed vector projections, and filtered intermediate nodes.

### Follow a historical event into the current graph

Find the destinations of links added at a particular commit, then inspect
their outgoing dependencies in the outer query's current snapshot. This
can answer which records are downstream today of a change made earlier.

```sql
WITH events AS (
  MATCH (a)-[:STAGE5_LINK]->(b)
  CHANGES BETWEEN LSN $lo AND $hi
  RETURN a.id AS src, b.id AS dst
), recent AS (
  SELECT dst FROM events WHERE change_kind = 'added' AND snapshot_lsn = $hi
)
MATCH (a {id: recent.dst})-[:STAGE5_LINK]->(b)
RETURN recent.dst AS affected, b.id AS downstream
```

This query joins on application IDs. If those IDs can be reused, include a
stable application incarnation key to distinguish a replacement record.

## Time-respecting paths

Use `temporal_paths('events', $origin [, max_hops])` to traverse an event
CTE. The first argument names a relation in the same WITH clause. Each row
supplies text IDs `src` and `dst` and an `event_time`. If the column is
absent, `snapshot_lsn` supplies commit order. Use one clock throughout the
input. Supported clocks are integer ticks, RFC3339 timestamps, or typed
timestamps. Each hop must occur strictly later than the previous hop.

```sql
WITH events AS (
  MATCH (a)-[:STAGE5_LINK]->(b)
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
  MATCH (a {id:seeds.doc_id})-[:STAGE5_LINK]->(b)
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

See the [temporal relation tests](../libravdb/temporal_relation_test.go)
and [history index comparison](../libravdb/graph_history_index_test.go).
The latter compares the indexed and feed paths on the same database with
32 unrelated edge commits and two relevant commits. Run it with
`go test ./libravdb -run '^TestGraphHistoryIndexParity$' -bench '^BenchmarkGraphHistoryIndex$' -benchmem`.

## Compact histories, multiple causes and temporal aggregates

Enable `WithCypherMultiPathMatch(maxWork)` for these query-local relations.
Their first argument names a CTE. Removed rows with `change_kind = 'removed'`
do not participate. Use an explicit ORDER BY when order matters.

### Return one history or a compact tree

```sql
WITH events AS (SELECT event_id, cause_id, provenance FROM signals)
SELECT target, path_ids, path_provenance
FROM causal_lineage('events', 'e0') l WHERE target = 'e42'
```

A simple unqualified target equality with a string literal can reconstruct
only that target's path. Validation, depth limits and work charges are the
same as for expanded lineage. Asking for every expanded path in a chain
still produces quadratic output.

```sql
WITH events AS (SELECT event_id, cause_id, provenance FROM signals)
SELECT origin, node_index, parent_index, target, hops, provenance
FROM causal_compact('events', 'e0') c ORDER BY node_index
```

`causal_compact` accepts the same optional positive hop cap and unique
event IDs as `causal_lineage`. Index zero denotes the implicit origin.
Each child has a positive index greater than its parent's. To rebuild a
path, follow parent indices to zero, reverse the child IDs and prepend the
origin. Reverse the child provenance values without adding an origin value.
Indices belong to one execution. Retain the complete compact result if
later reconstruction is needed. A WHERE or LIMIT on the compact rows can
omit a referenced parent. Compact traversal charges one unit per emitted
node in addition to input validation and upstream cycle checks.

### Count declared dependencies with multiple parents

```sql
WITH links AS (SELECT cause_id, event_id FROM dependencies)
SELECT target, min_hops, max_hops, path_count
FROM causal_dag('links', 'e0') d ORDER BY target
```

Each distinct text pair declares a directed dependency. Null or empty cause
IDs declare roots and contribute no edge. Repeated nonempty pairs are an
error. A child may have several different parents. The result includes
`origin` and one row per reachable descendant. A diamond produces two
paths to its shared descendant. Any cycle reachable from the origin is an
error, even if the cycle excludes the origin. Incoming edges from outside
the reachable subgraph contribute nothing. The work budget charges input
rows and both discovery and topological processing of reachable edges.
These are declared dependencies. They cannot establish intervention effects.

### Count strictly increasing temporal walks

```sql
WITH events AS (SELECT src, dst, event_time FROM signals)
SELECT target, walk_count FROM temporal_counts('events', 'a') t
ORDER BY target
```

Use any one of the following sources with the same events CTE.

| Source | Result |
|---|---|
| `temporal_counts('events','a')` | One row per target with the number of nonempty walks |
| `temporal_reach('events','a')` | One target per reachable vertex, including a return to the origin |
| `temporal_hop_counts('events','a',4)` | One row per nonzero target and hops combination, with walk_count for that exact length up to four |

The event columns are nonempty text `src` and `dst`, plus `event_time`
or, if absent, `snapshot_lsn`. The time axis follows `temporal_paths`.
Each row represents an event, so parallel events contribute separately.
A vertex can recur later. Equal timestamps form one batch. Each edge
extends earlier walks and an edge from the origin starts a new walk.
Only after the batch ends do these increments become available.
Consequently an A to B event and a B to C event at the same time cannot
form a two-hop walk. Reachability uses Boolean presence and cannot overflow.
Counts and DAG path counts report an error on signed BIGINT overflow.

These explicit aggregates read only endpoints, times and removal markers.
They do not evaluate embeddings, vector drift or per-path payloads.
Use `temporal_paths` for those semantics. Work charges cover input rows,
events processed, and, for bounded counts, each active hop coefficient
extended. An outer LIMIT does not truncate validation or counting.

### Automatic reductions for temporal SQL

The virtual SELECT planner can evaluate the following queries without
materializing a separate history for every walk. Use any one of these
SELECT statements with the events CTE.

```sql
WITH events AS (SELECT src, dst, event_time FROM signals)
SELECT COUNT(*) AS total FROM temporal_paths('events', 'a') p
```

```sql
SELECT DISTINCT target FROM temporal_paths('events', 'a') p

SELECT target, COUNT(*) AS total
FROM temporal_paths('events', 'a') p GROUP BY target

SELECT target, hops, COUNT(target) AS total
FROM temporal_paths('events', 'a', 4) p GROUP BY target, hops
```

Eligible projections use the generated columns `target` and `hops` or
`COUNT(*)`, `COUNT(target)` and `COUNT(hops)`. The planner accepts
direct grouping keys and top-level DISTINCT. Filters, joins, HAVING,
window aggregates, path payloads and embedded vectors use ordinary
evaluation. Simple counts and groups over `causal_lineage` can also
avoid constructing provenance arrays. A single-parent lineage already
has a unique row per descendant.

At each hop the executor can combine walks ending at the same vertex
and exact tick. They have identical possible continuations. It adds
their multiplicities and retains their first traversal position.
The original work budget still applies to every represented walk.
For endpoint-only analytics where the budget should instead measure
aggregate operations, use the explicit temporal aggregate sources above.

### Distinct counts

```sql
WITH events AS (SELECT src, dst, event_time FROM signals)
SELECT hops, COUNT(*) AS walks, COUNT(DISTINCT p.target) AS destinations
FROM temporal_paths('events', 'a', 4) p
GROUP BY hops ORDER BY hops
```

COUNT(DISTINCT column) counts each non-null value once per group and
returns zero on empty ungrouped input. A column may be qualified by its
table alias. Give each count a different output alias when selecting
several together. DISTINCT over a star, a tuple, a computed expression
or a window is outside this syntax.

For eligible temporal walks, counting distinct targets retains one
representative per target. Counting distinct hop lengths, or grouping by
hop length, retains the endpoint and depth together. Ordinary counts in
the same query still use the multiplicities of the represented walks.
For example, two parallel events from A to B contribute two walks and
one destination. A later walk back to A counts A as a destination too.
