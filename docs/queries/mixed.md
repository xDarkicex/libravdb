# SQL and native Cypher parity

See the [unified query cookbook](../unified-query-cookbook.md) for worked
examples combining SQL, Cypher, vector ranking, and temporal history.

The shapes below use the SQL engine's epoch snapshot, graph record identities,
and grouped traversal operator. Enable them with
`libravdb.WithCypherMultiPathMatch(maxWork)` and a positive work limit.
Basic SQL graph shapes continue to use their existing optimized plans.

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

[Mixed snapshot and write tests](../../libravdb/sql_graph_parity_test.go) change
vectors and edges after the selected snapshot, check the plan and work limit,
and reopen the database after writes. [Reference fixtures](../../libravdb/sql_graph_expression_parity_test.go)
compare nulls, scalar values, optional paths, correlated blocks, and property
mutations with Neo4j 5.26. The [pgwire fixture](../../internal/pgwire/graph_ddl_test.go)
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

## Passing results between languages

- [SQL to MATCH](../unified-query-cookbook.md#retrieve-historical-evidence) uses the final CTE as incoming bindings.
- [MATCH to SQL](../unified-query-cookbook.md#rank-per-seed) projects aliases for the outer query. A correlated CALL can limit each seed separately.
- [UNION and UNION ALL](../unified-query-cookbook.md#merge-candidate-sources) align columns by position and use the first branch’s names.
- [Vector scoring](vector.md#ranking-graph-bindings) ranks each surviving binding.
- [History CTEs](temporal.md#querying-graph-history) materialize their own ranges before the outer query runs.
