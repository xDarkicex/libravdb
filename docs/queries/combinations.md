# Combining query models

An operations team wants the closest supporting note for an incident.
A vector match alone can return a note from another team or an unrelated
alert. The examples below isolate each condition before the
[cookbook combines all five in one statement](../unified-query-cookbook.md#rank-historical-evidence-by-causal-lineage).

| Combination | Input and result |
| --- | --- |
| [Vector + graph](#vector-and-graph) | Score the destination of each matching edge. |
| [Vector + SQL](#vector-and-sql) | Filter records by team and rank their embeddings. |
| [Graph + SQL](#graph-and-sql) | Project graph bindings into a CTE and group them in SQL. |
| [Graph + causality](#graph-and-causality) | Join graph neighbors to declared descendants by note ID. |
| [Graph + temporal](#graph-and-temporal) | Compare projected neighbors across commits. |

For the grammar and limits of passing rows between SQL and MATCH, see
[SQL and Cypher composition](mixed.md).

## Incident fixture

Use a **fresh database** with `libravdb.WithCypherMultiPathMatch(100000)`.
Run each setup statement separately with `db.Query(ctx, sql)`, stripping
the semicolon. Use `db.QueryWithParams(ctx, sql, params)` for the reads.
Bind `q` to `[]float32{0, 1}` in `libravdb.QueryParams`. The Go map keys omit
the dollar sign.

```sql
CREATE GRAPH TABLE notes (id TEXT PRIMARY KEY, team TEXT, vec VECTOR(2));
CREATE EDGE TYPE SUPPORTS;
INSERT INTO notes (id, team, vec) VALUES
  ('log','ops','[1,0]'), ('trace','ops','[1,1]'),
  ('fix','ops','[0,1]'), ('memo','sales','[0,1]'), ('aside','ops','[0,1]');
CREATE TABLE alerts (
  id TEXT PRIMARY KEY, event_id TEXT, cause_id TEXT, provenance TEXT, note_id TEXT
);
INSERT INTO alerts (id, event_id, cause_id, provenance, note_id) VALUES
  ('1','a','root','monitor','log'),
  ('2','b','a','sensor','trace'),
  ('3','c','b','review','fix'),
  ('4','d','a','import','memo'), ('5','x','other','draft','aside');
INSERT INTO GRAPH_EDGES VALUES ('log','SUPPORTS','trace'), ('log','SUPPORTS','memo'), ('log','SUPPORTS','aside');
```

Save the result of `db.LatestCommitLSN(ctx)` as **`before`**. Check the
returned error. The fix already exists, but the log does not yet link to it.
Commit the new edge separately.

```sql
INSERT INTO GRAPH_EDGES VALUES ('log','SUPPORTS','fix')
```

Save `db.LatestCommitLSN(ctx)` again as **`after`**. Keep both values as
`uint64` parameters. Run the following reads after this second checkpoint.

## Vector and graph

Which notes does the log support, ordered by similarity? The pattern
generates the candidates. `<->` computes squared L2 distance for each
destination. The note ID breaks distance ties.

```sql
MATCH (s {id:'log'})-[:SUPPORTS]->(n)
RETURN n.id AS note, n.vec <-> $q AS dist ORDER BY dist, note
```

Expected order is `aside 0`, `fix 0`, `memo 0`, `trace 1`. Three notes
match the vector exactly. In a longer pattern, several paths may reach
one note. Each binding can occupy a rank.

## Vector and SQL

Which operations notes are closest regardless of connectivity?

```sql
SELECT id, vec <-> $q AS dist FROM notes WHERE team = 'ops'
ORDER BY dist, id
```

Expected order is `aside 0`, `fix 0`, `trace 1`, `log 2`. The team filter
removes `memo`. The source record `log` itself qualifies here.

## Graph and SQL

How many links point to each team? The MATCH projection names the column
that the outer SQL aggregate consumes.

```sql
WITH links AS (
  MATCH (s {id:'log'})-[:SUPPORTS]->(n)
  RETURN n.team AS team
)
SELECT team, COUNT(*) AS links FROM links GROUP BY team ORDER BY team
```

Expect `ops 3` and `sales 1`. COUNT counts matching rows, including repeated
destinations when distinct paths lead to the same record.

## Graph and causality

Which neighbors are associated with descendants of alert `a`?
`SUPPORTS` links notes. Separately, `cause_id` names a parent alert.
`causal_lineage` carries the child’s `note_id` through the traversal,
so SQL can join these two kinds of evidence.

```sql
WITH events AS (
  SELECT event_id, cause_id, provenance, note_id FROM alerts
), effects AS (
  SELECT target, note_id, hops, path_provenance FROM causal_lineage('events','a') l
), links AS (
  MATCH (s {id:'log'})-[:SUPPORTS]->(n)
  RETURN n.id AS note
)
SELECT e.target AS event, g.note AS note, e.hops AS depth, e.path_provenance AS evidence
FROM effects e JOIN links g ON e.note_id = g.note ORDER BY depth, event
```

| Event | Note | Depth | Evidence |
| --- | --- | ---: | --- |
| b | trace | 1 | sensor |
| d | memo | 1 | import |
| c | fix | 2 | sensor → review |

`aside` belongs to a different chain. `memo` remains because this query
accepts every team. The evidence records declared dependencies. It cannot
establish causation from the order in which records arrived. See
[lineage input rules](temporal.md#explicit-causal-lineage).

## Graph and temporal

Which notes became reachable between the two commits? Bind `$before` and
`$after` to the saved positions.

```sql
MATCH (s {id:'log'})-[:SUPPORTS]->(n)
CHANGES BETWEEN LSN $before AND $after
RETURN n.id AS note
```

Expect one row with `note = fix`, `change_kind = added` and
`snapshot_lsn = $after`. The lower snapshot supplies the baseline.
CHANGES compares the projected rows, so adding a link to an existing
note can produce a result even when its vector never changed. Both
bounds and the intervening history must still be available.

Continue with [the combined query](../unified-query-cookbook.md#rank-historical-evidence-by-causal-lineage)
using this same database.
