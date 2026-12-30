# Unified query cookbook

Which invoice is closest to a question **and** reachable from an allowed
document? Which route carried information even though its links never
existed together? Would a policy correction have changed the evidence
retrieved for a past decision?

The [incident investigation](#rank-historical-evidence-by-causal-lineage) uses a separate fixture.
The remaining recipes use one small database. Each section builds on the previous
one. Run the statements in order, or use the checkpoints to revisit
earlier states.

| Question | Combine |
| --- | --- |
| [Which evidence qualified at a past commit?](#rank-historical-evidence-by-causal-lineage) | SQL, vector ranking, graph traversal, causal lineage and snapshots, with a separate fixture |
| [Which neighbors are eligible?](#rank-eligible-neighbors) | SQL filters, graph bindings, vector distance, optional matches |
| [How do I get the best result for each seed?](#rank-per-seed) | Correlated CALL, native MATCH in a CTE, window functions |
| [How do I spot-check local documents?](#sample-documents) | Tenant filters, random sampling, bound limits |
| [How do I combine keyword and vector search?](#search-documents-with-bm25) | Persistent BM25, prefix search, tenant filters, reciprocal rank fusion |
| [Which results have several kinds of support?](#combine-ranking-signals) | Graph counts, lexical relevance, vector distance, reciprocal rank fusion |
| [How do I merge two candidate sources?](#merge-candidate-sources) | Graph blocks, relational results, UNION |
| [What evidence was available then?](#retrieve-historical-evidence) | Historical SQL, vector-ranked seeds, Cypher expansion, reranking |
| [What changed and how long did it last?](#inspect-graph-history) | Snapshots, changes, intervals, aggregation |
| [Could information have traveled this route?](#trace-events-in-time-order) | Historical edges, strict time ordering, downstream traversal |
| [Which embeddings moved?](#measure-semantic-drift) | Two snapshots, graph history, LAG, squared L2 |
| [What explicitly caused this event?](#follow-declared-causes) | Event IDs, dependencies, provenance, late arrivals |
| [Would a later correction change an earlier answer?](#audit-a-bitemporal-decision) | Application validity, database knowledge time, GraphRAG |
| [What sequence occurred within the window?](#analyze-a-sequence-of-events) | State summaries, event patterns, routes, semantic drift and impact |
| [What if an edge were missing?](#explore-hypothetical-and-historical-graphs) | Directed reachability, components, historical PageRank |
| [When did vectors leave a neighborhood?](#search-an-index-of-historical-vectors) | Version trajectories, exact neighbors, radius clusters |
| [How do I observe changes continuously?](#watch-a-semantic-graph-query) | Read-only MATCH, vector predicates, resumable polling |

## Set up the example

Start with a fresh database. Enable grouped traversal and history with
`libravdb.WithCypherMultiPathMatch(100000)` when opening it. The number is
a work budget for this fixture. Choose a budget appropriate to your data.
Send each statement separately. In the setup blocks, semicolons separate
statements. Strip them before passing SQL to the native Go API.
The examples use named parameters. With PostgreSQL clients, use
positional parameters such as `$1`.

```sql
CREATE GRAPH TABLE docs (
  id TEXT PRIMARY KEY, pk TEXT, vec VECTOR(2), tenant TEXT, kind TEXT
);
CREATE EDGE TYPE CITES;
INSERT INTO docs (id, pk, vec, tenant, kind) VALUES
  ('a', 'a', '[1,0]', 'local',   'anchor'),
  ('b', 'b', '[1,0]', 'local',   'invoice'),
  ('c', 'c', '[0,1]', 'foreign', 'invoice'),
  ('d', 'd', '[1,0]', 'local',   'report');
INSERT INTO GRAPH_EDGES VALUES ('a','CITES','b');
INSERT INTO GRAPH_EDGES VALUES ('a','CITES','c');
INSERT INTO GRAPH_EDGES VALUES ('b','CITES','d');
INSERT INTO GRAPH_EDGES VALUES ('b','CITES','c');
```

Here `pk` mirrors the graph record ID so SQL can export it as a seed.
Both `a` and `b` cite `c`. This gives us two distinct matches for one
destination. The tenant values are test data. Only recipes with explicit
tenant predicates restrict results by tenant. For isolation at every hop,
also apply the session's `GraphTraversalFilter` to intermediate vertices.

Save the current commit as **$base**. A log sequence number (LSN) identifies
a database commit. Capture the other checkpoints the same way immediately
after the indicated writes. Store each LSN under its name without the
leading dollar sign, for example `params["events"]`. Do not assume
consecutive LSNs.

```go
base, err := db.LatestCommitLSN(ctx)
if err != nil {
    return err
}
params := libravdb.QueryParams{"base": base, "q": []float32{0, 1}}
// For each query, pass the SQL string and any additional bindings.
rows, err := db.QueryWithParams(ctx, query, params)
```

Throughout the cookbook, **$q** is the two-dimensional vector `[0,1]`.
A lower distance ranks first.

| Expression | Meaning in LibraVDB | Value for `[1,0]` against `$q` |
| --- | --- | --- |
| `vec <=> $q` | Cosine distance | 1 |
| `vec <-> $q` | Squared Euclidean distance | 2 |
| `vec <#> $q` | Negative inner product | 0 |
| `VECTOR_DISTANCE(vec, $q)` | Collection metric when the owning collection is known, otherwise cosine | Depends on metric |

## Rank eligible neighbors

### Filter before taking the nearest match

```sql
SELECT d.id AS seed, m.id AS target, m.vec <=> $q AS dist
FROM docs d JOIN MATCH (d)-[:CITES]->(m)
WHERE d.pk = 'a' AND m.tenant = d.tenant
ORDER BY dist, target LIMIT 1
```

Expect `a → b` with distance 1. The exact vector match `c` belongs to
another tenant. The filter excludes it before LIMIT. Qualify vectors with
their bindings and give repeated column names distinct aliases.

### Keep the path that explains each score

```sql
MATCH (a)-[:CITES]->(b)
RETURN a.id AS seed, b.id AS target, b.vec <#> $q AS dist
ORDER BY dist, seed, target
```

The first two results are `a → c` and `b → c`, both with score −1. This
preserves the reason each candidate appeared. To return just the closest
target, order by the vector expression without projecting it.

```sql
SELECT m.id AS target FROM docs d
JOIN MATCH (d)-[:CITES]->(m)
WHERE d.pk = 'a' ORDER BY m.vec <=> $q LIMIT 1
```

### Retain a seed with no outgoing edge

```sql
SELECT d.pk AS seed, m.id AS target, m.vec <=> $q AS dist
FROM docs d OPTIONAL MATCH (d)-[:CITES]->(m)
WHERE d.pk = 'd'
```

Expect one row with seed `d` and null target and distance. A missing
neighbor must never receive a perfect score of zero.

## Rank per seed

### Choose a local neighbor within two hops

```sql
SELECT d.pk AS seed, r.target, r.dist
FROM docs d AS OF LSN $base
JOIN CALL {
  MATCH (d)-[:CITES*1..2]->(m)
  WHERE d.tenant = m.tenant
  RETURN m.id AS target, VECTOR_DISTANCE(m.vec, d.vec) AS dist
  ORDER BY dist, target LIMIT 1
} r ON true
ORDER BY seed
```

Expect `a → b` and `b → d`. LIMIT runs **inside** CALL, once per input
row. The target ID breaks distance ties. The outer ORDER BY only arranges
the winners. This predicate checks the endpoints.

### Carry SQL seeds into a native Cypher CTE

```sql
WITH seeds AS (
  SELECT pk, vec FROM docs WHERE tenant = 'local'
), nearest AS (
  MATCH (a {id:seeds.pk})-[:CITES]->(b)
  RETURN seeds.pk AS seed, b.id AS target, b.vec <=> seeds.vec AS dist
  ORDER BY dist, target LIMIT 1
)
SELECT seed, target, dist FROM nearest ORDER BY seed
```

A qualified reference to the immediately preceding CTE correlates the
block with each seed. Here both winners have distance 0. A seed with no
match contributes no row. Export computed expressions with explicit aliases.

### Keep every candidate and assign a position

```sql
WITH paths AS (
  MATCH (a)-[:CITES]->(b)
  RETURN a.id AS seed, b.id AS target, b.vec <=> $q AS dist
)
SELECT seed, target, dist,
       ROW_NUMBER() OVER (PARTITION BY seed ORDER BY dist, target) AS rn
FROM paths ORDER BY seed, rn
```

Expect `c` at position 1 for each seed. Window functions let the caller
inspect the runners-up as well as the winner.

## Sample documents

Bind `$k` to `2` to pick two local documents for review.

```sql
SELECT id, kind
FROM docs
WHERE tenant = 'local'
ORDER BY RANDOM()
LIMIT $k;
```

Expect two different IDs drawn from `a`, `b` and `d`. The foreign invoice
`c` is excluded before sampling. Running the query again may return the
same pair. See [random sampling](queries/sql.md#random-sampling) for
memory use and pagination.

## Search documents with BM25

Create the index once. It covers the existing documents and stays up to
date as you write to `docs`.

```sql
CREATE INDEX docs_text ON docs USING BM25 (kind);
```

Bind `$text` to `inv* OR rep*` to match either prefix.

```sql
SELECT id, kind, BM25('docs_text', $text) AS score
FROM docs
WHERE tenant = 'local'
ORDER BY score DESC LIMIT 2;
```

Expect `d` (report) before `b` (invoice). BM25 counts term frequencies
across the whole table. The foreign invoice `c` makes `invoice` more common
than `report`, even though the tenant filter excludes `c` from the results.

Now bind `$text` to `inv*` and keep `$q` at `[0,1]`. Reciprocal rank fusion
(`RRF`) combines the vector and text rankings after the tenant filter.

```sql
SELECT id, kind, RRF(VECTOR_DISTANCE(vec, $q), BM25('docs_text', $text)) AS score
FROM docs
WHERE tenant = 'local'
ORDER BY score DESC LIMIT 2;
```

All three local vectors tie. The only local text match, `b`, wins.
The anchor `a` takes second place on vector rank alone. Use the first query
when every result must match the text.

See [persistent BM25 search](queries/sql.md#persistent-bm25-search) for
weighted columns and identifier tokenization, and
[exact BM25 and vector fusion](queries/vector.md#exact-bm25-and-vector-fusion)
for ranking and execution details.

## Combine ranking signals

Which invoices are close to the query vector and widely cited? Count
incoming matches in SQL, then combine three rankings with reciprocal
rank fusion (RRF).

```sql
WITH paths AS (
  MATCH (a)-[:CITES]->(b)
  RETURN a.id AS seed, b.id AS target, b.vec AS vec, b.kind AS kind
), counts AS (
  SELECT target, COUNT(*) AS links FROM paths GROUP BY target
)
SELECT p.seed AS seed, p.target AS target, c.links AS citations,
       RRF(p.vec <=> $q, FTS_RANK(p.kind, 'invoice'), c.links) AS score
FROM paths p JOIN counts c ON p.target = c.target
ORDER BY score DESC, target, seed
```

Both paths to `c` carry a citation count of 2. Each signal contributes
`1 / (60 + rank)`, starting at rank 1. Distance ranks ascending. Text
relevance and numeric signals rank descending. Nulls and zero lexical
matches add nothing. The score belongs to a **binding**. If your unit
of retrieval is a document, group candidates by document before ranking.

## Merge candidate sources

Combine outbound citations with a curated SQL result. This example adds
`b` to the candidates already found through the graph.

```sql
SELECT r.target AS candidate
FROM CALL {
  MATCH (a {id:'a'})-[:CITES]->(b) RETURN b.id AS target
} r
UNION ALL
SELECT pk AS curated FROM docs WHERE pk = 'b'
ORDER BY candidate
```

Expect `b, b, c`. Replace `UNION ALL` with `UNION` to get `b, c`.
Branches are SQL SELECTs with equal column counts. Columns line up by
position and take their names from the first branch. Put ordering and
pagination after the last branch.

## Retrieve historical evidence

### Rank seeds in SQL and finish in Cypher

```sql
WITH eligible AS (
  SELECT pk, vec FROM docs AS OF LSN $base WHERE kind = 'anchor'
), ranked AS (
  SELECT pk, vec <=> $q AS dist FROM eligible ORDER BY dist, pk LIMIT 1
)
MATCH (d {id:ranked.pk})-[:CITES]->(m)
RETURN m.id AS target, m.vec <=> $q AS dist
ORDER BY dist, target LIMIT 1
```

The final SQL CTE feeds MATCH. The only anchor is `a`. Its closest
neighbor is `c`, with distance 0.

### Return ranked evidence to SQL for GraphRAG

```sql
WITH seeds AS (
  SELECT pk, vec FROM docs AS OF LSN $base WHERE kind = 'anchor'
  ORDER BY vec <=> $q LIMIT 1
), evidence AS (
  MATCH (a {id:seeds.pk})-[:CITES*1..2]->(b)
  RETURN a.id AS seed, b.id AS target, b.kind AS provenance,
         b.vec AS embedding
)
SELECT seed, target, provenance, embedding <=> $q AS distance
FROM evidence ORDER BY distance, target LIMIT 1
```

Expect `a, c, invoice, 0`. This retrieves evidence for a generation
pipeline. The seed records, traversal, metadata, and embeddings share one
snapshot. Rerun this query after the vector update below to verify the
historical answer. Mixed scoring evaluates the bound rows exactly.

## Inspect graph history

Make three separate commits. The first link disappears before the second
one is written. That distinction matters for the next two recipes.

```sql
INSERT INTO GRAPH_EDGES VALUES ('d','CITES','c');
DELETE FROM GRAPH_EDGES WHERE source = 'd' AND type = 'CITES' AND target = 'c';
INSERT INTO GRAPH_EDGES VALUES ('c','CITES','b');
```

Save **$events** now. Next change the stored vector for `c` using the Go
collection API and capture **$after**. Include all metadata in the update.

```go
docs, err := db.GetCollection("docs")
if err != nil {
    return err
}
err = docs.Update(ctx, "c", []float32{1, 0}, map[string]any{
    "pk": "c", "tenant": "foreign", "kind": "invoice",
})
if err != nil {
    return err
}
params["after"], err = db.LatestCommitLSN(ctx)
if err != nil {
    return err
}
```

| Mode | What it answers | Output in addition to RETURN |
| --- | --- | --- |
| `VERSIONS` | What matched at each commit, including the baseline? | `snapshot_lsn` |
| `CHANGES` | What entered or left the result after the baseline? | `snapshot_lsn`, `change_kind` |
| `INTERVALS` | When was each result continuously visible? | `valid_from_lsn`, `valid_until_lsn` |

All three accept `BETWEEN LSN $base AND $events`. You can substitute
`BETWEEN TIMESTAMP $start AND $end` with RFC3339 timestamps. A timestamp
resolves to the last retained commit at or before it. Use LSNs for exact
commit boundaries, especially with PostgreSQL's microsecond timestamps.

### Count connections at each snapshot

```sql
WITH history AS (
  MATCH (a)-[:CITES]->(b)
  VERSIONS BETWEEN LSN $base AND $events
  RETURN a.id AS src, b.id AS dst
)
SELECT snapshot_lsn, COUNT(*) AS links
FROM history GROUP BY snapshot_lsn ORDER BY snapshot_lsn
```

Expect counts of **4, 5, 4, 5**. A snapshot with no matches contributes
no rows. A GROUP BY over those results cannot generate a zero count for
an absent snapshot.

### Identify additions and removals

```sql
MATCH (a)-[:CITES]->(b)
CHANGES BETWEEN LSN $base AND $after
RETURN a.id AS src, b.id AS dst
```

| Commit after the baseline | src | dst | change_kind |
| --- | --- | --- | --- |
| First | d | c | added |
| Second | d | c | removed |
| Third | c | b | added |

The vector update leaves this projection unchanged. Include `b.vec` in
RETURN to see the old and new values as a removal and an addition for
each affected binding. Changes describe **query results**. With top-K,
a row can leave the result simply because another row ranks higher.

### Find new connections that survived

```sql
WITH periods AS (
  MATCH (a)-[:CITES]->(b)
  INTERVALS BETWEEN LSN $base AND $events
  RETURN a.id AS src, b.id AS dst
)
SELECT src, dst, valid_from_lsn
FROM periods
WHERE valid_until_lsn IS NULL AND valid_from_lsn > $base
```

Only `c → b` qualifies. Intervals start inclusively and end exclusively.
An open end means the result was still visible at the upper bound. An
already visible match starts at the lower bound of the observation window.

## Trace events in time order

### Follow a route that never existed in a single snapshot

```sql
WITH events AS (
  MATCH (a)-[:CITES]->(b)
  CHANGES BETWEEN LSN $base AND $events
  RETURN a.id AS src, b.id AS dst
)
SELECT target, hops, path_ids, path_times
FROM temporal_paths('events', 'd') p ORDER BY hops
```

Expect `[d,c]` and `[d,c,b]`. Each hop must be strictly later than its
predecessor. The function skips removals and uses `snapshot_lsn` when
`event_time` is absent. The baseline edges do not count as additions.
To restrict depth, pass a third argument such as
`temporal_paths('events', 'd', 2)`. An outer LIMIT only trims the results
after the walk.

Compare with a two-hop pattern evaluated independently at each commit.

```sql
MATCH (a {id:'d'})-[:CITES*2..2]->(b {id:'b'})
VERSIONS BETWEEN LSN $base AND $events
RETURN b.id AS target
```

Expect **zero rows**. The two links were never visible together. This
distinguishes a sequence of observations from simultaneous reachability.

### Join two history sources to find a gap

```sql
WITH periods AS (
  MATCH (a)-[:CITES]->(b)
  INTERVALS BETWEEN LSN $base AND $events
  RETURN a.id AS src, b.id AS dst
), events AS (
  MATCH (a)-[:CITES]->(b)
  CHANGES BETWEEN LSN $base AND $events
  RETURN a.id AS src, b.id AS dst
)
SELECT p.src AS origin, p.dst AS via, e.dst AS destination,
       p.valid_until_lsn AS closed, e.snapshot_lsn AS opened
FROM periods p JOIN events e ON p.dst = e.src
WHERE p.valid_until_lsn < e.snapshot_lsn AND e.change_kind = 'added'
```

Expect `d → c → b` with the two commit boundaries that establish the gap.
LSNs indicate ordering. Subtracting LSNs does not measure elapsed time.

### Expand a historical change against today's graph

```sql
WITH events AS (
  MATCH (a)-[:CITES]->(b)
  CHANGES BETWEEN LSN $base AND $events
  RETURN a.id AS src, b.id AS dst
), recent AS (
  SELECT dst FROM events WHERE change_kind = 'added' AND snapshot_lsn = $events
)
MATCH (a {id:recent.dst})-[:CITES]->(b)
RETURN recent.dst AS affected, b.id AS downstream ORDER BY downstream
```

The last addition points to `b`. Today `b` cites `c` and `d`. The range
CTE supplies historical IDs and the outer MATCH uses the current graph.
If application IDs can be reused, also check a stable incarnation key.

## Measure semantic drift

### Compare two independently pinned SQL snapshots

```sql
WITH past AS (
  SELECT pk, vec FROM docs AS OF LSN $base
), present AS (
  SELECT pk, vec FROM docs AS OF LSN $after
)
SELECT p.pk AS target, p.vec <-> n.vec AS drift
FROM past p JOIN present n ON p.pk = n.pk
WHERE p.vec <-> n.vec > 0 ORDER BY drift DESC
```

Only `c` changed. Its squared L2 distance is 2. This inner join excludes
records missing from either snapshot. Independent SQL snapshots are
useful for comparison. A single point-in-time graph traversal requires
one consistent snapshot.

### Pinpoint the commit where a neighbor changed

```sql
WITH history AS (
  MATCH (a {id:'a'})-[:CITES]->(b)
  VERSIONS BETWEEN LSN $base AND $after
  RETURN b.id AS target, b.vec AS vec
), shifts AS (
  SELECT target, snapshot_lsn, vec,
         LAG(vec) OVER (PARTITION BY target ORDER BY snapshot_lsn) AS prior_vec
  FROM history
)
SELECT target, snapshot_lsn, vec <-> prior_vec AS drift
FROM shifts WHERE vec <-> prior_vec > 0 ORDER BY drift DESC
```

Expect `c` at `$after` with drift 2. This fixture has one binding per
target per snapshot for seed `a`. If several paths reach the same target,
deduplicate first or partition by path identity. LAG compares consecutive
observations, which can span a gap in visibility.

## Follow declared causes

Commit order records when the database observed a write. Business events
can arrive late, and an application can declare a dependency explicitly.
Use the following rows to compare those two questions. The entire insert
is one commit.

```sql
CREATE TABLE signals (
  id TEXT PRIMARY KEY, event_id TEXT, cause_id TEXT,
  src TEXT, dst TEXT, event_time BIGINT, provenance TEXT
);
INSERT INTO signals (id, event_id, cause_id, src, dst, event_time, provenance) VALUES
  ('3','e3','e2','c','d',30,'report'),
  ('2','e2','e1','b','c',20,'sensor'),
  ('4','e4','e1','b','x',10,'other'),
  ('5','e5','e4','x','z', 5,'late'),
  ('1','e1','root','a','b',10,'origin');
```

### Follow application time

```sql
WITH events AS (
  SELECT src, dst, event_time FROM signals
)
SELECT target, hops, path_ids, path_times
FROM temporal_paths('events', 'a') p ORDER BY hops
```

The longest walk is `a → b → c → d` at times `[10,20,30]`. The link
`b → x` cannot follow `a → b` because both occur at time 10.

### Follow parent IDs and retain evidence

```sql
WITH events AS (
  SELECT event_id, cause_id, provenance FROM signals
)
SELECT target, hops, path_ids, path_provenance
FROM causal_lineage('events', 'e1') l ORDER BY hops, target
```

| target | hops | path_ids | path_provenance |
| --- | ---: | --- | --- |
| e2 | 1 | e1 → e2 | sensor |
| e4 | 1 | e1 → e4 | other |
| e3 | 2 | e1 → e2 → e3 | sensor → report |
| e5 | 2 | e1 → e4 → e5 | other → late |

The explicit chain reaches `e5` even though its event time is earlier
than its parent's. Each input event needs a unique text ID and can
declare one parent. A root can have a null or empty cause ID. Duplicate
IDs and reachable cycles produce errors. These results report dependencies
asserted by the application. Neither traversal proves causation.

## Audit a bitemporal decision

A policy originally applied from business time 10 until 40. An operator
later discovered it ended at 20. Could that correction change which
documents were available as evidence?

```sql
CREATE TABLE policies (
  id TEXT PRIMARY KEY, doc_id TEXT, valid_from BIGINT, valid_until BIGINT
);
INSERT INTO policies (id, doc_id, valid_from, valid_until)
VALUES ('rule','a',10,40);
```

Save **$known** before applying the correction.

```sql
UPDATE policies SET valid_until = 20 WHERE doc_id = 'a';
```

Save **$corrected** now. Bind **$at** to integer `20`. First compare both
versions of the policy. For the second run, bind `$known` to the saved
`$corrected` value. Keep the original checkpoint for the final example.

```sql
WITH facts AS (
  SELECT doc_id, valid_from, valid_until FROM policies AS OF LSN $known
)
SELECT doc_id FROM valid_at('facts', $at) f
```

`AS OF LSN` chooses what the database knew. `valid_at` checks the
application interval `valid_from <= $at < valid_until`. A missing or null
upper bound is open-ended. Use integer ticks throughout or timestamps
throughout. Both VALID_AT and TEMPORAL_PATHS accept RFC3339 instants.

### Retrieve evidence under both clocks

![At the original commit, seed a qualifies at tick 20. MATCH finds b and c. Both have squared L2 distance 2, so target ID breaks the tie in favor of b.](../assets/evidence-ranking.svg)

```sql
WITH facts AS (
  SELECT doc_id, valid_from, valid_until FROM policies AS OF LSN $known
), seeds AS (
  SELECT doc_id FROM valid_at('facts', $at) f
), evidence AS (
  MATCH (a {id:seeds.doc_id})-[:CITES]->(b)
  RETURN a.id AS seed, b.id AS target, b.kind AS provenance,
         b.vec AS embedding
)
SELECT seed, target, provenance, embedding <-> $q AS distance
FROM evidence ORDER BY distance, target LIMIT 1
```

| Bind to `$known` | Bind to `$at` | Eligible seed | Evidence |
| --- | ---: | --- | --- |
| Original checkpoint | 20 | a | b |
| Corrected checkpoint | 20 | None | No rows |
| Corrected checkpoint | 19 | a | b |

Both neighbors have vector `[1,0]`. Their squared L2 distance from `[0,1]`
is 2, so the target ID breaks the tie. Try `embedding <=> $q` for cosine
distance. Both scores become 1 and the same document wins.

The policy controls business-time eligibility. The database snapshot
also pins graph and vector state. If the documents or edges have their
own effective dates, check those separately.

## Analyze a sequence of events

Continue with the same database. These four observations use integer
business ticks. The source and destination identify an interaction.
The metric belongs to entity `e2` from the earlier lineage example.

```sql
CREATE TABLE readings (
  id TEXT PRIMARY KEY, entity TEXT, metric BIGINT, event_time BIGINT,
  src TEXT, dst TEXT, event_kind TEXT, vec VECTOR(2)
);
INSERT INTO readings (id,entity,metric,event_time,src,dst,event_kind,vec) VALUES
  ('r1','e2',3,10,'a','b','receive','[1,0]'),
  ('r2','e2',8,20,'b','c','send','[0,1]'),
  ('r3','e2',9,25,'b','d','close','[0,1]'),
  ('r4','e2',2,30,'a','c','later','[1,0]');
```

### When did the entity match a semantic threshold?

```sql
WITH samples AS (
  SELECT entity, event_time, vec <=> $q < 0.2 AS matched
  FROM readings
)
SELECT entity, first_matched_at, last_matched_at, time_in_state,
       change_count, stability_score
FROM temporal_stats('samples', 40) s
```

The first and last matching observations are at 20 and 25. The state
continues until 30, for **10 ticks** in total. The sequence is false,
true, true, false, so two of three transitions change state. Stability
is the fraction that stay unchanged, here one third.

The second argument is the observation horizon. Each sample holds until
the next sample or the horizon. Time before the first observation is
unknown. The function accepts boolean or 0/1 states, rejects duplicate
times per entity, and returns null first and last times for a group that
never matched. Durations use the input ticks, or nanoseconds for RFC3339
instants. Use business time for elapsed duration. LSN gaps are not time.

### Detect a receive, send, and close sequence

```sql
WITH samples AS (
  SELECT src, dst, event_kind, event_time FROM readings
)
SELECT a, b, c, d, started_at, ended_at, duration
FROM event_pattern('samples', 'a:receive:b,b:send:c,b:close:d', 15) p
```

The pattern binds the same `b` in all three events. It receives at 10,
sends at 20 and closes at 25. A window of 15 includes this sequence.
A window of 14 excludes it. Each comma-separated step is
`source_variable:kind:target_variable`. A later step can reuse any
earlier endpoint. Times must increase strictly. Other events can occur
in between. Use 86400 for a day of second ticks or 86400000000000 for
RFC3339 timestamps.

### Compare earliest arrival with minimum duration

```sql
WITH samples AS (
  SELECT src, dst, event_time FROM readings
)
SELECT target, path_ids, started_at, ended_at, duration
FROM temporal_routes('samples', 'a', 'earliest') p
WHERE target = 'c'
```

The earliest route is `a → b → c`, arriving at 20 after 10 ticks.
Change the mode to `'fastest'` and the winner is the direct `a → c`
event at 30. Its elapsed duration is zero because each event is modeled
as instantaneous. The route search keeps one winner per reachable
destination and processes equal timestamps together. Use TEMPORAL_PATHS
when you need alternative walks.

### Measure semantic change along the walk

```sql
WITH samples AS (
  SELECT src, dst, event_time, vec AS embedding FROM readings
)
SELECT target, path_ids, vector_drift
FROM temporal_paths('samples', 'a') p
WHERE hops = 2 ORDER BY target
```

Both two-hop walks have drift 2. Projecting `embedding` asks the walker
to sum squared L2 distances between **successive event vectors**. A
one-event walk starts at zero. Missing embeddings leave drift unavailable.
A longer route can accumulate substantial change even if it ends near
its initial vector.

### Measure downstream changes with provenance

```sql
WITH events AS (
  SELECT event_id, cause_id, provenance FROM signals
), effects AS (
  SELECT target, hops, path_provenance FROM causal_lineage('events','e1') l
), samples AS (
  SELECT entity, event_time, metric FROM readings
), shifts AS (
  SELECT entity, before_value, after_value, delta FROM impact_at('samples',20) s
)
SELECT e.target AS affected, e.hops AS hops, e.path_provenance AS evidence,
       s.before_value AS prior_metric, s.after_value AS next_metric, s.delta AS delta
FROM effects e JOIN shifts s ON e.target = s.entity
```

The declared dependency `e1 → e2` has provenance `sensor`. The last
measurement strictly before tick 20 is 3. The first measurement at or
after tick 20 is 8. The observed delta is +5. A missing side produces
a null delta. The inner join lists only descendants with measurements.
A before-and-after difference cannot establish the effect of an intervention.

## Explore hypothetical and historical graphs

### Remove one dependency for a single reachability query

```sql
WITH links AS (
  MATCH (a)-[:CITES]->(b) RETURN a.id AS src, b.id AS dst
)
SELECT target, hops FROM graph_reach('links','a','a','c') g ORDER BY target
```

The first ID is the starting vertex. The final pair excludes all
projected directed edges `a → c`. The target `c` remains reachable in
two hops through `b`. Compare with `graph_reach('links','a')`, where
`c` takes one hop. No stored edge changes. The function reports minimum
hop count and excludes the starting vertex. The overlay affects this
reachability calculation only. Filter the input CTE to model more removals.

### Compare historical graph structure

```sql
WITH links AS (
  MATCH (a)-[:CITES]->(b)
  VERSIONS BETWEEN LSN $base AND $events
  RETURN a.id AS src, b.id AS dst
)
SELECT snapshot_lsn, vertex_id, component, in_degree, out_degree, pagerank
FROM graph_metrics('links') g WHERE vertex_id = 'c' ORDER BY snapshot_lsn
```

The incoming degree of `c` is 2, 3, 2, 2. Its outgoing degree becomes 1
at the last snapshot. Each snapshot is analyzed independently. PageRank
uses 30 iterations, damping 0.85 and uniform redistribution from sinks.
The component label is the smallest ID in the weakly connected component.
Only vertices present in the projected edges participate. Repeated rows
count as repeated edges. Without `snapshot_lsn`, the functions analyze
one graph and report 0 as its snapshot marker.

## Search an index of historical vectors

### Inspect an embedding trajectory in SQL

Bind `$start` and `$end` to the RFC3339Nano commit timestamps of `$base`
and `$after` using `db.SnapshotAtLSN`. Close each handle after reading
its Timestamp. VERSIONS OF returns stored record versions that overlap
the requested range. A version can begin before the range.

```sql
SELECT id, begin_lsn, vec <-> $q AS distance
FROM VERSIONS OF docs BETWEEN TIMESTAMP $start AND TIMESTAMP $end
WHERE id = 'c' ORDER BY begin_lsn
```

The squared distance moves from 0 to 2. Unlike the graph snapshot example,
unrelated edge changes add no rows to this trajectory.

### Reuse a historical index from Go

Use this when several queries share the same retained interval. In the
Go snippets below, `base` and `after` are the uint64 LSNs recorded earlier.
Run the snippets inside a function returning an error.

```go
    index, err := db.BuildTemporalVectorIndex(ctx, "docs", base, after)
    if err != nil { return err }
    q := []float32{0, 1}
    neighbors, err := index.Nearest(ctx, base, q, 1)
    if err != nil { return err }
    spans, err := index.Neighborhood(ctx, q, 0.1)
    if err != nil { return err }
    groups, err := index.ClustersAt(ctx, after, 0)
    if err != nil { return err }
    fmt.Println(neighbors, spans, groups)
```

The nearest record at the baseline is `c`. Its matching version covers
`[base, after)`. At the later snapshot all four IDs belong to the same
zero-radius cluster. The threshold is squared L2, including the boundary.
Neighborhood returns one interval per matching version, clipped to the
indexed range. An UntilLSN of zero means visible at the upper bound.

The index is an immutable in-memory copy of one unsharded collection's
retained vectors. Build it again to include later writes. Nearest and
ClustersAt validate the requested commit. Neighborhood searches the
copied intervals. The index retains its own data even if storage history
is later compacted. Release references when it is no longer needed.

ClustersAt finds connected components of the radius graph. A chain of
nearby vectors can connect distant endpoints. Large radii can make that
calculation quadratic. Small partitions use exact scans. Larger ones use
time bounds and, for low dimensions, spatial splits. This Go API leaves
standalone SQL ANN behavior unchanged.

## Watch a semantic graph query

WatchGraph is a blocking Go API for read-only MATCH queries. It polls the
commit watermark and evaluates intervening changes, including a match
that appeared and disappeared between polls. This example starts at
`base` to replay the cookbook history, then stops after the first batch.

```go
    watchCtx, cancel := context.WithCancel(ctx)
    defer cancel()
    const pattern = `MATCH (a {id:'d'})-[:CITES]->(b)
        WHERE b.vec <=> $q < 0.2 RETURN b.id AS target`
    err = db.WatchGraph(watchCtx, base, pattern,
        libravdb.QueryParams{"q": []float32{0, 1}}, nil, time.Second,
        func(through uint64, batch *libravdb.SearchResults) error {
            for _, row := range batch.Results {
                fmt.Println(row.Metadata["snapshot_lsn"],
                    row.Metadata["change_kind"], row.Metadata["target"])
            }
            fmt.Println("processed through", through)
            cancel() // End the example after one batch.
            return nil
        })
    if err != nil && !errors.Is(err, context.Canceled) { return err }
```

Expect an addition for `c`, then a removal for `c`. Each row contains
the commit of its change. The batch checkpoint can be later than the
last matching change. A batch can be empty when unrelated writes occur.

For continuous operation, remove the callback's `cancel()` and cancel
the parent context at shutdown. Process the entire batch before saving
`through` as the next baseline. A callback error stops the watcher.
Make downstream processing idempotent so replaying an unacknowledged
batch is safe. The watcher requires retained history and uses one work
budget per poll. A slow consumer can fall behind retention.

The Go examples use `context`, `errors`, `fmt`, `time`, and
`github.com/xDarkicex/libravdb/libravdb`. See the
[analytics and watcher tests](../libravdb/temporal_analytics_test.go)
and [index tests](../libravdb/temporal_vector_index_test.go).

## Rank historical evidence by causal lineage

**Which operations note was closest to the query vector, reachable from
the incident log and associated with a descendant of alert `a` at the
selected commit?**

Use the separate [incident fixture](queries/combinations.md#incident-fixture)
in a fresh database. You can skip the earlier recipes. Bind `$q` to
`[]float32{0, 1}`. Run this single statement twice, binding `$known` first
to `before` and then to `after`.

```sql
WITH events AS (
  SELECT event_id, cause_id, provenance, note_id FROM alerts AS OF LSN $known
), effects AS (
  SELECT target, note_id, hops, path_provenance FROM causal_lineage('events','a') l
), links AS (
  MATCH (s {id:'log'})-[:SUPPORTS]->(n)
  RETURN n.id AS note, n.team AS team, n.vec AS embedding
)
SELECT e.target AS event, g.note AS note, e.hops AS depth,
       e.path_provenance AS evidence, g.embedding <-> $q AS dist
FROM effects e JOIN links g ON e.note_id = g.note
WHERE g.team = 'ops'
ORDER BY dist, note LIMIT 1
```

| Snapshot | Event | Note | Depth | Evidence | Squared L2 |
| --- | --- | --- | ---: | --- | ---: |
| before | b | trace | 1 | sensor | 1 |
| after | c | fix | 2 | sensor → review | 0 |

1. **Temporal** — `AS OF LSN` pins this mixed point read. The alerts,
   graph edges, team properties and embeddings share one committed view.
2. **Causal** — `causal_lineage` follows parent IDs from `a`. It excludes
   `aside` even though that note has an exact vector match.
3. **Graph** — MATCH requires a direct `SUPPORTS` edge. The fix is already
   a descendant’s note at the first checkpoint, but its edge is missing.
4. **SQL** — the join matches note IDs and the team predicate removes
   the sales memo. The result contains one candidate per matching pair.
5. **Vector** — squared L2 ranks the surviving embeddings. Once the new
   edge is visible, `fix` wins without any change to its vector.

The [pairwise queries](queries/combinations.md) show the intermediate
candidates. For application validity as a second clock, see
[the bitemporal recipe](#audit-a-bitemporal-decision).

## Execution notes

The [temporal planner](../libravdb/temporal_plan.go) uses rules for
history scans, event patterns, and historical vector partitions. It
can reject patterns with too few events of a required kind before
expanding any bindings. During a scan, only pending matches waiting for
the current event kind need to be extended. These rules do not estimate
general SQL join costs. Use explicit bounds and predicates on each input.

- A MATCH inside a CTE is read-only. The SQL layer can join, aggregate,
  window, and rank the exported values. Use aliases for computed values.
- History queries require retained snapshots and change history. A range
  cannot run inside an already pinned point read or transaction.
- The single-file engine seeks into its commit index. Eligible CHANGES
  and INTERVALS queries skip commits that only affect other edge types.
  VERSIONS still visits every commit. Keep ranges narrow for large graphs.
- Chronological walks and lineage can branch rapidly. Restrict the
  input CTE, supply a hop limit when appropriate, and set a work budget.
  Budget exhaustion returns SQLSTATE `54000`.
- For grammar and limits see [Supported SQL](queries/sql.md),
  [Cypher support](queries/graph.md), and the
  [SQL and Cypher parity guide](queries/mixed.md).

For executable test cases, see [scored joins](../libravdb/scored_join_bindings_test.go),
[graph pipelines](../libravdb/graph_pipeline_test.go),
[history](../libravdb/graph_history_test.go), and
[temporal relations](../libravdb/temporal_relation_test.go).
