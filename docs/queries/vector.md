# Vector queries

Use [the cookbook fixture](../unified-query-cookbook.md#set-up-the-example)
for the `docs` queries below. Bind `$q` to `[]float32{0, 1}`. The `documents`
examples assume a vector column named `embedding` and a text column named `content`.

Choose `Collection.Search(ctx, vector, k)` for nearest neighbors under the
collection metric. Flat scans are exact. HNSW and IVF-PQ can miss neighbors.
Use SQL to select a metric explicitly, join candidates or score a historical
vector. Use [EXPLAIN ANALYZE](sql.md#explain-analyze) to inspect
the chosen plan. A LIMIT alone does not guarantee an index lookup.

## Distance functions and operators

`VECTOR_DISTANCE` and `SIMILARITY` can be used in projections, predicates,
ordering, joins, temporal queries, and combined scoring expressions.

The pgvector-style operators are:

| Operator | Meaning | Ordering convention |
| --- | --- | --- |
| `<->` | Squared L2 distance | Smaller is closer |
| `<#>` | Negative inner product | Smaller is a better inner product |
| `<=>` | Cosine distance | Smaller is closer |

```sql
SELECT id,
       VECTOR_DISTANCE(embedding, $query_vector) AS distance
FROM documents
ORDER BY distance ASC, id ASC
LIMIT 10;

SELECT id, embedding <=> $query_vector AS cosine_distance
FROM documents
ORDER BY cosine_distance
LIMIT 10;
```

Vector literals and typed vector parameters are supported. The query vector
must have the same dimension as the column. Vector scores can participate in
arithmetic expressions and aliases used by `ORDER BY`.

## Unified vector and lexical ranking

`FTS_RANK` and `RRF` allow vector and lexical signals to be combined in one
projection:

```sql
SELECT id,
       RRF(
           VECTOR_DISTANCE(embedding, $query_vector),
           FTS_RANK(content, $text_query)
       ) AS relevance
FROM documents
ORDER BY relevance DESC
LIMIT 10;
```

`GRAPH_CENTRALITY` may be included as a third ranking signal for graph-backed
collections.

### Weighted reciprocal rank fusion

Wrap a signal with `WEIGHT(signal, multiplier)` to change its contribution
to RRF. Each signal defaults to weight 1. A weight must be a finite positive
numeric literal or bound number no larger than the largest finite float32.

```sql
SELECT id, RRF(VECTOR_DISTANCE(embedding, $v),
               WEIGHT(BM25('words', $q), 2)) AS score
FROM articles ORDER BY score DESC LIMIT 10;
```

Here a text match at rank one contributes 2/61. A vector hit at rank one
contributes 1/61. The multiplier affects the final sum and leaves the
ordering within each signal intact. To tune prepared queries, bind a
parameter in place of 2. The same wrapper applies to FTS_RANK and graph
signals where supported by RRF.

### Exact BM25 and vector fusion

Use a [persistent BM25 index](sql.md#persistent-bm25-search) to combine
weighted text matches and a vector ranking on the same table.

```sql
CREATE INDEX words ON articles USING BM25 (title, body)
    WITH (weights = '[5,1]', tokenizer = 'identifier');

SELECT id, title,
       RRF(VECTOR_DISTANCE(embedding, $v), BM25('words', $q)) AS score
FROM articles
WHERE kind = 'doc'
ORDER BY score DESC
LIMIT 10 OFFSET 0;
```

Bind `$v` to a query vector and `$q` to text such as `auth* OR login*`.
The BM25 score uses whole-corpus statistics. SQL filters determine which
rows enter each ranking. Each signal contributes `weight / (60 + rank)`, starting
at rank one. A missing signal contributes zero. Ties use ascending row ID.

For live single-table queries with BM25 and one vector signal, the engine
reads both signals in the same storage view. It retains every eligible text
match and at most `OFFSET + LIMIT` other candidates for a bounded page.
It counts where the remaining vectors fall relative to the text matches
so a row outside both individual top tens can still win. The engine scores
all eligible vectors. This is an exact scan and can hold a read lock while
ranking. Broad text matches and deep pages require more memory.

Joins, historical queries, transaction overlays and additional signals use
the general ranker. Run `go test ./libravdb -run '^$' -bench '^BenchmarkHybridRRF$' -benchmem`
to compare sparse, broad, filtered and unmatched text queries.

## Optional indexed hybrid retrieval

For a large table, try a shortlist of 100 hits per index for a page of 10.

```sql
SELECT id, RRF(INDEXED(VECTOR_DISTANCE(embedding, $v), 100),
               WEIGHT(BM25('words', $q), 2)) AS score
FROM articles
ORDER BY score DESC LIMIT 10;
```

The candidate limit accepts an integer from 1 through 65536 or a bound
parameter. Use exactly one vector distance and one BM25 signal in either
order. Wrap either complete signal in `WEIGHT` to tune its contribution.

On a live, unsharded single-file collection with HNSW or IVF-PQ, the engine
takes up to that many vector neighbors and the same number of highest
scoring text matches. It resolves live rows, removes duplicates, applies
filters and reranks both signals within this union before pagination.
The vector lookup precedes the pinned read, so concurrent writes can change
which neighbors are available. Scores and projections use the pinned rows.
BM25 still evaluates matching postings across the corpus.

Results are approximate. A strong combined match can miss both shortlists.
Selective filters or deep offsets can leave a short or empty page. Increase
the budget for better recall or remove `INDEXED` for exact results.
Historical reads, transaction overlays, joins and flat indexes retain the
exact path where supported.

Check `ranking.mode` in `EXPLAIN ANALYZE` for `indexed` or `exact`.
Compare `candidate_limit`, `vector_index_hits` and `candidate_union`
with `vector_distances`, which counts reranking work only.

## Ranking graph bindings

Qualify the vector with its binding and give repeated column names distinct
aliases. The same destination can appear once for each matching path. Filters
apply before ranking and an unmatched optional destination has a null score.
This single-path example works with the default configuration.

```sql
SELECT d.id AS seed, m.id AS target, VECTOR_DISTANCE(m.vec, $q) AS dist
FROM docs d JOIN MATCH (d)-[:CITES]->(m)
WHERE d.pk = 'a' AND m.tenant = 'local'
ORDER BY dist LIMIT 1
```

Joined rows support squared L2 distance (`<->`), negative inner product
(`<#>`) and cosine distance (`<=>`). Scoring evaluates the bound rows
exactly. Standalone ANN queries retain their indexed plans.

## Hybrid ranking over graph results

Use RRF in the SQL projection over graph bindings. Each signal contributes
`1 / (60 + rank)` starting at rank one. Distances rank ascending, similarity
and numeric columns rank descending, and a zero lexical match contributes
nothing. Null signals are skipped. Each path participates independently.

```sql
WITH paths AS (
  MATCH (a)-[:CITES]->(b)
  RETURN a.id AS seed, b.id AS target, b.vec AS vec, b.kind AS kind
)
SELECT target, RRF(VECTOR_DISTANCE(vec, $q), FTS_RANK(kind, 'invoice')) AS score
FROM paths ORDER BY score DESC, target
```

For one row per destination, group the paths before ranking. For a worked
three-signal query see [combine ranking signals](../unified-query-cookbook.md#combine-ranking-signals).
For historical vectors see [semantic drift](../unified-query-cookbook.md#measure-semantic-drift)
and [the Go temporal index](../unified-query-cookbook.md#search-an-index-of-historical-vectors).
