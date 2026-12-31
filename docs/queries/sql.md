# Supported SQL

See the [unified query cookbook](../unified-query-cookbook.md) for worked
examples combining SQL, Cypher, vector ranking, and temporal history.

LibraVDB provides a SQL surface for relational data, vector search, graph
traversal, and temporal snapshots. The dialect is intentionally focused: it
uses familiar PostgreSQL syntax where that syntax maps cleanly to LibraVDB's
storage and execution model, and adds first-class SQL operators for vectors,
graphs, and time.

This page is the public SQL compatibility reference. A statement is listed as
supported only when it is implemented by the executor and covered by the
repository's native SQL tests or the external PostgreSQL-wire compatibility
matrix. PostgreSQL compatibility outside the surface described here should not
be assumed.

Jump to [DDL](#data-definition-language), [writes](#data-manipulation-language),
[SELECT](#select), [CTEs](#common-table-expressions-and-subqueries),
[full text](#full-text-search), [JSON](#json-and-jsonb), [graph SQL](#graph-sql),
[transactions](#transactions-and-session-state), [errors](#structured-sql-errors)
or [compatibility limits](#deliberate-boundaries).

## SQL surfaces

The same SQL execution model is available through two public paths.

| Surface | Typical entry point | Parameter convention | Best suited for |
| --- | --- | --- | --- |
| Native Go SQL | `Database.Query`, `Database.QueryWithParams` | Named `$name` or `@name` parameters | Embedded applications and low-latency in-process queries |
| Native epoch SQL | `EpochTx.Query`, `SQLSession` | Named parameters; transaction-local state | Atomic record and graph changes |
| PostgreSQL wire | `pgwire.NewServer` / `pgwire.Serve` | PostgreSQL positional `$1`, `$2`, … | Existing PostgreSQL drivers and applications |

Native parameters are supplied through `libravdb.QueryParams`. The parameter
map key does not include the `$` or `@` prefix:

```go
rows, err := db.QueryWithParams(ctx, `
    SELECT id, VECTOR_DISTANCE(embedding, $query_vector) AS distance
    FROM documents
    ORDER BY distance
    LIMIT $limit`, libravdb.QueryParams{
    "query_vector": []float32{0.1, 0.2, 0.3},
    "limit":        10,
})
```

Over PostgreSQL wire, use the driver's normal positional parameters:

```sql
SELECT id, VECTOR_DISTANCE(embedding, $1) AS distance
FROM documents
ORDER BY distance
LIMIT $2;
```

Parameters remain typed values. LibraVDB does not implement parameter binding
by interpolating values into SQL text.

### Parameterized JSONB and upserts

Decoded JSON objects may be passed directly as a bound parameter. Use an
explicit `::json` or `::jsonb` cast at the SQL boundary so the parameter has
the document type expected by the statement:

```go
profile := map[string]interface{}{
    "name": "Ada Lovelace",
    "roles": []interface{}{"admin", "owner"},
    "settings": map[string]interface{}{"alerts": true},
}

_, err := db.QueryWithParams(ctx, `
    INSERT INTO people (id, metadata, vector)
    VALUES ($1, $2::jsonb, $3)
    ON CONFLICT (id) DO UPDATE SET
        metadata = EXCLUDED.metadata,
        vector = EXCLUDED.vector`, libravdb.QueryParams{
    "1": "person-1",
    "2": profile,
    "3": []float32{0.1, 0.2, 0.3},
})
```

The same SQL and parameter contract is available through every SDK that uses
the shared `DatabaseQueryWithParams` binding. Python dictionaries, Rust JSON
values, Java maps, and equivalent structured values are serialized by the SDK
binding and decoded once at the common Go boundary. JSON documents remain
JSON values through `INSERT`, `EXCLUDED`, `ON CONFLICT DO UPDATE`,
`RETURNING`, WAL recovery, and reopen. Top-level numeric arrays retain their
existing vector meaning; pass a top-level JSON array as JSON text (for
example, a JSON string or `json.RawMessage`) together with `::jsonb`.

`ON CONFLICT DO NOTHING`, conflict predicates, and expressions over
`EXCLUDED` values use the same typed path. This is the recommended way for an
SDK application to replace a native collection upsert when its record has
nested JSON metadata.

## Client compatibility

The following client paths are part of the supported wire surface for the SQL
features documented here.

| Client or framework | Transport | Supported scope |
| --- | --- | --- |
| Go `database/sql` with pgx | pgwire | Startup, simple and extended queries, prepared statements, DDL, DML, transactions, typed results |
| Direct `pgx` | pgwire | Extended protocol, binary parameters/results, portals, `RETURNING`, vector and JSON values |
| GORM PostgreSQL dialector | pgwire through pgx | Catalog discovery, `AutoMigrate`, typed CRUD, qualified projections, `Raw`, and `VECTOR_AVG` |
| psycopg 3 and psycopg2 | pgwire | Driver startup, parameter binding, DDL/DML, JSONB, catalog access, pipelines, cursors, and savepoints as applicable |
| asyncpg | pgwire | Prepared-statement reuse, batching, portal suspension, pool reset, JSONB, catalog access, and DML |
| SQLAlchemy 2 | pgwire through psycopg | Reflection, ORM relationships, eager loading, PostgreSQL upserts, JSONB expressions, and bulk DML |
| Alembic | pgwire through SQLAlchemy | Catalog comparison and tested migration upgrade/downgrade operations |
| Django PostgreSQL backend | pgwire through psycopg | Migrations, JSONField CRUD/filtering, identity primary keys, and `inspectdb` catalog introspection |

This matrix demonstrates compatibility for the listed operations. It is not a
claim that LibraVDB implements every PostgreSQL extension, system catalog, or
driver-specific feature.

The tested protocol behaviors include repeated prepared execution after schema
changes, batched `executemany`/pipeline writes, suspended portals for bounded
cursor fetches, connection-pool reset, nested savepoints, binary JSONB/vector
values, and typed `Describe` metadata. SQLAlchemy relationship reflection and
eager loading, Alembic migration comparison and execution, GORM schema
discovery/`AutoMigrate`, and Django migration/`inspectdb` flows are supported
for the catalog and SQL operations listed in this page.

## Data definition language

### Tables and column types

`CREATE TABLE` supports ordinary relational tables and tables backed by
LibraVDB collections. The following types are supported in SQL table
definitions and metadata schemas:

| Type family | Examples | Notes |
| --- | --- | --- |
| Text | `TEXT`, `VARCHAR(n)`, `CHAR`, `STRING` | `VARCHAR(n)` length metadata is retained for catalog clients |
| Boolean | `BOOLEAN`, `BOOL` | SQL `TRUE`, `FALSE`, and `NULL` semantics are preserved |
| Integers | `SMALLINT`, `INTEGER`, `INT`, `BIGINT`, serial variants | Integer values retain their PostgreSQL-compatible wire types |
| Floating point | `FLOAT`, `DOUBLE PRECISION` | Scientific notation is accepted and validated |
| Time | `TIMESTAMP`, `TIMESTAMPTZ`, `DATE`, `TIME` | Used by temporal predicates and ordinary metadata columns |
| Identifiers | `UUID` | UUID values are validated and exposed with PostgreSQL UUID metadata |
| Documents | `JSON`, `JSONB` | JSON values are validated, canonicalized, and persisted |
| Vectors | `VECTOR(n)` | The dimension is required and must be positive |

Example:

```sql
CREATE TABLE documents (
    id          TEXT PRIMARY KEY,
    title       TEXT NOT NULL,
    category    TEXT DEFAULT 'general',
    score       FLOAT,
    embedding   VECTOR(384),
    payload     JSONB,
    created_at  TIMESTAMPTZ
);
```

`CREATE TABLE` also supports multiline statements, quoted identifiers, inline
and table-level constraints, named constraints, and the identity/serial forms
used by common PostgreSQL ORMs.

Column defaults use supported literal values and are applied on insert before
`NOT NULL`, `CHECK`, foreign-key, and uniqueness validation. Arbitrary
expression defaults are not part of the current contract.

### Constraints

The supported constraint forms are:

| Constraint | Supported behavior |
| --- | --- |
| `PRIMARY KEY` | Single-column and composite keys; primary-key uniqueness and identity mapping |
| `UNIQUE` | Column and table constraints; composite unique keys |
| `NOT NULL` | Enforced on direct writes, transactions, and epoch overlays |
| `DEFAULT` | Applied before constraint validation |
| `CHECK` | Boolean expressions with SQL three-valued logic |
| `FOREIGN KEY` | Single-column and composite references |
| Referential actions | `CASCADE`, `RESTRICT`, `NO ACTION`, `SET NULL`, and `SET DEFAULT` where the source column definition permits the action |

```sql
CREATE TABLE authors (
    id       TEXT PRIMARY KEY,
    email    TEXT NOT NULL,
    CONSTRAINT authors_email_unique UNIQUE (email),
    name     TEXT NOT NULL
);

CREATE TABLE documents (
    id          TEXT PRIMARY KEY,
    author_id   TEXT NOT NULL,
    score       FLOAT DEFAULT 0,
    CONSTRAINT documents_author_fk
        FOREIGN KEY (author_id) REFERENCES authors(id)
        ON DELETE CASCADE
        ON UPDATE CASCADE,
    CONSTRAINT score_range CHECK (score >= 0 AND score <= 1)
);
```

Constraint metadata is reflected through the virtual PostgreSQL catalog. The
constraint itself is enforced against the authoritative row and transaction
state; catalog metadata is not a separate user-data store.

### Indexes and schema changes

The following DDL is supported:

```sql
CREATE INDEX documents_category_idx ON documents (category);
CREATE UNIQUE INDEX authors_email_idx ON authors (email);

ALTER TABLE documents ADD COLUMN language TEXT DEFAULT 'en';
ALTER TABLE documents DROP COLUMN language;

DROP INDEX documents_category_idx;
DROP TABLE documents;
```

Indexes and column definitions survive close/reopen. Dropping a primary-key or
constrained column is rejected rather than silently invalidating dependent
data. Adding a vector column with `ALTER TABLE` is not supported; create the
table with its vector schema or create a new collection.

JSON path indexes are supported for one extracted path:

```sql
CREATE INDEX documents_active_idx
ON documents (payload#>>'{profile,active}');

SELECT id
FROM documents
WHERE payload#>>'{profile,active}' = 'true';
```

The index definition is durable. Its candidate postings are derived from the
authoritative records and can be rebuilt after reopen; the executor performs a
final JSON predicate check for correctness.

SQL-created ordinary indexes are recorded in the collection declaration and
existing WAL configuration path. They are restored on reopen and remain
distinct from native collection declarations such as `WithIndexedFields`;
dropping a named SQL index does not remove an unrelated native metadata index.

Index declarations are available through the native SQL catalog as well as
pgwire:

```sql
SELECT schemaname, tablename, indexname, tablespace, indexdef
FROM pg_catalog.pg_indexes
WHERE tablename = 'documents'
ORDER BY indexname;
```

`pg_indexes` is a read-only virtual view. Its rows are derived from the
durable primary-key, named-constraint, and `CREATE INDEX` declarations; the
view does not introduce a second index or storage catalog. The native SQL
path accepts both `pg_indexes` and `pg_catalog.pg_indexes`.

### Secondary index planning

For a selective filter on a single column, create an ordinary index and
inspect the query with a representative parameter.

```sql
CREATE INDEX documents_category_idx ON documents (category);
EXPLAIN ANALYZE SELECT id FROM documents WHERE category = $1;
```

Look for `secondary_index_lookup` and `documents_category_idx`. Equality
and `IN` use lookups. Inequalities and `BETWEEN` can use
`secondary_index_range`. The executor can intersect indexes for `AND`
or union candidates for `OR` when every branch has an eligible index.
It checks the complete filter on each candidate before applying pagination.

The planner considers the bound values on each execution. It skips a
posting list larger than the greater of 64 rows and a quarter of the live
rows. A more selective filter can still drive the query. Historical reads,
transactions and pinned read epochs keep their existing visibility paths.

Text lookups can read persisted postings directly. Other comparisons can
build in-memory keys on first use. Small writes refresh those keys
incrementally. If the change history is insufficient, the next lookup
rebuilds them. Compare cold and warm executions using `index_build_rows`
alongside `rows_examined`.

### Composite, covering and partial indexes

```sql
CREATE INDEX public_docs ON documents (category, created_at)
    INCLUDE (title) WHERE visibility = 'public';

EXPLAIN ANALYZE SELECT id, title FROM documents
WHERE visibility = 'public' AND category = $1 AND created_at >= $2
ORDER BY created_at DESC, id LIMIT 10;
```

- **Composite keys** use consecutive columns from the left. Equality and
  `IN` can continue to the next key. A range, including `BETWEEN`, ends
  the usable prefix. Filtering only on `created_at` cannot drive this index.
- **Covering reads** can return an explicit projection from the cached
  index when every filter, projection and sort column is available. The
  cache can hold the ID, keys, included columns and partial filter column.
  `INCLUDE` adds payload without changing key order. Selecting another
  column requires a row fetch. Sorting and pagination still apply.
- **Partial indexes** accept one `WHERE` condition on a scalar column
  using `= literal`, `IS NULL` or `IS NOT NULL`. Bind parameters in
  the query. The planner checks the condition again on every execution.
  Equality requires a matching value and type. A comparison on the same
  column implies `IS NOT NULL`. Omitting the visibility filter above
  prevents use of the partial index.

These plans apply to selective live conjunctions on ordinary non-unique
indexes. OR, transaction and historical queries retain their existing
plans. The planner prefers longer prefixes, then coverage, then a proven
partial condition. It rechecks every candidate and can fall back to a
scan for dense matches or large IN combinations.

Look for `index_key_columns`, `covering_index` and `partial_index` in
the plan. Zero and false values are omitted. The first lookup builds
sorted keys in memory. Writes, reopening, a different prefix length or
comparison type, and adding coverage to a keys-only cache can trigger a
rebuild. Check `index_build_rows` separately from `rows_examined`.

Index definitions survive reopen and appear in `pg_indexes`. Drop
dependent indexes before dropping a column. Databases with INCLUDE or
partial declarations require a reader supporting the 1.6.74 declaration
extension. Drop those indexes before downgrading.

### Expression indexes

Use the same function on the column and the search term for case-insensitive
identifier lookup. LOWER and UPPER use the SQL evaluator's Unicode mappings.

```sql
CREATE INDEX by_title ON documents (LOWER(title));
EXPLAIN ANALYZE SELECT id FROM documents WHERE LOWER(title) = LOWER($q);
```

A non-unique index can cover LOWER, UPPER or single-argument TRIM on a
text metadata column. The function must match the declaration. For example,
`LOWER(title) = 'API'` leaves the literal uppercase. A raw title lookup
needs its own index. Selective equality can drive a single-table live read,
including an AND filter. The complete predicate is checked before pagination.
The declaration survives reopen and the first lookup builds in-memory keys.
Drop the index before dropping its column.

### Trigram and fuzzy search

```sql
CREATE INDEX symbol_grams ON symbols (TRIGRAM(name));
SELECT id, name, TRIGRAM_SIMILARITY(name, $q) AS score
FROM symbols WHERE TRIGRAM_SIMILARITY(name, $q) >= 0.3
ORDER BY score DESC, id LIMIT 20;
```

The score is the number of shared distinct trigrams divided by the number
in either string. Text is lowercased and padded with two leading spaces
and one trailing space. Punctuation and internal spaces count. An empty
input scores zero. A positive threshold (`>` or `>=`) can use the index
on live reads. Dense postings and zero thresholds use scans. The first
probe after reopen or writes rebuilds the in-memory postings.

`FUZZY_MATCH(name, $q, 0.3)` checks the same score inclusively. The
threshold defaults to 0.3 and must be in [0, 1]. For edit counts use
`LEVENSHTEIN(name, $q) <= 2`. It counts case-sensitive Unicode character
insertions, deletions and substitutions and rejects more than 16 million
comparison cells after trimming common ends. Both predicates scan.
All three functions propagate NULL.

## Data manipulation language

### INSERT

Single-row, multi-row, and parameterized inserts are supported:

```sql
INSERT INTO authors (id, email, name)
VALUES ('a1', 'ada@example.com', 'Ada');

INSERT INTO authors (id, email, name)
VALUES
    ('a2', 'grace@example.com', 'Grace'),
    ('a3', 'alan@example.com', 'Alan');

INSERT INTO documents (id, author_id, title, embedding)
VALUES ($1, $2, $3, $4);
```

String literals may contain commas and escaped quotes in multi-row values. JSON
and JSONB literals are parsed as one value even when they contain nested commas.

### UPDATE

Updates support predicates, arithmetic, casts, `CASE`, `NULLIF`, bit shifts,
concatenation, and boolean expressions:

```sql
UPDATE documents
SET title = title || ' (reviewed)',
    score = CASE WHEN score < 1 THEN score + 0.1 ELSE score END
WHERE id = 'd1';

UPDATE task_flags
SET completed = NOT completed
WHERE id = 'd2';
```

Unary boolean expressions are available in `SET` expressions as well as
predicates.

JSONB mutation functions are also valid in `UPDATE SET` expressions. The
mutation is evaluated against each visible row and committed through the same
atomic transaction path as other updates; a parameter may supply the JSON
replacement value:

```sql
UPDATE people
SET metadata = jsonb_set(metadata, '{career}', '[]'::jsonb, true)
WHERE jsonb_typeof(metadata->'career') = 'string';

UPDATE people
SET metadata = jsonb_set(metadata, '{skills}', $1::jsonb, true)
WHERE id = $2;
```

`jsonb_set`, `json_set`, `jsonb_insert`, and `json_insert` preserve the JSON
document shape through native Go SQL, epoch transactions, pgwire, WAL
recovery, and reopen. JSON-aware predicates in the `WHERE` clause use the
same decoded document evaluator as JSON projections.

### DELETE

```sql
DELETE FROM documents
WHERE category = 'temporary';
```

Deletes enforce referential actions and update graph identity state when a row
is graph-backed.

### `RETURNING`

`RETURNING` is supported for `INSERT`, `UPDATE`, `DELETE`, and upsert forms.
Explicit projections preserve the requested order; `RETURNING *` uses the
table's deterministic schema order.

```sql
INSERT INTO documents (id, title)
VALUES ('d1', 'First document')
RETURNING id, title;

UPDATE documents
SET title = 'Updated document'
WHERE id = 'd1'
RETURNING *;

DELETE FROM documents
WHERE id = 'd1'
RETURNING id, title;
```

### Upserts and conflict actions

Supported conflict targets include a column list and a named unique
constraint. Both `DO UPDATE` and `DO NOTHING` are supported, including
`EXCLUDED`, expressions, casts, `CASE`, `WHERE`, and `RETURNING`.

```sql
INSERT INTO authors (id, email, name)
VALUES ('a1', 'ada@example.com', 'Ada Lovelace')
ON CONFLICT ON CONSTRAINT authors_email_unique DO UPDATE
SET name = EXCLUDED.name
RETURNING id, name;

INSERT INTO authors (id, email, name)
VALUES ('a1', 'ada@example.com', 'ignored')
ON CONFLICT (id) DO NOTHING;

INSERT INTO authors (id, email, name)
VALUES ('a2', 'ada@example.com', 'Ada Byron')
ON CONFLICT ON CONSTRAINT authors_email_unique DO UPDATE
SET name = EXCLUDED.name
WHERE authors.name <> EXCLUDED.name;
```

The named constraint example uses unique-constraint metadata that PostgreSQL
clients expect. Foreign-key constraints are not conflict targets.

### `INSERT ... SELECT`

```sql
INSERT INTO document_archive (id, title)
SELECT id, title
FROM documents
WHERE category = 'archived';
```

The source query is evaluated before the target writes are applied.

For a native handle scoped to one epoch, see [transaction-bound prepared handles](../api/go.md#transaction-bound-prepared-handles).

### SQL prepared statements

SQL-level prepared statements are connection-local and are separate from the
wire protocol's `Parse`/`Bind`/`Execute` messages. They are supported by the
native SQL session and pgwire paths:

```sql
PREPARE bump AS
    INSERT INTO prepared_rows (id, value)
    VALUES ($1, $2)
    ON CONFLICT (id) DO UPDATE
    SET value = prepared_rows.value + EXCLUDED.value;

EXECUTE bump('p1', 4);
DEALLOCATE bump;
```

`DEALLOCATE ALL` clears SQL-level prepared statements and connection-local
portals. Extended-protocol prepared statements support typed parameters,
statement reuse, `Describe`, and portal execution independently of this SQL
syntax.

### Physical plan reuse and SQL metrics

The database maintains a bounded cache of compiled physical plans for ordinary
relational `SELECT` statements whose plan contains no request-bound parameter
values or virtual execution state. Cache entries are keyed by SQL text and the
catalog generation used during binding. Creating or altering a table publishes
a new immutable catalog generation, which makes older entries ineligible
immediately; the old plan is never used against the new schema.

Parameterized statements remain fully supported. Common scalar `WHERE`
parameters are rebound into cached predicate slots, so repeated prepared reads
reuse the physical plan without carrying stale values between executions.
More complex parameterized virtual, aggregate, graph, and vector shapes still
bind and optimize per execution until they have equivalent explicit slots.

Native applications can read cumulative, concurrency-safe SQL counters:

```go
stats := db.SQLStats()
fmt.Println(stats.Queries, stats.PlanCacheHits, stats.LastExecutionNanos)
db.ResetSQLStats()
```

The same snapshot is available to SQL and pgwire clients as a JSONB scalar:

```sql
SELECT LIBRAVDB_SQL_STATS();
```

The JSON object includes `queries`, `errors`, `plan_cache_hits`,
`plan_cache_misses`, `total_execution_nanos`, `last_execution_nanos`,
`rows_returned`, `rows_examined`, `graph_expansions`, and `index_hits`.
Counters are process-local observability state; they are not persisted in WAL
or included in temporal snapshots. The external PostgreSQL compatibility
harness verifies scalar parameter-slot reuse through native `QueryWithParams`
and pgx-backed `database/sql`, catalog-generation invalidation after
`ALTER TABLE`, and JSONB stats retrieval over pgwire.

### EXPLAIN ANALYZE

Prefix a single read with `EXPLAIN ANALYZE` to execute it once and return one
JSONB column named `libravdb_explain`. The same syntax works through native
SQL, prepared statements and PostgreSQL wire clients. Analysis performs the
work of the read, including any cache warming. It rejects writes.

```sql
EXPLAIN ANALYZE SELECT id FROM documents WHERE id = $1;

EXPLAIN ANALYZE
SELECT id FROM documents
WHERE category = 'graph'
ORDER BY title, id
LIMIT 10;
```

For an existing ID, a primary-key lookup can produce this report. Timings
and cache reuse depend on the run.

```json
{
  "strategy": "primary_key_lookup",
  "collection": "documents",
  "index": "PRIMARY",
  "rows_examined": 1,
  "rows_returned": 1,
  "actual_rows": 1,
  "index_hits": 1,
  "predicate_rejections": 0,
  "graph_expansions": 0,
  "execution_time_ns": 4200,
  "plan_reused": true
}
```

| Field | Meaning |
| --- | --- |
| `strategy` | Outer execution path, such as `table_scan`, `primary_key_lookup`, `metadata_count`, `join`, `aggregate`, `bm25` or `reciprocal_rank_fusion` |
| `collection`, `index` | Source collection and index name when identified |
| `indexes` | Secondary indexes used for candidate selection, including intersections and unions |
| `index_build_rows` | Rows read to build secondary keys, reported separately from candidate visits |
| `rows_examined` | Instrumented record visits and key probes, including repeated work. A missing primary key still costs a probe. Internal vector index visits are excluded. |
| `rows_returned`, `actual_rows` | Inner query result count after pagination. Both fields have the same value. |
| `index_hits` | Indexed probes reported by the executor, including misses |
| `predicate_rejections` | Rejections recorded by instrumented filters, excluding rows discarded by pagination |
| `sort` | `full` or `bounded_top_k` for ordinary ordered table reads |
| `snapshot_lsn` | Resolved snapshot when reported by the read path |
| `execution_time_ns` | Elapsed time for the inner statement, including planning or cache lookup |
| `plan_reused` | Whether an eligible plan was reused during the read |

A small `rows_returned` with a large `rows_examined` can indicate a scan.
A bounded sort retains a page window but can still examine every qualifying
row. An unfiltered live `COUNT(*)` can read a maintained count without visiting
any records. The database records one SQL statistics sample for the inner
work. The report itself does not add a returned row to those statistics.

For BM25 and reciprocal rank fusion, `ranking` reports `mode`, `time_ns`,
`postings_examined` before prefix deduplication, and `bm25_candidates` after
filtering. Vector signals also contribute `vector_candidates` and
`vector_distances`. Current BM25 plus vector fusion is exact. When present,
`window_buffer_bytes` measures the backing arrays retained for fusion windows.
It excludes posting maps, row data and other allocations.

#### Graph queries

```sql
EXPLAIN ANALYZE
SELECT DISTINCT src.id
FROM people AS src
JOIN MATCH (src)-[]->(shared)
JOIN MATCH (origin)-[]->(shared)
WHERE origin.id = $1
  AND src.id <> $1;
```

Graph plans retain their strategy, optional starting `anchor`, traversal
count in `graph_expansions` and any grouped `stages`. See the
[graph cookbook](graph.md) for grouped and mixed queries that also support
plain `EXPLAIN`. Ordinary relational queries require `ANALYZE`.

### `COPY` over PostgreSQL wire

The pgwire server supports `COPY FROM STDIN` and `COPY TO STDOUT` for supported
tables, including text and CSV forms, CSV headers, explicit columns, and
transaction/epoch staging. This is a wire-protocol capability; the native
in-process SQL API uses `INSERT` or the collection batch APIs instead.

```sql
COPY documents (id, title) FROM STDIN WITH (FORMAT csv, HEADER true);
COPY documents (id, title) TO STDOUT WITH (FORMAT csv, HEADER true);
```

## SELECT

### Projection, aliases, ordering, and pagination

```sql
SELECT d.id,
       d.title AS document_title,
       d.category
FROM documents AS d
WHERE d.category = 'graph'
ORDER BY d.title ASC, d.id ASC
OFFSET 10
LIMIT 20;
```

Supported query features include qualified identifiers, aliases, `SELECT *`,
scalar expressions, deterministic ordering, `OFFSET`, and `LIMIT`. `ORDER BY`
may refer to a projected alias. With multiple keys, each key breaks ties from
the preceding keys and has its own direction. Compound sorts place NULLs last
for ascending keys and first for descending keys. For stable pages, include a
unique final key such as `id`.

```sql
SELECT id, title AS label
FROM documents
ORDER BY category ASC, label DESC, id ASC
LIMIT 20 OFFSET 10;
```

Here `category` is a sort key only. The result contains `id` and `label`.
A literal or bound `LIMIT 0` returns the selected columns with no rows.
Omitting `LIMIT` returns all qualifying rows after the offset.

### Random sampling

Use `ORDER BY RANDOM() LIMIT $k` to sample rows without replacement.
Bind `$k` to a nonnegative integer. PostgreSQL clients can use `$1`.

```sql
SELECT id, title
FROM documents
WHERE category = 'graph'
ORDER BY RANDOM()
LIMIT $k;
```

The filter determines the population. A limit of zero returns no rows.
If fewer than `$k` rows qualify, the query returns all of them in random
order. Omit the limit for a full shuffle. Each execution draws a fresh
sample, even with a prepared statement. Separate executions can overlap,
so `OFFSET` does not provide stable pages.

For a plain single-table read with a limit, the engine scans eligible
rows once and keeps at most `$k` candidates in a reservoir. A final shuffle
randomizes their order. `DISTINCT` requires deduplication before sampling.
Complex expressions and transaction overlays can materialize additional
rows. A snapshot fixes the eligible data while the draw remains random.

### Repeatable sampling

Give `RANDOM` a seed in the ORDER BY clause to reproduce a sample. For
example, compare retrieval settings against the same 100 document IDs.

```sql
SELECT id, title
FROM documents
WHERE category = 'graph'
ORDER BY RANDOM(42)
LIMIT 100;
```

Bind a seed with `ORDER BY RANDOM($seed)` or PostgreSQL `RANDOM($1)`.
Zero is a valid seed. Use a nonnegative integer through 9223372036854775807.
For JSON clients use integers through 9007199254740991 to avoid rounding.
The seeded form is a single-table ordering expression. Scalar `RANDOM()`
and unseeded sampling still draw fresh values.

The engine computes a stable priority from the seed and each row ID.
Ties use the row ID. The same qualifying IDs give the same order across
insert orders, restarts and `VACUUM`. `DESC` reverses it. For the next
page keep the seed and add `OFFSET 100`. Inserts, deletes and changes to
filter membership can move page boundaries. Use the same retained
`AS OF LSN` for each page to keep the data fixed across writes.

Computing a priority for every eligible ID adds CPU work compared with
unseeded reservoir sampling. A plain limited scan visits the population
once and retains at most
`LIMIT + OFFSET` candidates. A full shuffle, scalar expressions, DISTINCT
and transaction overlays can materialize additional rows. For DISTINCT,
the lowest row ID represents each projected value before ranking.
`EXPLAIN ANALYZE` reports `repeatable_sample` for the seeded scan.

### Predicates and scalar expressions

The relational predicate surface includes:

| Category | Supported forms |
| --- | --- |
| Comparisons | `=`, `<>`, `!=`, `<`, `<=`, `>`, `>=` |
| Boolean logic | `AND`, `OR`, `NOT` with SQL NULL behavior |
| Membership | `IN`, `NOT IN` where supported by the expression context |
| Ranges | Inclusive `BETWEEN` and `NOT BETWEEN` forms used by the SQL executor |
| Null tests | `IS NULL`, `IS NOT NULL` |
| Text matching | `LIKE`, `ILIKE` |
| Expressions | Arithmetic, concatenation `||`, bit shifts `<<` and `>>`, casts, `CASE`, `COALESCE`, `NULLIF`, `NOW()` |

```sql
SELECT id
FROM documents
WHERE category IN ('graph', 'vector')
  AND score BETWEEN 0.2 AND 0.8
  AND title ILIKE '%search%'
  AND payload IS NOT NULL
ORDER BY id;
```

Use scalar expressions in projections, filters, join conditions, grouping
filters (`HAVING`), and sort keys. Sort keys can use columns omitted from the
result. Supply `$query` as a bound text parameter.

```sql
SELECT id, name, COALESCE(docstring, '') AS description
FROM nodes
WHERE LOWER(name) = LOWER($query)
ORDER BY LENGTH(name), id
LIMIT 20;
```

| Function | Behavior |
| --- | --- |
| `RANDOM()` | A fresh pseudorandom floating-point value in `[0, 1)` per evaluation |
| `LOWER(text)`, `UPPER(text)` | Unicode case conversion |
| `LENGTH(text)` | Number of Unicode code points |
| `TRIM(text [, characters])` | Remove spaces or any of the supplied characters from both ends |
| `SUBSTR(text, start [, count])`, `SUBSTRING(...)` | One-based character positions, with a nonnegative count |
| `REPLACE(text, old, new)` | Replace all occurrences of a nonempty string |
| `ABS(n)`, `FLOOR(n)`, `CEIL(n)` | Absolute value and rounding down or up |
| `ROUND(n [, digits])` | Round to decimal places, with ties away from zero |
| `COALESCE(a, ...)`, `NULLIF(a, b)` | First non-null argument, or null when two arguments compare equal, respectively |

`CASE` and `COALESCE` skip unused branches. Text and numeric functions
propagate SQL `NULL`. Only a true predicate selects a row. For example,
`NOT (LOWER(name) = 'login')` excludes rows where `name` is null.

```sql
UPDATE nodes
SET name = TRIM(name), docstring = COALESCE(docstring, '')
WHERE id = $id AND LOWER(kind) = 'class';

DELETE FROM nodes
WHERE id = $id AND LOWER(kind) = 'obsolete';
```

Each assignment reads the original row. The engine evaluates all matching
rows and assignments before staging changes. An exact `id` equality can
restrict a live single-table lookup. Filtering by `LOWER(name)` alone
scans the input, so use an ID condition when one is available.

The same predicates and pagination clauses accept typed parameters:

```sql
SELECT id
FROM documents
WHERE category IN ($category_a, $category_b)
  AND score BETWEEN $minimum_score AND $maximum_score
ORDER BY id
OFFSET $skip
LIMIT $take;
```

`LIKE` is case-sensitive. `ILIKE` uses the supported case-folded comparison.
SQL `NULL` is distinct from empty strings, JSON literal `null`, and zero
values.

### Joins

Relational inner, left, right, full, cross, and chained joins are supported:

```sql
SELECT d.id, a.name AS author_name
FROM documents AS d
JOIN authors AS a ON a.id = d.author_id
WHERE a.name = 'Ada'
ORDER BY d.id;

SELECT a.id, d.title
FROM authors AS a
LEFT JOIN documents AS d ON d.author_id = a.id
ORDER BY a.id, d.id;
```

Unmatched sides of outer joins are returned as SQL `NULL`. Derived relations
may be used as join sources where their correlation and join direction are
supported. Correlated `RIGHT JOIN` and `FULL JOIN` against a derived relation
are rejected because their unmatched-side semantics require a stable
right-side relation; use `INNER`, `LEFT`, or `CROSS JOIN` for those correlated
forms.

### DISTINCT and set operations

```sql
SELECT DISTINCT category
FROM documents
ORDER BY category;

SELECT id FROM documents WHERE category = 'graph'
UNION ALL
SELECT id FROM documents WHERE score > 0.9;
```

`UNION`, `UNION ALL`, `INTERSECT`, `INTERSECT ALL`, `EXCEPT`, and `EXCEPT ALL`
are supported. Distinct operations compare the complete projected row.

### Aggregation

The standard scalar aggregates are `COUNT`, `SUM`, `AVG`, `MIN`, and `MAX`.
Grouped aggregation preserves aliases and supports `HAVING`, aggregate ordering,
and expressions over aggregate results:

```sql
SELECT category,
       COUNT(*) AS document_count,
       AVG(score) AS average_score
FROM documents
GROUP BY category
HAVING COUNT(*) > 1
ORDER BY document_count DESC;
```

Aggregate arguments may be parameters, and aggregate results may participate
in arithmetic expressions:

```sql
SELECT namespace,
       SUM(alpha) / SUM(alpha + beta) AS beta_mean,
       MIN($admission_threshold) AS admission_threshold
FROM context_transitions
GROUP BY namespace;
```

The collection aggregates `ARRAY_AGG` and `STRING_AGG` are also supported.
`ARRAY_AGG` preserves SQL NULL elements; `STRING_AGG` skips NULL inputs and
returns SQL `NULL` for an empty input.

```sql
SELECT category,
       ARRAY_AGG(title) AS titles,
       STRING_AGG(title, ' | ') AS title_list
FROM documents
GROUP BY category
ORDER BY category;
```

`VECTOR_AVG` computes a component-wise centroid for non-NULL vectors and
returns a PostgreSQL-compatible float array result:

```sql
SELECT VECTOR_AVG(embedding) AS centroid
FROM documents
WHERE category = 'graph';
```

Ordered-set aggregates `PERCENTILE_CONT`, `PERCENTILE_DISC`, and `MODE` are
supported with `WITHIN GROUP (ORDER BY ...)` for scalar and grouped queries.

```sql
SELECT PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY score) AS p50,
       PERCENTILE_DISC(0.5) WITHIN GROUP (ORDER BY score) AS median_value,
       MODE() WITHIN GROUP (ORDER BY category) AS most_common_category
FROM documents;
```

### Window functions

The following ranking and offset window functions are supported:

`ROW_NUMBER`, `RANK`, `DENSE_RANK`, `PERCENT_RANK`, `CUME_DIST`, `NTILE`,
`LAG`, and `LEAD`.

Aggregate windows support `COUNT`, `SUM`, `AVG`, `MIN`, and `MAX`. Windows may
use multiple `PARTITION BY` and `ORDER BY` expressions, `ASC`/`DESC`, explicit
`NULLS FIRST`/`NULLS LAST`, named `WINDOW` definitions, and supported `ROWS` or
`RANGE` frames. `RANGE` offsets are supported for one numeric ordering
expression; multi-key or nonnumeric offset frames are rejected explicitly.

```sql
SELECT id,
       category,
       score,
       ROW_NUMBER() OVER (
           PARTITION BY category
           ORDER BY score DESC, id
       ) AS category_rank,
       LAG(score) OVER (
           PARTITION BY category
           ORDER BY score
       ) AS previous_score
FROM documents
ORDER BY id;
```

Window expressions may also be evaluated over grouped aggregate results:

```sql
SELECT category,
       COUNT(*) AS document_count,
       ROW_NUMBER() OVER (
           ORDER BY COUNT(*) DESC, category ASC
       ) AS category_rank
FROM documents
GROUP BY category
ORDER BY category;
```

Ordered-set aggregates are not currently ordinary window functions; use them
as grouped or scalar aggregates.

## Common table expressions and subqueries

### Non-recursive CTEs

CTEs are query-local relations. They do not create collections, write catalog
metadata, or generate user-data WAL records.

```sql
WITH recent AS (
    SELECT id, author_id
    FROM documents
    WHERE created_at >= $cutoff
), selected_authors AS (
    SELECT a.id, a.name
    FROM authors AS a
    JOIN recent AS r ON r.author_id = a.id
)
SELECT id, name
FROM selected_authors
ORDER BY id;
```

CTEs are resolved in declaration order. A temporal relation and a bounded
input limit may appear inside a CTE:

```sql
WITH bounded AS (
    SELECT namespace, alpha, beta
    FROM context_transitions AS OF TIMESTAMP $end
    WHERE namespace = $namespace
    ORDER BY id
    LIMIT $input_limit
)
SELECT namespace,
       SUM(alpha) / SUM(alpha + beta) AS beta_mean
FROM bounded
GROUP BY namespace
LIMIT $output_limit;
```

The inner `LIMIT` is applied while materializing the CTE input, before the
outer aggregation.

### Recursive CTEs

Bounded recursive CTE evaluation is supported:

```sql
WITH RECURSIVE tree AS (
    SELECT id, parent_id
    FROM tree_nodes
    WHERE id = 'root'
  UNION ALL
    SELECT child.id, child.parent_id
    FROM tree_nodes AS child
    JOIN tree ON child.parent_id = tree.id
)
SELECT id
FROM tree
ORDER BY id;
```

Evaluation stops when an iteration produces no rows and is protected by the
session recursion limit. The default and maximum recursion limits are finite;
unbounded recursive workloads are not supported.

### Membership, existence, scalar, and derived subqueries

```sql
SELECT d.id
FROM documents AS d
WHERE d.author_id IN (
    SELECT a.id FROM authors AS a WHERE a.name = 'Ada'
);

SELECT d.id,
       (SELECT a.name
        FROM authors AS a
        WHERE a.id = d.author_id
        LIMIT 1) AS author_name
FROM documents AS d;

SELECT r.id, r.category
FROM (
    SELECT id, category
    FROM documents
    WHERE score > 0.8
) AS r
ORDER BY r.id;
```

Correlated predicates retain their outer alias scope. Scalar subqueries return
SQL `NULL` when no row matches; `COUNT` over an empty input returns zero while
the other scalar aggregates return SQL `NULL`.

## Vector search

See [vector operators, ordering and rank fusion](vector.md).

## Multimodal query composition

Relational predicates can select graph anchors before traversal, and the
result can be ranked by vector distance, lexical relevance, or graph
centrality in one query:

```sql
SELECT d.title,
       VECTOR_DISTANCE(d.embedding, $query_vector) AS distance
FROM documents AS d
JOIN authors AS a ON a.id = d.author_id
JOIN MATCH (d)-[:RELATES]->(target)
WHERE a.name = $author
ORDER BY distance, d.id
LIMIT 10;
```

The same query can use a unified reciprocal-rank score:

```sql
SELECT d.id,
       RRF(
           VECTOR_DISTANCE(d.embedding, $query_vector),
           FTS_RANK(d.content, $text_query),
           GRAPH_CENTRALITY(d)
       ) AS unified_relevance
FROM documents AS d
WHERE MATCH (d)<-[:CITES]-(reference)
ORDER BY unified_relevance DESC
LIMIT 10;
```

Temporal forms of these queries use the same resolved snapshot for the
relational row, vector value, and graph adjacency.

## Full-text search

The supported full-text subset includes `to_tsvector`, `to_tsquery`,
`plainto_tsquery`, `phraseto_tsquery`, `websearch_to_tsquery`, the `@@`
operator, and `ts_rank`/`FTS_RANK` scoring.

```sql
SELECT id,
       ts_rank(
           to_tsvector('english', content),
           plainto_tsquery('english', $query)
       ) AS rank
FROM documents
WHERE to_tsvector('english', content) @@
      plainto_tsquery('english', $query)
ORDER BY rank DESC;
```

These functions score tokens and positions at scan time.

### Persistent BM25 search

Create a named index on one or more text columns in a regular or graph
table. The engine indexes existing rows and maintains the index on writes.

```sql
CREATE INDEX symbols ON nodes USING BM25
    (name, qualified_name, docstring, signature)
    WITH (tokenizer = 'identifier', weights = '[20,5,1,2]');

SELECT id, name, bm25('symbols', $q) AS score
FROM nodes
WHERE kind IN ('func', 'class') AND language IN ('go', 'ts')
ORDER BY score DESC
LIMIT 10 OFFSET 0;
```

Bind `$q` to `auth` for an exact token or `"auth"* OR "login"*` for two
prefixes. Whitespace, `OR` and `|` separate alternatives. Both `auth*` and
`auth:*` match prefixes. Quotes around individual terms are optional.
Boolean operators are case-insensitive. Bind the whole expression as one
query string, for example `(auth* OR login) AND service NOT deprecated`.
`NOT` (`!`) binds first, then `AND` (`&`), then `OR` (`|`). A term followed
by NOT implies AND NOT. Parentheses override precedence. Quote a single
operator word such as `"and"` to search for it literally. Quoting several
words requires a [phrase match](#phrases-and-proximity).

Each distinct positive term in a satisfied branch scores once. Exclusions
never add points. A pure exclusion such as `NOT deprecated` considers
the full visible corpus and returns matching rows with score zero.
Boolean expressions allow up to 512 tokens and 64 nesting levels.
Unbalanced groups and missing operands return errors.

- The default `simple` tokenizer lowercases words made of Unicode letters,
  digits and underscores. The `identifier` tokenizer also indexes components
  at underscore, case, acronym and digit boundaries. For example,
  `HTTPAuth2_token` matches `httpauth2_token`, `http`, `auth`, `2` and `token`.
  The components add no extra document length.
- Weights follow column order and default to one per column. Supply a JSON
  array of nonnegative numbers with at least one positive value. Zero skips
  the field. The example gives a name occurrence 20 times the term frequency
  of a docstring occurrence before BM25 saturation.
- Scores sum positive BM25 contributions with `k1 = 1.2` and `b = 0.75`.
  For each prefix, a row contributes its strongest matching spelling once.
  Corpus statistics include all visible rows before filtering.
- A single BM25 projection selects matching rows. Results default to highest
  score first with ties broken by ascending ID. Use the score alias for
  explicit ordering. Filters apply before pagination.

### Phrases and proximity

Use the same BM25 index and bind a query string to `$q`.

```sql
SELECT id, name, BM25('symbols', $q) AS score
FROM nodes ORDER BY score DESC LIMIT 10;
```

| Value of `$q` | Matching text |
| --- | --- |
| `"token cache"` | Adjacent tokens in order, including `Token, cache` |
| `"token cache"~1` | Also `token local cache`, in order |
| `token NEAR/1 cache` | Also `cache local token`, in either order |
| `("token cache" OR session NEAR/2 store) NOT deprecated` | Either match with a Boolean exclusion |

The gap counts intervening tokens within a single indexed column. For
an ordered phrase it is the total across the whole phrase. A gap of zero
requires adjacency. NEAR/N takes two exact words and binds before NOT,
AND and OR. Use nonnegative integers up to 4294967295. A quoted phrase
can contain up to 64 words. Boolean words inside quotes are literal.
Single-word prefix searches such as `"auth"*` still work.

Identifiers and their components occupy the same position. For example,
`"auth token"` matches `HTTPAuth token` but `"http auth"` does not match
`HTTPAuth` alone. Repeated words require distinct token positions.

BM25 scores a phrase or proximity expression as one unit. Document
frequency counts matching rows. Each qualifying start contributes its
column weight once, even if multiple endings fit. Overlapping starts
count separately. The same rules apply to BM25 inside RRF.

Positions take additional memory and checkpoint space. Older frequency-only
checkpoints rebuild from stored rows when loaded. The next checkpoint
persists the positions. No DDL changes are required. If an application
previously quoted multiple words to find alternatives, remove the quotes
or use explicit OR to preserve that behavior.

### Highlighting and snippets

Use these projections on a single table with an explicit column list.
For example, given a BM25 index named `words` on `articles.body`:

```sql
SELECT id, HIGHLIGHT(body, $q, '[', ']') AS marked,
       SNIPPET(body, $q, 150) AS excerpt,
       MATCH_OFFSETS(body, $q) AS spans,
       BM25('words', $q) AS score
FROM articles ORDER BY score DESC LIMIT 10;
```

For the text `π login token today` and query `"login token"`, the marked
text is `π [login] [token] today`. The offsets are `[[2,7],[8,13]]`.

| Projection | Result |
| --- | --- |
| `HIGHLIGHT(column, query [, opening, closing])` | Original text with each matching token wrapped in markers |
| `SNIPPET(column, query, length [, opening, closing])` | A passage of up to `length` source characters with markers and an ellipsis at each truncated end |
| `MATCH_OFFSETS(column, query)` | Ordered pairs of zero-based start and exclusive end positions in the original text |

Lengths and positions count Unicode code points. In JavaScript, use
`Array.from(text)` before slicing by these positions. Length must be a positive
32-bit integer. The query, length and markers accept literals or bound
parameters. Both markers default to `<mark>` and `</mark>`. Pass two empty
strings for plain text. Source text is preserved verbatim, including any
HTML. For untrusted content, use offsets to create escaped text nodes.

Snippets favor the most complete matching tokens in a window, breaking ties
by the shortest span and then earliest occurrence. A token longer than the
window can be clipped. Without matches, highlighting returns the input,
snippets start at the beginning and offsets are empty. NULL input yields NULL.

These functions also work without a score projection. They do not filter
rows. Standalone matching recognizes identifiers such as `HTTPAuthHandler`
and marks the whole identifier for a component match. With BM25 or a BM25
signal in RRF, the first BM25 index supplies the tokenizer. Using the same
query allows Boolean conditions to match across indexed fields. Phrases
and proximity matches stay within one field. Only participating tokens
in satisfied positive branches receive markers. The engine reads original
text for rendering and needs no separate file or index rebuild.

### Hybrid retrieval with BM25

For hybrid retrieval, use BM25 as a signal in reciprocal rank fusion.
Rows without a lexical match can still rank through other signals.

```sql
SELECT id, RRF(VECTOR_DISTANCE(embedding, $v), BM25('symbols', $q)) AS rank
FROM nodes ORDER BY rank DESC LIMIT 10;
```

Index declarations and postings live in the database file. Recovery checks
the checkpoint and replays subsequent writes. Missing or invalid posting
images are rebuilt from stored rows. Historical and transactional queries
recompute scores from visible rows using the current index definition.
These reads can cost a full scan. Indexes also consume memory and checkpoint
space and add work to writes. Use `DROP INDEX symbols` and recreate the index
to change its weights or tokenizer. Upgrade all writers before creating
BM25 indexes.

Run `go test ./libravdb -run '^$' -bench '^BenchmarkBM25' -benchmem`
to measure selective and broad queries and the cost of indexing 1,000 rows.

## JSON and JSONB

JSON and JSONB values are validated at write time, canonicalized, and retained
through transactions, WAL recovery, close/reopen, and temporal views.

JSON execution uses LibraVDB's native ApexJSON tape for parsing, path
navigation, graph-edge property predicates, and result serialization. Values
are materialized only where the SQL/API contract requires owned Go values; the
SQL result shape, JSONB null behavior, and pgwire encodings remain unchanged.

### Extraction and predicates

```sql
SELECT payload->>'name' AS name,
       payload->'profile'->>'active' AS active
FROM documents
WHERE id = 'd1';

SELECT id
FROM documents
WHERE payload @> '{"roles":["admin"]}'::jsonb;

SELECT id
FROM documents
WHERE payload ? 'profile';

SELECT id
FROM documents
WHERE payload ?| ARRAY['profile', 'missing'];
```

The supported operators include `->`, `->>`, `#>`, `#>>`, `@>`, `<@`, `?`,
`?|`, `?&`, `@?`, `@@`, `#-`, and JSONB concatenation `||`. Array indexing and
typed parameter operands are supported:

```sql
SELECT payload->'roles'->>0 AS first_role
FROM documents
WHERE payload#>>$path = $value;
```

JSONPath supports root/member paths, array wildcards and indices, recursive
descent, strict/lax prefixes, scalar comparisons, and filter expressions such
as `? (@.active == true)`. `@?` preserves error-suppressing existence
behavior; strict `@@` evaluation reports missing-path errors.

### JSON functions

The supported function families include:

- `jsonb_array_elements`, `jsonb_array_elements_text`
- `jsonb_each`, `jsonb_each_text`, `jsonb_object_keys`
- `jsonb_to_record`, `jsonb_to_recordset`
- `jsonb_populate_record`, `jsonb_populate_recordset`
- `jsonb_array_length`, `jsonb_typeof`
- `jsonb_set`, `jsonb_insert`
- `jsonb_build_object`, `jsonb_build_array`, `to_jsonb`

`jsonb_set` and `jsonb_insert` may be used in both `SELECT` expressions and
`UPDATE SET`; the JSON mutation forms are evaluated atomically with the row
update. `json_set` and `json_insert` are accepted aliases for the same
operations.

Set-returning JSON functions can be used as query sources, including lateral
expansion of a row's JSON array:

```sql
SELECT role
FROM documents AS d
CROSS JOIN jsonb_array_elements_text(d.payload->'roles') AS role;
```

JSONB containment and key predicates may use LibraVDB's rebuildable derived
postings for candidate reduction:

```sql
SELECT id
FROM documents
WHERE payload @> '{"profile":{"active":true}}';
```

The JSON evaluator remains the final correctness check. The postings are
reconstructed from authoritative row data after reopen or schema changes and
are visible to ordinary current-state queries; epoch overlays use their
visible relation image. This is not a claim of a PostgreSQL-compatible on-disk
GIN posting-file format.

JSON literal `null` is distinct from SQL `NULL`. A JSON field containing
`null` remains discoverable by JSON operators and is returned as JSON text,
while a nullable SQL column containing SQL `NULL` is returned as a database
NULL to native and wire clients.

## Graph SQL

Graph queries operate over graph-backed collections. Relationship kinds are
registered graph labels, and graph identity is mapped to collection record
IDs. `MATCH` is available as a `WHERE` predicate, a `JOIN MATCH` relation, and
inside `GRAPH_TABLE`.

### Graph schema and bootstrap

SQL can create the graph-backed collection and durable relationship registry;
no native Go bootstrap call is required:

```sql
CREATE GRAPH TABLE users (
    id   TEXT PRIMARY KEY,
    name TEXT NOT NULL
);

CREATE EDGE TYPE FOLLOWS;

INSERT INTO users (id, name) VALUES ('alice', 'Alice');
INSERT INTO users (id, name) VALUES ('bob', 'Bob');
INSERT INTO GRAPH_EDGES VALUES ('alice', 'FOLLOWS', 'bob');
```

`CREATE GRAPH TABLE` uses the same collection, record, graph-node, WAL, epoch,
and reopen machinery as the native API. Each inserted record receives a durable
graph identity; `GRAPH_EDGES` then resolves the logical record IDs to those
nodes. `CREATE EDGE TYPE` assigns an internal numeric kind and persists the
name-to-kind mapping, so typed `MATCH` continues to work after a process
restart. `CREATE TABLE ... REFERENCES GRAPH_NODES` declares a relational
foreign key; it does not by itself attach a graph layer. `GRAPH_NODES` remains a
read-only virtual relation.

Relationship kinds are directed by default. Declare a kind `UNDIRECTED` when
the relationship should be traversable from either endpoint:

```sql
CREATE EDGE TYPE KNOWS UNDIRECTED;
INSERT INTO GRAPH_EDGES VALUES ('alice', 'KNOWS', 'bob');

-- Both queries return the other endpoint.
SELECT target.id
FROM users AS source
JOIN MATCH (source)-[:KNOWS]->(target)
WHERE source.id = 'alice';

SELECT target.id
FROM users AS source
JOIN MATCH (source)-[:KNOWS]->(target)
WHERE source.id = 'bob';
```

An undirected relationship is stored once with one canonical source and target;
the reverse adjacency index supplies the opposite traversal. This avoids
duplicate edge rows, WAL records, history versions, or property blocks. The
ordinary `-[:KNOWS]-` pattern remains available when a query should traverse
both directions for the selected pattern. `DELETE FROM GRAPH_EDGES` accepts
either endpoint order for an undirected kind and removes the one canonical
edge.

### Traversal

```sql
SELECT source.id, target.id
FROM documents AS source
JOIN MATCH (source)-[:RELATES]->(target)
ORDER BY source.id, target.id;
```

Traversal supports direction, relationship-kind filters, vertex labels, and
bounded variable-length paths:

```sql
SELECT target.id
FROM documents AS source
JOIN MATCH (source)-[:RELATES*1..3]->(target)
WHERE source.category = 'graph';

SELECT source.id
FROM documents AS source
WHERE MATCH (source)<-[:CITES]-(reference:Document);
```

The equivalent `GRAPH_TABLE` form is supported for graph-first query shapes:

```sql
SELECT id
FROM GRAPH_TABLE(documents MATCH (source)-[:RELATES]->(target))
ORDER BY id;
```

The bounded path's lower and upper hop limits are enforced during traversal.
Native Cypher-style `shortestPath`, path variables, pattern comprehensions,
and graph mutation statements are documented in
[Cypher and Graph Query Support](graph.md).

### Stable graph row projections

`JOIN MATCH` exposes deterministic virtual columns for applications that need a
stable row shape over native SQL or pgwire. The columns are derived from the
matched graph row and are not stored as vertex metadata:

| Column | Type | Meaning |
| --- | --- | --- |
| `source_id` | `TEXT` | ID of the source vertex in the match pattern |
| `target_id` | `TEXT` | ID of the terminal vertex in the match pattern |
| `edge_type` | `TEXT` | Registered relationship kind name |
| `edge_weight` | `REAL` | Durable edge weight |

For a single-hop match, all four fields are available directly. `edge_type`
and `edge_weight` may also be projected through the edge variable using
`r.type`/`r.kind` and `r.weight`:

```sql
SELECT source_id,
       target_id,
       edge_type,
       edge_weight
FROM people AS src
JOIN MATCH (src)-[r:FOLLOWS]->(tgt)
WHERE src.id = $origin_id;

SELECT src.id AS source_id,
       tgt.id AS target_id,
       r.type AS edge_type,
       r.weight AS edge_weight
FROM people AS src
JOIN MATCH (src)-[r:FOLLOWS]->(tgt)
WHERE src.id = $origin_id;
```

The result columns are emitted in the requested projection order with stable
PostgreSQL-compatible types. Existing graph result IDs may retain the legacy
`source|target` composite form for compatibility; consumers should use these
projected columns instead of parsing that internal row ID. Edge projections
are defined for single-hop rows so one returned row corresponds to one stored
edge; bounded multi-hop traversal should project its vertex aliases.

### Common-neighbor traversal

Two `JOIN MATCH` stages may use the same terminal alias to express a common
neighbor without issuing one query per neighbor. The second graph anchor is
resolved from the same graph-backed collection and is constrained by ordinary
SQL predicates:

```sql
SELECT DISTINCT src.id, src.metadata
FROM people AS src
JOIN MATCH (src)-[]->(shared)
JOIN MATCH (origin)-[]->(shared)
WHERE origin.id = $origin_id
  AND src.id <> $origin_id
ORDER BY src.id;
```

LibraVDB materializes the origin-side terminal set, intersects it with each
source-side terminal set, and then applies the remaining predicates and
projection. The repeated `shared` alias is an equality join on the graph
endpoint; it is not two independent traversals whose results are combined as
a Cartesian product. `DISTINCT` is recommended when multiple origin rows or
multiple matching paths can produce the same projected source row.

The common-neighbor result can also feed an ordinary relational query through
an `IN` semijoin. LibraVDB recognizes this form and executes the graph
subquery once, deduplicates its source IDs, and probes the outer collection by
ID. This keeps profile projection and final filtering inside SQL:

```sql
SELECT p.id, p.metadata
FROM people AS p
WHERE p.id IN (
    SELECT src.id
    FROM people AS src
    JOIN MATCH (src)-[]->(shared)
    JOIN MATCH (origin)-[]->(shared)
    WHERE origin.id = $origin_id
      AND src.id <> $origin_id
)
ORDER BY p.id;
```

The semijoin preserves duplicate elimination, outer predicates, ordering,
limits, and the active epoch or `AS OF LSN` snapshot. It is specialized for a
single common-neighbor `JOIN MATCH` subquery; other correlated or boolean
subquery forms continue through the general virtual-relation evaluator.

When the application needs relationship evidence as well as the candidate,
use the explicit `GRAPH_SEMIJOIN` virtual relation. It executes the
common-neighbor traversal once and returns one deterministic row per
candidate/evidence pair:

```sql
SELECT candidate_id, evidence_id, edge_type, shared_count
FROM GRAPH_SEMIJOIN(
    'people', $origin_id, 'FOLLOWS',
    $source_expansion_limit,
    $origin_expansion_limit,
    $candidate_limit
) AS sj
WHERE candidate_id <> $origin_id
ORDER BY candidate_id, evidence_id;
```

The first two arguments are required: the graph-backed collection and origin
record ID. The edge type and three limits are optional. The expansion limits
bound traversal work; `candidate_limit` limits distinct candidates after
deterministic ordering. `shared_count` is the number of shared terminal nodes
for that candidate. The relation is available through native SQL and pgwire
and carries the active epoch or historical LSN visibility context.

### Edge properties

Edges may carry arbitrary JSON-compatible fields in addition to their durable
target, weight, and registered kind. The properties are stored with the
node-owned edge/page representation and follow the existing WAL, epoch,
reverse-edge, compaction, and reopen machinery.

Insert an edge with properties through the virtual `GRAPH_EDGES` relation:

```sql
INSERT INTO GRAPH_EDGES
    (source, type, target, properties)
VALUES
    ('alice', 'ROUTES_TO', 'bob',
     '{"cost":4.2,"confidence":0.98}');
```

Filter properties during traversal rather than after materializing all edges:

```sql
SELECT source.id, target.id
FROM users AS source
JOIN MATCH (source)-[
    edge:ROUTES_TO WHERE edge.cost <= $max_cost
        AND edge.confidence >= $min_confidence
]->(target);
```

The compact property block is also supported:

```sql
SELECT source.id
FROM users AS source
WHERE MATCH (source)-[
    edge:ROUTES_TO {
        cost < 5.0, confidence >= 0.9
    }
]->(target);
```

Property comparisons support equality and inequality operators, numeric and
text values, parameters, and boolean `AND`/`OR` combinations. Missing fields
and JSON `null` follow SQL NULL comparison behavior. The property envelope is
not a sidecar store. The registered relationship kind is available as
`edge.type`/`edge.kind`, and the durable numeric edge weight is available as
`edge.weight`; kind fields support equality and inequality comparisons.
Comma-separated entries in the compact property block are conjoined as `AND`.

The traditional edge fields remain available:

```sql
SELECT source.id
FROM users AS source
WHERE MATCH (source)-[
    edge:FOLLOWS WHERE edge.weight > 0.8
]->(target);
```

### Graph mutations

`GRAPH_EDGES` is a virtual mutation relation backed by the normal graph
transaction and WAL machinery:

```sql
INSERT INTO GRAPH_EDGES VALUES ('alice', 'FOLLOWS', 'bob');

DELETE FROM GRAPH_EDGES
WHERE source = 'alice'
  AND type = 'FOLLOWS'
  AND target = 'bob';
```

The three-column form uses the default edge weight. Parameters are supported
for source, type, and target; the property column accepts a JSON object value.
Graph-edge inserts and deletes participate in epoch transactions and
savepoints.

### Graph relations and algorithms

The virtual `GRAPH_NODES` relation exposes durable graph identity:

```sql
SELECT id, collection, record_id
FROM GRAPH_NODES
WHERE collection = 'users';
```

Relational tables may reference `GRAPH_NODES` and participate in the same
atomic cascade path as ordinary foreign keys. Numeric graph IDs and logical
text/UUID record IDs are supported by the graph identity resolver:

```sql
CREATE TABLE graph_refs (
    id       TEXT PRIMARY KEY,
    graph_id BIGINT REFERENCES GRAPH_NODES(id) ON DELETE CASCADE
);

CREATE TABLE text_graph_refs (
    id TEXT PRIMARY KEY REFERENCES GRAPH_NODES(id) ON DELETE CASCADE
);
```

Deleting the parent record removes dependent rows and the corresponding graph
identity atomically. The same behavior is visible through native SQL, epoch
overlays, and pgwire.

`GRAPH_CENTRALITY` can be used in a score expression:

```sql
SELECT d.id,
       (1.0 - VECTOR_DISTANCE(d.embedding, $query_vector))
       * GRAPH_CENTRALITY(d) AS score
FROM documents AS d
WHERE MATCH (d)<-[:CITES]-(reference)
ORDER BY score DESC
LIMIT 10;
```

`COMPUTE LEIDEN` is supported as a statement and as a CTE relation:

```sql
BEGIN EPOCH TRANSACTION;

COMPUTE LEIDEN FROM MATCH
    (seed:Document)-[:RELATES*1..3]->(target)
OPTIONS (resolution = 1.0, iterations = 2, max_vertices = 10000);

ROLLBACK;
```

The standalone form runs in an epoch SQL session and returns the typed Leiden
relation, including node and community identifiers plus diagnostics. The CTE
form can be joined to relational rows:

```sql
WITH communities AS (
    COMPUTE LEIDEN FROM MATCH
        (seed:Document)-[:RELATES*1..3]->(target)
    OPTIONS (resolution = 1.0, iterations = 2)
)
SELECT d.id, c.community_id
FROM documents AS d
JOIN communities AS c ON c.node_id = d.graph_id;
```

Leiden options include resolution, iteration/pass limits, and a vertex bound;
conflicting options are rejected with a validation error.

## Graph and `SELECT` subqueries

Graph joins can be nested in ordinary SQL subqueries, including membership
subqueries:

```sql
SELECT id, email, name
FROM users
WHERE id IN (
    SELECT source.id
    FROM users AS source
    JOIN MATCH (source)-[:FOLLOWS]->(target)
    WHERE target.name ILIKE '%ca%'
)
ORDER BY name;
```

The graph subquery is evaluated as a query-local relation. It does not create a
temporary collection or alter graph state.

## Temporal SQL

See [snapshots, version ranges and event queries](temporal.md).

## Transactions and session state

### Epoch transactions

Epoch transactions provide atomic record, vector, and graph mutations. The
transaction-local view includes staged writes, while other sessions continue
to see the committed state until commit.

`BEGIN` and `START TRANSACTION` are accepted as PostgreSQL-compatible aliases
for the same session transaction branch as `BEGIN EPOCH TRANSACTION`.

```sql
BEGIN EPOCH TRANSACTION;

INSERT INTO documents (id, title, category)
VALUES ('draft-1', 'Draft', 'temporary');

INSERT INTO GRAPH_EDGES VALUES ('draft-1', 'RELATES', 'd1');

SELECT id FROM documents WHERE id = 'draft-1';
COMMIT;
```

Rollback discards both record and graph changes:

```sql
BEGIN EPOCH TRANSACTION;
INSERT INTO GRAPH_EDGES VALUES ('draft-1', 'RELATES', 'd2');
ROLLBACK;
```

Standard savepoint commands are supported within an epoch transaction:

```sql
BEGIN EPOCH TRANSACTION;
INSERT INTO documents (id, title) VALUES ('keep', 'keep');
SAVEPOINT branch;
INSERT INTO documents (id, title) VALUES ('discard', 'discard');
ROLLBACK TO SAVEPOINT branch;
RELEASE SAVEPOINT branch;
COMMIT;
```

Session state is connection-local. The pgwire server supports the compatibility
settings commonly issued by PostgreSQL clients, including `statement_timeout`,
`max_recursion_depth`, `timezone`, `search_path`, `client_encoding`,
`standard_conforming_strings`, `datestyle`, `intervalstyle`, and
`extra_float_digits`.

```sql
SET statement_timeout = '5s';
SET max_recursion_depth = 100;
RESET statement_timeout;
RESET max_recursion_depth;
RESET ALL;
DISCARD ALL;
```

`statement_timeout` can shorten the server safety timeout. `max_recursion_depth`
limits recursive CTE evaluation. `SET LOCAL` is not supported until
transaction-local setting restoration is implemented.

## PostgreSQL session compatibility

The pgwire session exposes the startup values and compatibility queries issued
by PostgreSQL drivers and ORM dialects:

```sql
SHOW server_version;
SHOW client_encoding;
SHOW integer_datetimes;
SHOW standard_conforming_strings;
SHOW timezone;

SELECT current_schema();
SELECT current_database();
SELECT version();
SELECT current_setting('jit') AS current_jit,
       set_config('jit', 'off', false) AS new_jit;
SELECT set_config('TimeZone', 'UTC', false);
```

`set_config` is connection-local and returns the applied value. It does not
write a row, catalog entry, WAL record, or epoch mutation. The `local` form
(`set_config(..., true)`) is rejected until transaction-local setting
restoration is implemented.

## PostgreSQL catalog compatibility

Native SQL and pgwire expose live virtual catalog projections used by drivers
and ORMs. The following relations and views are supported for the documented
reflection paths:

| Catalog surface | Purpose |
| --- | --- |
| `pg_catalog.pg_namespace` | Schemas and namespace lookup |
| `pg_catalog.pg_class` | Relations and relation kinds |
| `pg_catalog.pg_attribute` | Column names, order, and nullability |
| `pg_catalog.pg_type` | PostgreSQL type names, OIDs, arrays, JSON/JSONB, UUID, and vectors |
| `pg_catalog.pg_constraint` | Primary, unique, foreign-key, and check-constraint reflection |
| `pg_catalog.pg_index` | Index and primary-key reflection |
| `pg_catalog.pg_attrdef` | Default-expression reflection |
| `pg_catalog.pg_proc` | Function lookup required by compatible clients |
| `pg_catalog.pg_range` | Range/type startup probes |
| `pg_catalog.pg_collation`, `pg_catalog.pg_description` | ORM comment and collation reflection projections |
| `pg_catalog.pg_indexes` | Durable primary-key, named-constraint, and ordinary SQL index view |
| `information_schema` relations | Table, column, constraint, and schema inspection |

Catalog rows are derived from live collection and SQL metadata. They are not a
second storage engine and do not require separate user-data WAL or epoch state.
Catalog definitions, collection metadata schemas, and indexed-field
declarations are persisted and restored with the collection configuration.

The type projection includes the standard OIDs used by the supported clients,
including `bool` (16), `int8` (20), `text` (25), `json` (114), `jsonb` (3802),
`uuid` (2950), and PostgreSQL float-array results such as `_float4` (1021).
Result descriptions use these types for ordinary columns, expressions,
aggregates, empty result sets, and prepared statements.

## PostgreSQL wire protocol

The public package exposes the server without requiring callers to import an
internal package:

```go
import "github.com/xDarkicex/libravdb/pgwire"

server := pgwire.NewServer(db, pgwire.ServerConfig{
    Addr: "127.0.0.1:5432",
})
if err := server.Serve(ctx); err != nil {
    log.Fatal(err)
}
```

The documented wire path includes:

- Startup and authentication negotiation, including SCRAM where configured.
- Simple and extended query protocol messages.
- Parse, bind, describe, execute, sync, prepared statements, named portals,
  portal suspension, and statement reuse.
- Positional `$1` parameters are the PostgreSQL wire convention; the
  compatibility layer also recognizes named `$name` and `@name` markers and
  maps them to the protocol's encounter-order parameter slots.
- Text and supported binary parameter/result encodings.
- PostgreSQL NULL encoding and typed result metadata.
- Transactions, epoch aliases, savepoints, and connection-local settings.
- `COPY FROM STDIN` and `COPY TO STDOUT` for supported tables.

Driver compatibility depends on the SQL and type features used by the client.
The wire server should not be treated as a complete PostgreSQL server
implementation.

## Literal and identifier syntax

The lexer and parser support SQL comments, quoted identifiers, escaped string
literals, scientific numeric notation, and the operators used by the SQL
surface:

```sql
-- Line comments and /* block comments */ are ignored.
INSERT INTO "order" ("key", "value", "select")
VALUES ('a''b', 1.0e+2, E'line\\ntext');

SELECT "select", value << 1 AS shifted
FROM "order"
WHERE "key" <> 'missing';
```

`1e0`, `1.0e+0`, and equivalent uppercase forms are parsed as numeric
literals. Malformed scientific notation such as `1e` is rejected rather than
being split into an integer and an identifier. Reserved words can be used as
identifiers when quoted.

## Result and parameter semantics

The native and pgwire paths preserve the type and nullability information
needed by Go drivers and ORMs:

| Result value | Wire/native behavior |
| --- | --- |
| SQL `NULL` | Encoded as a PostgreSQL NULL, distinct from an empty string or zero |
| `JSON` / `JSONB` | Text JSON results and PostgreSQL JSONB binary results are supported |
| Vector values | Float-array-compatible results; vector distances are numeric |
| `GRAPH_NODES.id` | Typed `BIGINT`/`int8`, including empty-result descriptions |
| `ARRAY_AGG` | PostgreSQL text-array-compatible result with nullable elements |
| `VECTOR_AVG` | PostgreSQL float-array-compatible centroid |

Parameters are typed without SQL text substitution. They are supported in
predicates, arithmetic, casts, aggregate arguments, `CASE`, `IN`, `BETWEEN`,
`OFFSET`, `LIMIT`, JSON path/key operands, vector operators, graph edge
predicates, temporal bounds, and DML values. Uninferable or invalid parameter
types return an error during binding or description.

## Structured SQL errors

Native Go callers can classify a query failure with `AsSQLError` without
matching human-readable text:

```go
if _, err := db.Query(ctx, query); err != nil {
	var sqlErr *libravdb.SQLError
	if errors.As(err, &sqlErr) {
		fmt.Println(sqlErr.Code, sqlErr.SQLState, sqlErr.Message)
	}
}
```

The stable classes include syntax, unsupported feature, unsupported temporal
aggregate, undefined table/column, invalid parameter, integrity, and storage
errors. The original error text remains available. pgwire maps the same
classification to PostgreSQL SQLSTATE values; the CGO envelope adds
`error_details.code`, `error_details.sqlstate`, and `error_details.message`
while retaining the legacy `error` string for existing SDK clients.

## Supported casts and functions

The general expression evaluator supports the following commonly used casts:

```sql
SELECT amount::float,
       id::text,
       flag::boolean,
       payload::jsonb,
       embedding::vector,
       '550e8400-e29b-41d4-a716-446655440000'::uuid
FROM documents;
```

The supported scalar function families include:

| Family | Functions |
| --- | --- |
| Time and null handling | `NOW`, `NULLIF`, `COALESCE` |
| Text | `LOWER`, `UPPER`, `LENGTH`, `TRIM`, `SUBSTR`, `SUBSTRING`, `REPLACE` |
| Numeric | `ABS`, `ROUND`, `FLOOR`, `CEIL` |
| Vector | `VECTOR_DISTANCE`, `SIMILARITY`, `VECTOR_AVG` |
| Graph | `GRAPH_CENTRALITY` |
| Full text | `BM25`, `to_tsvector`, `to_tsquery`, `plainto_tsquery`, `phraseto_tsquery`, `websearch_to_tsquery`, `ts_rank`, `FTS_RANK` |
| Ranking | `RRF` |
| JSON/JSONB | See [JSON and JSONB](#json-and-jsonb) |
| Aggregation | `COUNT`, `SUM`, `AVG`, `MIN`, `MAX`, `ARRAY_AGG`, `STRING_AGG` |

Unknown functions, casts, operators, or type forms fail with an execution
error. They are not silently accepted as no-ops.

## Deliberate boundaries

The following areas are outside the current supported SQL contract:

- Complete PostgreSQL compatibility or arbitrary PostgreSQL extensions.
- Arbitrary system catalog queries beyond the documented reflection
  projections.
- General-purpose stored procedures, triggers, user-defined functions, or
  PL/pgSQL.
- `SET LOCAL` and transaction-local session-setting restoration.
- Unbounded shortest-path queries and arbitrary unbounded recursion. Bounded
  `shortestPath((a)-[:REL*1..k]->(b))` and path-valued `MATCH p = ...` results
  are supported on the Cypher surface (see `cypher-supported.md`).
- Graph pattern syntax that has not been listed or exercised, including
  arbitrary Cypher grammar.
- SQL mutation syntax for edge properties other than the documented JSON
  `GRAPH_EDGES` property column.
- Persistent PostgreSQL GIN/BM25 index formats. JSON containment postings and
  full-text scoring are implemented by LibraVDB's own storage/execution paths.
- PostgreSQL extension types and operators that are not listed above.

Parsing alone does not establish support. Applications should rely on the
examples and feature boundaries in this page when selecting SQL for a beta or
production workload.
