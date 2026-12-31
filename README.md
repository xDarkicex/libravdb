<div align="center">
  <img src="assets/libravdb-banner.png" alt="LibraVDB" width="100%">
</div>

# LibraVDB

[![CI](https://github.com/xDarkicex/libravdb/actions/workflows/ci.yml/badge.svg)](https://github.com/xDarkicex/libravdb/actions/workflows/ci.yml)
[![Go Reference](https://pkg.go.dev/badge/github.com/xDarkicex/libravdb/libravdb.svg)](https://pkg.go.dev/github.com/xDarkicex/libravdb/libravdb)
[![Go 1.25.7+](https://img.shields.io/badge/Go-1.25.7%2B-00ADD8)](go.mod)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

**Relational tables, graphs, full-text search, vector search and history in one file.**

LibraVDB embeds in your Go application. A single SQL query can follow graph
edges, filter rows and rank matches by similarity. Run it against a past
commit to see what your application could have returned at that moment.

[Quick start](#quick-start) · [Query cookbook](docs/unified-query-cookbook.md) · [Documentation](docs/README.md) · [Go API](docs/api/go.md) · [Benchmarks](docs/README.md#benchmarks)

![Relational SQL, Cypher graph patterns, vector search, temporal snapshots and causal lineage share one LibraVDB SQL engine and one database file.](assets/unified-query.svg)

## Quick start

**Checkout is timing out. Which troubleshooting guide would your app have
recommended when the incident started? What would it recommend now?**

Run the [complete Go example](examples/quickstart/main.go) with Go 1.25.7
or later. It creates a temporary `demo.libravdb` file and removes it on exit.
You only need Go and Git.

```sh
git clone https://github.com/xDarkicex/libravdb.git
cd libravdb
go run ./examples/quickstart
```

If you already have the repository, run just the last command from its root.

```text
At incident start: general-triage (distance 2)
Now: payment-timeouts (distance 1)
```

### Why the answer changed

During the incident, the team linked an existing payment timeout guide
to checkout. The app runs the same query against both versions of the database.

```sql
SELECT r.id AS runbook, r.embedding <-> $symptoms AS distance
FROM resources s JOIN MATCH (s)-[:USES]->(r)
WHERE s.name = 'checkout' AND r.status = 'approved'
ORDER BY distance, runbook
LIMIT 1
```

- **Graph** — `JOIN MATCH` follows the checkout service’s `USES` links to its guides.
- **Relational** — `WHERE` selects checkout and excludes drafts, including the closest vector match.
- **Vector** — `<->` measures squared distance from the reported symptoms. The lower score wins.
- **Temporal** — `db.QueryAtLSN` reads the commit saved before the new link. `db.QueryWithParams` reads the current state.

The demo supplies small vectors by hand so you can reproduce the result
without an embedding service. In your app, supply embeddings from the
same model for both the guides and the symptoms.

### Add LibraVDB to a Go project

```sh
go get github.com/xDarkicex/libravdb/libravdb
```

Import `github.com/xDarkicex/libravdb/libravdb` and open a persistent file
with `libravdb.Open(libravdb.WithStoragePath("app.libravdb"))`.
See [your first query](docs/getting-started.md) for a standalone program
or [the cookbook](docs/unified-query-cookbook.md) for more combinations.

## Query guide

### Combining query models

[Run the incident investigation](docs/queries/combinations.md) to see which
evidence qualified at each commit and why the winner changed.

[Vector + graph](docs/queries/combinations.md#vector-and-graph) · [Vector + SQL](docs/queries/combinations.md#vector-and-sql) ·
[Graph + SQL](docs/queries/combinations.md#graph-and-sql) · [Graph + causality](docs/queries/combinations.md#graph-and-causality) ·
[Graph + temporal](docs/queries/combinations.md#graph-and-temporal) ·
[All five in one statement](docs/unified-query-cookbook.md#rank-historical-evidence-by-causal-lineage)

### Search text and code with BM25

For a `nodes` table with an ID and two text columns, create a persistent
index that gives matches in `name` more weight than matches in `docstring`.
LibraVDB indexes existing rows and keeps the index up to date on writes.

```sql
CREATE INDEX symbols ON nodes USING BM25 (name, docstring)
  WITH (tokenizer = 'identifier', weights = '[5,1]');

SELECT id, name, BM25('symbols', $text) AS score
FROM nodes
ORDER BY score DESC LIMIT 10;
```

Bind `$text` to `auth` to find identifiers such as `HTTPAuth2_token`.
The identifier tokenizer indexes both the full name and its parts.
For [phrases and proximity](docs/queries/sql.md#phrases-and-proximity),
bind `"token cache"` for adjacent words or `token NEAR/2 cache` for either
order with up to two intervening tokens.
The [BM25 cookbook recipe](docs/unified-query-cookbook.md#search-documents-with-bm25)
shows how to filter matches and combine text relevance with vector distance.

### Language references

| I want to… | Start here |
| --- | --- |
| Define tables, join rows, aggregate or use window functions | [Supported SQL](docs/queries/sql.md) |
| Read SQL in batches and cancel queries | [Streaming SDK cursors](docs/queries/cursors.md) |
| Reuse SQL within one transaction | [Transaction-bound prepared handles](docs/api/go.md#transaction-bound-prepared-handles) |
| Reproduce samples and page a random order | [Repeatable sampling](docs/queries/sql.md#repeatable-sampling) |
| Highlight text and extract relevant passages | [Highlighting and snippets](docs/queries/sql.md#highlighting-and-snippets) |
| Shortlist hybrid candidates | [Optional indexed hybrid retrieval](docs/queries/vector.md#optional-indexed-hybrid-retrieval) |
| Tune hybrid rankings | [Weighted RRF](docs/queries/vector.md#weighted-reciprocal-rank-fusion) |
| Combine terms and exclude matches | [Boolean BM25](docs/queries/sql.md#persistent-bm25-search) |
| Find misspelled identifiers | [Trigram and fuzzy search](docs/queries/sql.md#trigram-and-fuzzy-search) |
| Look up identifiers regardless of case | [Expression indexes](docs/queries/sql.md#expression-indexes) |
| Filter on multiple keys and avoid row fetches | [Composite, covering and partial indexes](docs/queries/sql.md#composite-covering-and-partial-indexes) |
| Speed up equality, IN and range filters | [Secondary index planning](docs/queries/sql.md#secondary-index-planning) |
| Inspect scans, index lookups and ranking work | [EXPLAIN ANALYZE](docs/queries/sql.md#explain-analyze) |
| Rank text or code identifiers across weighted columns | [Persistent BM25 search](docs/queries/sql.md#persistent-bm25-search) |
| Search embeddings or combine vector and full-text scores | [Vector operators and ranking](docs/queries/vector.md) |
| Traverse a path, match optional edges or update a graph | [Graph and Cypher](docs/queries/graph.md) |
| Find when a result changed or reconstruct an earlier decision | [Temporal queries](docs/queries/temporal.md) |
| Pass rows into MATCH or group paths in SQL | [Mixed query support](docs/queries/mixed.md) |

The [cookbook](docs/unified-query-cookbook.md) builds one fixture across
recipes. Try [top results per seed](docs/unified-query-cookbook.md#rank-per-seed),
[historical evidence retrieval](docs/unified-query-cookbook.md#retrieve-historical-evidence)
or [auditing a correction](docs/unified-query-cookbook.md#audit-a-bitemporal-decision).

The single-hop example above runs with default settings. Grouped traversal
and graph history require a positive `libravdb.WithCypherMultiPathMatch(maxWork)`
budget when opening the database. Exceeding it returns SQLSTATE `54000`.
A final `LIMIT` can still require exploring many paths.

## How it fits together

```mermaid
flowchart TD
    app["Go application"] --> api["Embedded Go API"]
    sdk["Language SDKs"] --> bridge["C shared library"]
    bridge --> api
    driver["PostgreSQL driver"] --> wire["Optional pgwire listener"]
    wire --> engine["SQL and graph execution"]
    api --> engine
    api --> collections["Collection API"]
    engine --> data["Records, vectors and graph edges"]
    collections --> data
    data --> file[("Database file · checkpoints and WAL")]
```

| Integration | Entry point |
| --- | --- |
| Embedded Go | [`libravdb.Open`](docs/api/go.md). Use `QueryWithParams` with named parameters or `Collection.Search` for nearest neighbors. |
| PostgreSQL drivers | Start [`pgwire.NewServer`](pgwire/api.go) and use positional parameters such as `$1`. Check [client and dialect compatibility](docs/queries/sql.md#client-compatibility). |
| Other languages | Browse [SDKs](sdk/), including [Python](sdk/python/README.md), [TypeScript](sdk/typescript/README.md) and [Rust](sdk/rust/README.md). Match the binding and native library versions. |

Read [query execution](docs/architecture/overview.md) and
[storage and recovery](docs/architecture/storage.md) for implementation details.

## Running with persistent data

- **Writes.** Synchronous write-ahead logging is the default. Use an
  [epoch transaction](docs/queries/sql.md#epoch-transactions) to commit
  record and graph changes together.
- **Backups.** Use `db.Backup(ctx, destination)` for a point-in-time copy
  of a live database. For a consistent export, open the backup and use
  `db.Iterate` on that handle. Copying a live file can capture a partial write.
- **History.** A saved LSN identifies a commit. Compaction can expire
  history, so check retention errors and close snapshot handles promptly.
  For incremental consumers, follow the [change feed](docs/api/change-feed.md).
- **Search visibility.** Optional asynchronous HNSW indexing can lag durable
  writes. Check `collection.IndexingStats()` and call `collection.FlushIndex(ctx)`
  when subsequent searches must see pending index updates.

## Measuring performance

Use [Flat search](docs/configuration/configuration.md#collection-settings)
as an exact baseline when measuring HNSW or IVF-PQ recall. Compare the same
vectors, filters and distance metric. Mixed graph queries score each surviving
binding exactly, so multiple paths to one document can occupy several ranks.

The [benchmark guides](docs/README.md#benchmarks) include fixture setup,
hardware details and commands. Report durable write throughput separately
from the rate at which new vectors become searchable.

## Development

From the repository root, run the engine tests or the full Go suite.

```sh
go test ./libravdb ./pgwire
go test ./...
```

See [Contributing](CONTRIBUTING.md) for the development workflow and
[the changelog](CHANGELOG.md) for release history.

Licensed under [Apache 2.0](LICENSE). See [NOTICE](NOTICE) for attributions.
