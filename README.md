<div align="center">
  <img src="assets/libravdb-banner.png" alt="LibraVDB" width="100%">
</div>

# LibraVDB

[![CI](https://github.com/xDarkicex/libravdb/actions/workflows/ci.yml/badge.svg)](https://github.com/xDarkicex/libravdb/actions/workflows/ci.yml)
[![Go Reference](https://pkg.go.dev/badge/github.com/xDarkicex/libravdb/libravdb.svg)](https://pkg.go.dev/github.com/xDarkicex/libravdb/libravdb)
[![Go 1.25.7+](https://img.shields.io/badge/Go-1.25.7%2B-00ADD8)](go.mod)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

**LibraVDB is an embedded Go database for relational, vector, graph and temporal queries.**
Store records, embeddings and relationships in one database file. Use SQL
and Cypher-style patterns together to filter rows, follow edges and rank
the results at a specific commit.

[Quick start](#quick-start) · [Query cookbook](docs/unified-query-cookbook.md) · [Documentation](docs/README.md) · [Go API](docs/api/go.md) · [Benchmarks](docs/README.md#benchmarks)

## Quick start

**Which note cited by a manual is closest to a query vector?** The example
below asks twice, once before a new citation and once after. Both notes
already exist. Only the relationship changes.

```mermaid
flowchart LR
    guide["Manual · guide"] -->|CITES| intro["Note · intro · 1,0"]
    guide -.->|CITES added later| faq["Note · faq · 0,1"]
```

### 1. Choose how to run it

Use **Go 1.25.7 or later**. For this checkout, save the program below as
`/tmp/libra-demo.go` and run `go run /tmp/libra-demo.go` from the repository
root. The embedded example needs no database server or embedding service.

For a new project using the latest published module, run these commands
and save the program as `main.go`. Features on this branch may precede a release.

```sh
mkdir libra-demo
cd libra-demo
go mod init example.com/libra-demo
go get github.com/xDarkicex/libravdb/libravdb
```

### 2. Create the graph and query both snapshots

The demo creates a temporary database and removes it on exit. It uses
two-dimensional vectors so you can check the distances by hand.

```go
package main

import (
	"context"
	"fmt"
	"os"
	"path/filepath"

	"github.com/xDarkicex/libravdb/libravdb"
)

func check(err error) {
	if err != nil {
		panic(err)
	}
}

func main() {
	ctx := context.Background()
	dir, err := os.MkdirTemp("", "libra-demo")
	check(err)
	defer os.RemoveAll(dir)
	db, err := libravdb.Open(libravdb.WithStoragePath(filepath.Join(dir, "demo.libravdb")))
	check(err)
	defer db.Close()

	exec := func(sql string) {
		_, err := db.Query(ctx, sql)
		check(err)
	}
	exec("CREATE GRAPH TABLE docs (id TEXT PRIMARY KEY, kind TEXT, vec VECTOR(2))")
	exec("CREATE EDGE TYPE CITES")
	exec(`INSERT INTO docs (id, kind, vec) VALUES
        ('guide', 'manual', '[1,0]'),
        ('intro', 'note',   '[1,0]'),
        ('faq',   'note',   '[0,1]')`)
	exec("INSERT INTO GRAPH_EDGES VALUES ('guide','CITES','intro')")
	before, err := db.LatestCommitLSN(ctx)
	check(err)
	exec("INSERT INTO GRAPH_EDGES VALUES ('guide','CITES','faq')")

	const query = `SELECT m.id AS target, m.vec <=> $q AS distance
        FROM docs d JOIN MATCH (d)-[:CITES]->(m)
        WHERE d.kind = 'manual' AND m.kind = 'note'
        ORDER BY distance, target LIMIT 1`
	params := libravdb.QueryParams{"q": []float32{0, 1}}
	past, err := db.QueryAtLSN(ctx, before, query, params, nil)
	check(err)
	now, err := db.QueryWithParams(ctx, query, params)
	check(err)
	for _, result := range []*libravdb.SearchResults{past, now} {
		for _, row := range result.Results {
			fmt.Println(row.Metadata["target"], row.Metadata["distance"])
		}
	}
}
```

### 3. Check the result

Run `go run .` in the new project, or use the checkout command above.

```text
intro 1
faq 0
```

The first read uses a saved **log sequence number (LSN)** to select the
earlier commit. Only `intro` is reachable. The current read also sees the
citation to `faq`. Its vector matches `$q` exactly, so its cosine distance
(`<=>`) is zero and it ranks first.

Try changing `$q` to `[]float32{1, 0}`. Both reads now return `intro 0`.
For persistent data, use a stable file path outside the temporary directory
and run the schema and seed statements only once.

## Query guide

### Combining query models

[Run the incident investigation](docs/queries/combinations.md) to see which
evidence qualified at each commit and why the winner changed.

[Vector + graph](docs/queries/combinations.md#vector-and-graph) · [Vector + SQL](docs/queries/combinations.md#vector-and-sql) ·
[Graph + SQL](docs/queries/combinations.md#graph-and-sql) · [Graph + causality](docs/queries/combinations.md#graph-and-causality) ·
[Graph + temporal](docs/queries/combinations.md#graph-and-temporal) ·
[All five in one statement](docs/unified-query-cookbook.md#rank-historical-evidence-by-causal-lineage)

### Language references

| I want to… | Start here |
| --- | --- |
| Define tables, join rows, aggregate or use window functions | [Supported SQL](docs/queries/sql.md) |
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
