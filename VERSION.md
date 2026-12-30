# LibraVDB 1.6.78

The Go module tag is `v1.6.78`. The TypeScript and Python SDKs use version `1.6.78` and the same native engine.

[Native SQL highlighting and snippets](docs/queries/sql.md#highlighting-and-snippets) adds `HIGHLIGHT`, `SNIPPET` and `MATCH_OFFSETS` for text columns, BM25 results and hybrid retrieval. Existing database files and indexes require no migration. Rebuild native SDK libraries when upgrading from source.

See the [changelog](CHANGELOG.md) and [Python installation instructions](sdk/python/README.md).
