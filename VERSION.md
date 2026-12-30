# LibraVDB 1.6.62

The Go module tag is `v1.6.62`. The TypeScript and Python SDKs use version `1.6.62` and the same native engine.

[Persistent BM25 search](docs/queries/sql.md#persistent-bm25-search) supports weighted text columns, code identifiers and vector rank fusion. Existing files need no migration. Upgrade all writers and rebuild native SDK libraries before creating BM25 indexes.

See the [changelog](CHANGELOG.md) and [Python installation instructions](sdk/python/README.md).
