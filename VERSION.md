# LibraVDB 1.6.64

The Go module tag is `v1.6.64`. The TypeScript and Python SDKs use version `1.6.64` and the same native engine.

[Exact BM25 and vector fusion](docs/queries/vector.md#exact-bm25-and-vector-fusion) now uses less memory for live single-table queries. Existing RRF queries use the optimization automatically. Rebuild native SDK libraries when upgrading from source. Existing database files need no migration.

See the [changelog](CHANGELOG.md) and [Python installation instructions](sdk/python/README.md).
