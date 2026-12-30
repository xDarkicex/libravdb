# LibraVDB 1.6.69

The Go module tag is `v1.6.69`. The TypeScript and Python SDKs use version `1.6.69` and the same native engine.

[Secondary index planning](docs/queries/sql.md#secondary-index-planning) accelerates selective equality, IN and range filters on live SQL reads. Use EXPLAIN ANALYZE to see the selected indexes, candidate visits and any work to build index keys. Rebuild native SDK libraries when upgrading from source. Existing database files need no migration.

See the [changelog](CHANGELOG.md) and [Python installation instructions](sdk/python/README.md).
