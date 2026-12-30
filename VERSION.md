# LibraVDB 1.6.63

The Go module tag is `v1.6.63`. The TypeScript and Python SDKs use version `1.6.63` and the same native engine.

[Relational scalar expressions](docs/queries/sql.md#predicates-and-scalar-expressions) now support text and numeric functions, nested calls, and null handling in reads and writes. Rebuild native SDK libraries when upgrading from source. Existing database files need no migration.

See the [changelog](CHANGELOG.md) and [Python installation instructions](sdk/python/README.md).
