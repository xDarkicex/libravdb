# LibraVDB 1.6.67

The Go module tag is `v1.6.67`. The TypeScript and Python SDKs use version `1.6.67` and the same native engine.

[SQL ordering and pagination](docs/queries/sql.md#projection-aliases-ordering-and-pagination) now honor explicit zero limits and compare all sort keys before selecting a page. Rebuild native SDK libraries when upgrading from source. Existing database files need no migration.

See the [changelog](CHANGELOG.md) and [Python installation instructions](sdk/python/README.md).
