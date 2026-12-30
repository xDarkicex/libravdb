# LibraVDB 1.6.66

The Go module tag is `v1.6.66`. The TypeScript and Python SDKs use version `1.6.66` and the same native engine.

[Random sampling](docs/queries/sql.md#random-sampling) supports `ORDER BY RANDOM() LIMIT $k` and scalar `RANDOM()`. Plain single-table samples keep at most `$k` candidates during the scan. Rebuild native SDK libraries when upgrading from source. Existing database files need no migration.

See the [changelog](CHANGELOG.md) and [Python installation instructions](sdk/python/README.md).
