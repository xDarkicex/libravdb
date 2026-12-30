# LibraVDB 1.6.65

The Go module tag is `v1.6.65`. The TypeScript and Python SDKs use version `1.6.65` and the same native engine.

[Native prepared statements](docs/api/go.md#prepared-statements) let Go, C and TypeScript callers retain eligible read plans across cache evictions. Ordinary parameterized SQL also skips unnecessary catalog rewriting. Rebuild native SDK libraries when upgrading from source. Existing database files need no migration.

See the [changelog](CHANGELOG.md) and [Python installation instructions](sdk/python/README.md).
