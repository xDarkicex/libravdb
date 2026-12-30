# LibraVDB 1.6.70

The Go module tag is `v1.6.70`. The TypeScript and Python SDKs use version `1.6.70` and the same native engine.

[Expression indexes](docs/queries/sql.md#expression-indexes) support selective equality lookups on LOWER, UPPER and TRIM. Use LOWER(name) = LOWER($q) to match identifiers regardless of case. Rebuild native SDK libraries when upgrading from source.

See the [changelog](CHANGELOG.md) and [Python installation instructions](sdk/python/README.md).
