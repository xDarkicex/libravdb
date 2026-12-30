# LibraVDB 1.6.79

The Go module tag is `v1.6.79`. The TypeScript and Python SDKs use version `1.6.79` and the same native engine.

[Repeatable SQL sampling](docs/queries/sql.md#repeatable-sampling) adds `ORDER BY RANDOM(seed)` for stable samples and pagination over unchanged row IDs. `RANDOM()` continues to produce fresh draws. Rebuild native SDK libraries when upgrading from source.

See the [changelog](CHANGELOG.md) and [Python installation instructions](sdk/python/README.md).
