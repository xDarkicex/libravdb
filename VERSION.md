# LibraVDB 1.6.74

The Go module tag is `v1.6.74`. The TypeScript and Python SDKs use version `1.6.74` and the same native engine.

[Composite, covering and partial indexes](docs/queries/sql.md#composite-covering-and-partial-indexes) support leading-key lookups and ranges, INCLUDE payloads and a single WHERE equality or null test. EXPLAIN ANALYZE reports the usable prefix and coverage. Readers need 1.6.74 or later for databases with INCLUDE or partial declarations. Rebuild native SDK libraries when upgrading from source.

See the [changelog](CHANGELOG.md) and [Python installation instructions](sdk/python/README.md).
