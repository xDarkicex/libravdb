# LibraVDB 1.6.60

The Go module tag is `v1.6.60`. The Python SDK version is `1.6.60`. Both use the same native engine.

SQL now rejects unsupported filters before they can change unintended rows. Independent handles in the same process see committed row changes on their next live SQL query. Existing database files require no migration.

See the [changelog](CHANGELOG.md) and [Python installation instructions](sdk/python/README.md).
