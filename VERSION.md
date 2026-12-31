# LibraVDB 1.6.83

The Go module tag is `v1.6.83`. The TypeScript and Python SDKs use version `1.6.83` and the same native engine.

[Compact record storage](docs/benchmarks/checkpoint-allocations.md#compact-record-storage-in-v1683) reduces Go heap traffic during large batches of fresh metadata inserts. The native engine reuses transaction buffers and stores numeric record headers, lookup tables and change-feed data in arenas. Existing files keep their current format. Rebuild native SDK libraries when upgrading from source.

See the [changelog](CHANGELOG.md) and [Python installation instructions](sdk/python/README.md).
