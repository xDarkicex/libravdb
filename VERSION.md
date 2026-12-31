# LibraVDB 1.6.82

The Go module tag is `v1.6.82`. The TypeScript and Python SDKs use version `1.6.82` and the same native engine.

Large batches of fresh metadata rows now use off-heap storage through `SQLSession.UpsertRowsJSON`. Native graph indexing also reuses B-tree and WAL buffers and avoids repeated checkpoint work. See the [native IR benchmark](docs/benchmarks/checkpoint-allocations.md) for measurements and tradeoffs.

Rebuild native SDK libraries when upgrading from source. See the [changelog](CHANGELOG.md) and [Python installation instructions](sdk/python/README.md).
