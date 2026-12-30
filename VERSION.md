# LibraVDB 1.6.77

The Go module tag is `v1.6.77`. The TypeScript and Python SDKs use version `1.6.77` and the same native engine.

[Streaming SDK cursors and cancellation](docs/queries/cursors.md) adds pull-based SQL batches in Go, Python, TypeScript and the C ABI. Live unordered scans can resume between batches, and callers can cancel active reads. Rebuild native SDK libraries when upgrading from source.

See the [changelog](CHANGELOG.md) and [Python installation instructions](sdk/python/README.md).
