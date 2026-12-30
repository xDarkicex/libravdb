# LibraVDB 1.6.61

The Go module tag is `v1.6.61`. The TypeScript and Python SDKs use version `1.6.61` and the same native engine.

The [TypeScript SDK](sdk/typescript/README.md) now exposes all 46 C ABI functions, including SQL sessions and transactional row and graph batches. Rebuild the native library when upgrading from source. Existing database files require no migration.

See the [changelog](CHANGELOG.md) and [Python installation instructions](sdk/python/README.md).
