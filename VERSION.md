# LibraVDB 1.6.80

The Go module tag is `v1.6.80`. The TypeScript and Python SDKs use version `1.6.80` and the same native engine.

[Transaction-bound prepared handles](docs/api/go.md#transaction-bound-prepared-handles) let Go, Python and TypeScript applications prepare SQL inside an active epoch. Handles see staged changes and expire when the transaction ends. Rebuild native SDK libraries when upgrading from source.

See the [changelog](CHANGELOG.md) and [Python installation instructions](sdk/python/README.md).
