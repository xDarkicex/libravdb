# LibraVDB 1.6.75

The Go module tag is `v1.6.75`. The TypeScript and Python SDKs use version `1.6.75` and the same native engine.

[Positional BM25, phrases and proximity](docs/queries/sql.md#phrases-and-proximity) support quoted phrases, ordered gaps such as `"token cache"~2` and either-order `token NEAR/2 cache`. Existing indexes rebuild from stored rows when loading a frequency-only checkpoint. Quoted multiword queries now require a phrase match. Rebuild native SDK libraries when upgrading from source.

See the [changelog](CHANGELOG.md) and [Python installation instructions](sdk/python/README.md).
