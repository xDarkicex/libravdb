# LibraVDB 1.6.84

The Go module tag is `v1.6.84`. The TypeScript and Python SDKs use version `1.6.84` and the same native engine.

Eligible `shortestPath` queries now look up the source by ID and load neighboring records as the search proceeds. This reduces memory use for short paths in large graphs. Existing database files need no migration. Rebuild native SDK libraries when upgrading from source.

See the [changelog](CHANGELOG.md) and [Python installation instructions](sdk/python/README.md).
