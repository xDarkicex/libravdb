# LibraVDB 1.6.81

The Go module tag is `v1.6.81`. The TypeScript and Python SDKs use version `1.6.81` and the same native engine.

Large graph edge batches now resolve endpoints while up to eight workers normalize JSON properties. Existing `SQLSession.AddGraphEdges` callers receive the improvements automatically. Each relationship remains available to Cypher `MATCH` in both directions. No database migration is required.

Rebuild native SDK libraries when upgrading from source. See the [changelog](CHANGELOG.md) and [Python installation instructions](sdk/python/README.md).
