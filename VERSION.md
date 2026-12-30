# LibraVDB 1.6.76

The Go module tag is `v1.6.76`. The TypeScript and Python SDKs use version `1.6.76` and the same native engine.

[Optional indexed hybrid retrieval](docs/queries/vector.md#optional-indexed-hybrid-retrieval) lets live SQL queries shortlist vector and BM25 hits with `RRF(INDEXED(VECTOR_DISTANCE(embedding, $v), 100), BM25('words', $q))`. Ordinary RRF stays exact. Rebuild native SDK libraries when upgrading from source.

See the [changelog](CHANGELOG.md) and [Python installation instructions](sdk/python/README.md).
