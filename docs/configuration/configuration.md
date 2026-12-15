# Configure a database and its collections

Pass database options to `libravdb.Open` and collection options to
`db.CreateCollection`. [Open](../../libravdb/database.go) sets defaults
before applying [options](../../libravdb/options.go). See the
[option tables](../api/go.md#configuration-options) for signatures.

## Database settings

```go
db, err := libravdb.Open(
    libravdb.WithStoragePath("./data/search.libravdb"),
    libravdb.WithCypherMultiPathMatch(100000),
)
if err != nil {
    return err
}
defer db.Close()
```

- **Storage** takes a file path. An existing directory is rejected.
  The `:memory:` prefix selects a unique file in the system temporary
  directory. Account for disk usage even with this setting.
- **Durability** defaults to synchronous WAL writes. `DurabilityUnsafeNoSync`
  can lose acknowledged writes on a crash. Keep the default for durable data.
- **Grouped traversal** is disabled by default. The example sets a work
  budget for candidate visits and buffered bindings. A query exceeding the
  budget fails with SQLSTATE `54000`. Narrow the seeds and bound path lengths
  before raising the limit. A final LIMIT may follow expensive traversal.
- **Write admission** limits concurrent writers separately from queued
  writers. Measure queue pressure and commit latency before increasing either.
  `WithAsyncIndexing` adds a separate bounded queue for HNSW construction.
  Measure time to searchable results as well as insert throughput.

## Collection settings

```go
col, err := db.CreateCollection(ctx, "articles",
    libravdb.WithDimension(768),
    libravdb.WithMetric(libravdb.CosineDistance),
    libravdb.WithHNSW(32, 200, 100),
)
if err != nil {
    return err
}
```

Set the dimension to match the embedding model. Use `WithMetadataOnly()`
for records without vectors. Select the metric before comparing results.

| Index | When to use it | What to measure |
| --- | --- | --- |
| `WithFlat()` | Exact results and a reference for recall | Scan time as the collection grows |
| `WithHNSW(m, efConstruction, efSearch)` | Approximate search over a graph | Memory for connections, build time and recall at the chosen search breadth |
| `WithIVFPQ(nClusters, nProbes)` | Approximate search over partitions | Recall and latency as more partitions are probed |

Compare results with an exact scan using the same metric and filters.
Before adopting [quantization](quantization-modes.md), measure the cost
of keeping raw vectors for reranking. The [semantic benchmark](../benchmarks/semantic-scale.md)
describes a reproducible recall workload.
