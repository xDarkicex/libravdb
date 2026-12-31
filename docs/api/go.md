# LibraVDB API Reference

Import `github.com/xDarkicex/libravdb/libravdb`. This guide covers common
operations. Run `go doc -all ./libravdb` from the repository root for the
complete exported surface of your checkout. See the [runnable example](../getting-started.md).

## Table of Contents

- [SQL and graph queries](#sql-and-graph-queries)
- [Database Lifecycle](#database-lifecycle)
- [Collection Operations](#collection-operations)
- [Query Builder](#query-builder)
- [Transactions](#transactions)
- [Batch Operations](#batch-operations)
- [Streaming Operations](#streaming-operations)
- [Graph Layer](#graph-layer)
- [Configuration Options](#configuration-options)
- [Data Types](#data-types)
- [Error Handling](#error-handling)
- [Health & Observability](#health--observability)

---

## SQL and graph queries

| Task | Go entry point |
| --- | --- |
| Execute a statement | `db.Query(ctx, sql)` or `db.QueryWithParams(ctx, sql, params)` returns `(*SearchResults, error)`. Bind `$name` with `QueryParams{"name": value}`. Check `Results[i].ID` for record identity and `Results[i].Metadata` for projected values. See the [example](../getting-started.md). |
| Reuse a query across calls | [Prepare a statement](#prepared-statements) with `db.Prepare(sql)`, then call `stmt.Execute(ctx, params)`. |
| Preserve session settings across statements | `db.NewSQLSession(ctx)`, then `session.QueryWithParams(sql, params)` or `session.Exec(sql)`. Close the session when finished. |
| Stage SQL and graph writes together | `db.BeginEpochTx(ctx)`, then `epoch.Query(ctx, sql, params)`. Finish with `Commit(ctx)` or `Rollback(ctx)`. See [epoch transactions](../queries/sql.md#epoch-transactions). |
| Read one retained commit | `db.QueryAtLSN(ctx, lsn, sql, params, config)`. Pass nil for default settings. See [commit tokens](../queries/temporal.md#exact-commit-lsn-tokens). |
| Poll changes to a projection | [`db.WatchGraph`](../unified-query-cookbook.md#watch-a-semantic-graph-query) reports graph result changes. For record and edge mutations use the [change feed](change-feed.md). |
| Reuse historical vectors | [`db.BuildTemporalVectorIndex`](../unified-query-cookbook.md#reuse-a-historical-index-from-go) builds an immutable index over a retained LSN range. |

For PostgreSQL clients, use [`pgwire.NewServer(db, config)`](../../pgwire/api.go)
from `github.com/xDarkicex/libravdb/pgwire`. Check [client compatibility](../queries/sql.md#client-compatibility)
before relying on a PostgreSQL feature.

### Prepared statements

Use a handle for a frequently repeated query when other SQL competes for
space in the shared 256-entry plan cache. For a small set of queries,
`QueryWithParams` already reuses eligible plans automatically.

```go
stmt, err := db.Prepare("SELECT id, name FROM nodes WHERE id = $id")
if err != nil {
    return err
}
defer stmt.Close()
for _, id := range ids {
    rows, err := stmt.Execute(ctx, libravdb.QueryParams{"id": id})
    if err != nil {
        return err
    }
    fmt.Println(id, rows.Total)
}
```

Preparation checks syntax. The first execution binds names and parameter
types. Each handle retains up to one eligible relational or aggregate plan
outside the shared cache. Schema changes trigger replanning. Writes and
other ineligible statements follow the regular execution path. Every call
uses fresh parameters and reads the current database view unless the SQL
requests a historical snapshot.

Concurrent calls can share a handle. Close it when finished to release the
plan and SQL text. Closing waits for active executions. A handle belongs
to its database and cannot be used after that database closes. Use the
session API for session settings and session transactions.

### Transaction-bound prepared handles

Use `SQLSession.Prepare` to repeat a query or write within one active
epoch. For example, given `docs(id TEXT PRIMARY KEY, name TEXT)`:

```go
s, err := db.NewSQLSession(ctx)
if err != nil {
    return err
}
defer s.Close() // rolls back an unfinished epoch
if err := s.Exec("BEGIN EPOCH TRANSACTION"); err != nil {
    return err
}
put, err := s.Prepare("INSERT INTO docs (id,name) VALUES ($id,$name)")
if err != nil {
    return err
}
defer put.Close()
for _, id := range ids {
    if _, err := put.ExecuteContext(ctx, libravdb.QueryParams{
        "id": id, "name": "document " + id,
    }); err != nil {
        return err
    }
}
return s.Exec("COMMIT")
```

`stmt.Execute(params)` uses the session timeout. `ExecuteContext(ctx, params)`
also respects the caller's cancellation and deadline. Bind every parameter on
each call. Use an explicit nil value for SQL NULL. Handles read the session's
staged records and graph changes. Other sessions see committed data.

A session serializes execution, close and transaction control. Rolling back
to a savepoint rewinds data and keeps handles valid. Commit, full rollback,
a failed commit or session close invalidates every handle for that epoch.
A later epoch cannot revive them. `stmt.Closed()` reports invalidation and
`Execute` returns `ErrStatementExpired`. Explicit `Close` is idempotent.

Prepare one SELECT, INSERT, UPDATE, DELETE or supported graph statement.
Use the session directly for transaction control, DDL and settings.
SQL-level named PREPARE statements retain their separate session lifetime.
Eligible reads and fully parameterized VALUES inserts without conflict
clauses or RETURNING reuse a private plan. Other statements use normal
planning. For uniform metadata upserts consider `UpsertRowsJSON` to stage
a whole batch in one call. Run `go test ./libravdb -run '^$' -bench
'^BenchmarkSessionStatement$' -benchmem` to compare 32-row staging and
rollback, excluding durable commit time.

## Database Lifecycle

### func Open

```go
func Open(opts ...Option) (*Database, error)
```

Opens a database at the configured path, creating the storage file if it does
not exist. If the existing file is in v1 format, `Open` automatically migrates
it to the current format before completing.

Returns `*Database` and nil on success. Returns an error wrapping
`storage.ErrV1FormatMigrationRequired` if automatic migration fails.

**Example:**

```go
db, err := libravdb.Open(
    libravdb.WithStoragePath("./vector_data"),
    libravdb.WithMetrics(true),
)
if err != nil {
    log.Fatal(err)
}
defer db.Close()
```

### func (db *Database) CreateCollection

```go
func (db *Database) CreateCollection(ctx context.Context, name string, opts ...CollectionOption) (*Collection, error)
```

Creates a named collection with the specified configuration options. The
collection is persisted to storage immediately.

**Parameters:**
- `ctx` — context for cancellation and deadlines
- `name` — unique collection name within the database
- `opts` — zero or more `CollectionOption` values configuring dimension, index, memory, etc.

**Errors:**
- `ErrCollectionExists` — a collection with `name` already exists
- `ErrTooManyCollections` — the configured `MaxCollections` limit has been reached
- Dimension or option validation errors

**Example:**

```go
col, err := db.CreateCollection(ctx, "embeddings",
    libravdb.WithDimension(768),
    libravdb.WithMetric(libravdb.CosineDistance),
    libravdb.WithHNSW(32, 200, 100),
)
```

### func (db *Database) GetCollection

```go
func (db *Database) GetCollection(name string) (*Collection, error)
```

Retrieves an existing collection by name. The collection must have been
previously created and persisted — either in the current session or discovered
during reopen.

Returns `ErrCollectionNotFound` if no collection with `name` exists.

### func (db *Database) ListCollections

```go
func (db *Database) ListCollections() []string
```

Returns the names of all persisted collections known to the database. Includes
collections discovered during reopen, before any explicit `GetCollection` calls.
The returned slice is a snapshot; concurrent creation or deletion does not affect it.

### func (db *Database) ListCollectionsWithContext

```go
func (db *Database) ListCollectionsWithContext(ctx context.Context) ([]string, error)
```

Like `ListCollections`, but surfaces storage discovery errors to callers that
need strict reopen/lifecycle validation.

### func (db *Database) DeleteCollection

```go
func (db *Database) DeleteCollection(ctx context.Context, name string) error
```

Durably deletes a collection and all its persisted data. The deletion is
logical-first (the collection becomes invisible immediately) with physical
reclamation deferred to the next compaction/checkpoint.

### func (db *Database) DeleteCollections

```go
func (db *Database) DeleteCollections(ctx context.Context, names []string) error
```

Deletes multiple collections by exact name. Each deletion is independent; an
error deleting one does not prevent the others from being deleted.

### func (db *Database) BeginTx

```go
func (db *Database) BeginTx(ctx context.Context) (Tx, error)
```

Begins a multi-operation transaction. See the [Transactions](#transactions)
section for the full `Tx` interface and commit protocol.

### func (db *Database) WithTx

```go
func (db *Database) WithTx(ctx context.Context, fn func(tx Tx) error) error
```

Executes `fn` within a transaction. If `fn` returns nil, the transaction is
committed. If `fn` returns an error (or panics), the transaction is rolled back.

```go
err := db.WithTx(ctx, func(tx libravdb.Tx) error {
    if err := tx.Insert(ctx, "col", "id1", vec, meta); err != nil {
        return err
    }
    return tx.Insert(ctx, "col", "id2", vec2, nil)
})
```

### func (db *Database) Health

```go
func (db *Database) Health(ctx context.Context) (*obs.HealthStatus, error)
```

Returns the current health status of the database and all registered components.

### func (db *Database) Stats

```go
func (db *Database) Stats() *DatabaseStats
```

Returns a snapshot of database-wide statistics including per-collection stats,
total memory usage, collection count, and uptime.

### func (db *Database) Metrics

Metrics are disabled by default. Pass `libravdb.WithMetrics(true)` to
`Open` to collect atomic counters for that database. Each call to
`db.Metrics()` returns a copy. Disabled databases return a zero snapshot.
Totals start at zero on each open and are shared across that database's
collections. Concurrent writes can occur between individual field reads.

```go
m := db.Metrics()
if m.SearchQueries > 0 {
    avg := m.SearchDuration / time.Duration(m.SearchQueries)
    fmt.Printf("mean search time %s\n", avg)
}
```

`MetricsSnapshot` includes direct vector insert, update, upsert and delete
counts, successful searches and their cumulative duration, shard search
errors, transaction begins, commits, rollbacks and conflicts, and
compare-and-swap successes, conflicts and aborts. `TxCommitOps` totals
staged mutations in successful commits. `TxCommitDuration` totals their
commit time. Durations use `time.Duration`. Counts use `uint64`.

Applications can poll snapshots and export them to their monitoring
system. Use differences between successive snapshots for interval totals.
The database does not register collectors or retain latency histograms.

### func (db *Database) Close

```go
func (db *Database) Close() error
```

Gracefully shuts down the database. All collections are closed, indexes are
finalized, the storage engine flushes pending writes, and the file is closed.
After `Close`, all operations return `ErrDatabaseClosed`.

---

## Collection Operations

### func (c *Collection) Insert

```go
func (c *Collection) Insert(ctx context.Context, id string, vector []float32, metadata map[string]interface{}) error
```

Inserts or overwrites a vector identified by `id`. If an entry with the same
`id` already exists, it is replaced.

**Parameters:**
- `id` — unique identifier for the vector (non-empty)
- `vector` — `[]float32` whose length must match the collection dimension
- `metadata` — optional key-value pairs for filtering; may be nil

**Errors:**
- `ErrInvalidDimension` / `ErrDimensionMismatch` — vector length does not match
- `ErrDatabaseClosed` — database has been shut down
- `ErrCollectionClosed` — collection has been closed

```go
err := col.Insert(ctx, "doc-42", embedding, map[string]interface{}{
    "title": "Example Document",
    "score": 0.95,
})
```

### func (c *Collection) Get

```go
func (c *Collection) Get(ctx context.Context, id string) (Record, error)
```

Retrieves a single record by ID. Returns a zero-value `Record` and a
not-found error if the ID does not exist.

### func (c *Collection) Update

```go
func (c *Collection) Update(ctx context.Context, id string, vector []float32, metadata map[string]interface{}) error
```

Updates an existing vector. Unlike `Insert`, this returns a not-found error
if the ID does not exist. Vector and metadata may be nil to leave those fields
unchanged.

### func (c *Collection) Upsert

```go
func (c *Collection) Upsert(ctx context.Context, id string, vector []float32, metadata map[string]interface{}) error
```

Inserts the vector if `id` does not exist, or updates it if it does. The vector
parameter is required (non-nil) for upsert.

### func (c *Collection) UpdateIfVersion

```go
func (c *Collection) UpdateIfVersion(ctx context.Context, id string, vector []float32, metadata map[string]interface{}, expectedVersion uint64) error
```

Compare-and-swap update. The update only succeeds if the record's current
version equals `expectedVersion`. Returns `*VersionConflictError` on mismatch.

### func (c *Collection) Delete

```go
func (c *Collection) Delete(ctx context.Context, id string) error
```

Logically deletes the vector identified by `id`. The deletion is durable once
the call returns without error. Physical reclamation occurs during compaction.

### func (c *Collection) DeleteIfVersion

```go
func (c *Collection) DeleteIfVersion(ctx context.Context, id string, expectedVersion uint64) error
```

Compare-and-swap delete. Only deletes if the record version matches
`expectedVersion`. Returns `*VersionConflictError` on mismatch.

### func (c *Collection) InsertBatch

```go
func (c *Collection) InsertBatch(ctx context.Context, entries []VectorEntry) error
```

Inserts multiple vectors through a stable public batch API. Each entry must
have a non-empty ID and a vector matching the collection dimension. The
operation is atomic at the storage level.

### func (c *Collection) DeleteBatch

```go
func (c *Collection) DeleteBatch(ctx context.Context, ids []string) error
```

Deletes multiple vectors by ID. IDs that do not exist are silently skipped.

### func (c *Collection) Search

```go
func (c *Collection) Search(ctx context.Context, vector []float32, k int) (*SearchResults, error)
```

Performs a k-nearest-neighbor vector similarity search.

**Parameters:**
- `vector` — query vector; must match the collection dimension
- `k` — number of results to return (must be positive)

**Returns** `*SearchResults` where `Results` is ordered by descending relevance
score (higher is always better). Results include IDs, scores, metadata, and
optionally vectors.

### func (c *Collection) Query

```go
func (c *Collection) Query(ctx context.Context) *QueryBuilder
```

Returns a `*QueryBuilder` for constructing filtered, parameterized searches.
See the [Query Builder](#query-builder) section.

### func (c *Collection) Count

```go
func (c *Collection) Count(ctx context.Context) (int, error)
```

Returns the exact number of live (non-deleted) records in the collection.

### func (c *Collection) Iterate

```go
func (c *Collection) Iterate(ctx context.Context, fn func(Record) error) error
```

Iterates all persisted records, calling `fn` for each. Iteration stops if `fn`
returns an error. The record's `Version` and `Ordinal` fields are populated.

```go
err := col.Iterate(ctx, func(r libravdb.Record) error {
    fmt.Printf("ID=%s Version=%d\n", r.ID, r.Version)
    return nil
})
```

### func (c *Collection) ListAll

```go
func (c *Collection) ListAll(ctx context.Context) ([]Record, error)
```

Returns all persisted records as a slice. For large collections, prefer
`Iterate` to avoid materializing everything in memory.

### func (c *Collection) ListByMetadata

```go
func (c *Collection) ListByMetadata(ctx context.Context, field string, value interface{}) ([]Record, error)
```

Returns records whose metadata `field` exactly matches `value`. This is a
convenience wrapper around the query builder's equality filter.

### func (c *Collection) Stats

```go
func (c *Collection) Stats() *CollectionStats
```

Returns a snapshot of collection statistics including vector count, dimension,
index type, memory usage, memory pressure, optimization status, and raw vector
store metrics.

### func (c *Collection) Dimension

```go
func (c *Collection) Dimension() int
```

Returns the configured vector dimension for this collection.

### func (c *Collection) Close

```go
func (c *Collection) Close() error
```

Closes the collection, releasing its index, storage handles, and memory
resources. After close, all operations return `ErrCollectionClosed`.

---

## Query Builder

The `QueryBuilder` provides a fluent interface for constructing filtered vector
searches and metadata-only listings.

### Core Query Methods

#### func (qb *QueryBuilder) WithVector

```go
func (qb *QueryBuilder) WithVector(vector []float32) *QueryBuilder
```

Sets the query vector. A defensive copy is made internally.

#### func (qb *QueryBuilder) Limit

```go
func (qb *QueryBuilder) Limit(limit int) *QueryBuilder
```

Sets the maximum number of results to return.

#### func (qb *QueryBuilder) WithThreshold

```go
func (qb *QueryBuilder) WithThreshold(threshold float32) *QueryBuilder
```

Excludes results with a relevance score below `threshold`.

#### func (qb *QueryBuilder) WithEfSearch

```go
func (qb *QueryBuilder) WithEfSearch(ef int) *QueryBuilder
```

Overrides the collection-level `EfSearch` parameter for this query. Larger
values improve recall at the cost of latency.

#### func (qb *QueryBuilder) WithFilter

```go
func (qb *QueryBuilder) WithFilter(f filter.Filter) *QueryBuilder
```

Adds an arbitrary `filter.Filter` from the `internal/filter` package.

#### func (qb *QueryBuilder) WithGraphFilter

```go
func (qb *QueryBuilder) WithGraphFilter(gf GraphFilter) *QueryBuilder
```

Attaches a graph-based filter that tests candidates against a pre-computed
bitset from the graph layer.

#### func (qb *QueryBuilder) Execute

```go
func (qb *QueryBuilder) Execute() (*SearchResults, error)
```

Executes the query and returns ranked search results. Requires `WithVector` to
have been called.

#### func (qb *QueryBuilder) List

```go
func (qb *QueryBuilder) List() ([]Record, error)
```

Executes a metadata-only listing (no vector search). Returns records matching
the configured filters.

### Equality Filters

```go
func (qb *QueryBuilder) Eq(field string, value interface{}) *QueryBuilder
func (qb *QueryBuilder) NotEq(field string, value interface{}) *QueryBuilder
```

Equality and inequality filtering on metadata fields.

### Range Filters

```go
func (qb *QueryBuilder) Gt(field string, value interface{}) *QueryBuilder
func (qb *QueryBuilder) Gte(field string, value interface{}) *QueryBuilder
func (qb *QueryBuilder) Lt(field string, value interface{}) *QueryBuilder
func (qb *QueryBuilder) Lte(field string, value interface{}) *QueryBuilder
func (qb *QueryBuilder) Between(field string, min, max interface{}) *QueryBuilder
```

Range comparisons on numeric metadata fields. `Gte` and `Lte` accept the bound
as the second argument. `Between` accepts min and max inclusive.

### Containment Filters

```go
func (qb *QueryBuilder) Contains(field string, value interface{}) *QueryBuilder
func (qb *QueryBuilder) ContainsAny(field string, values []interface{}) *QueryBuilder
func (qb *QueryBuilder) ContainsAll(field string, values []interface{}) *QueryBuilder
```

Array containment checks. `Contains` is shorthand for `ContainsAny` with a
single value. `ContainsAll` requires all specified values to be present.

### Logical Grouping (FilterChain)

```go
func (qb *QueryBuilder) And() *FilterChain
func (qb *QueryBuilder) Or() *FilterChain
func (qb *QueryBuilder) Not() *FilterChain
```

Begin a logical group. The returned `*FilterChain` supports the same filter
methods (`Eq`, `Gt`, `Between`, `ContainsAny`, etc.) plus nested `And`/`Or`/`Not`
calls. Call `End()` on the chain to return to the parent builder.

#### func (fc *FilterChain) End

```go
func (fc *FilterChain) End() *QueryBuilder
```

Closes the current logical group and returns to the parent `*QueryBuilder`.

### Query Examples

**Simple vector search:**

```go
results, err := col.Query(ctx).
    WithVector(queryVec).
    Limit(10).
    Execute()
```

**Metadata-only listing:**

```go
records, err := col.Query(ctx).
    Eq("sessionId", "s1").
    Limit(100).
    List()
```

**Filtered vector search:**

```go
results, err := col.Query(ctx).
    WithVector(queryVec).
    Eq("category", "documents").
    Between("score", 0.8, 1.0).
    Limit(10).
    Execute()
```

**Complex logical filter:**

```go
results, err := col.Query(ctx).
    WithVector(queryVec).
    And().
        Eq("category", "documents").
        Or().
            Gt("priority", 5).
            ContainsAny("tags", []interface{}{"urgent", "important"}).
        End().
    End().
    Limit(10).
    Execute()
```

---

## Transactions

### type Tx

```go
type Tx interface {
    Insert(ctx context.Context, collection, id string, vector []float32, metadata map[string]interface{}) error
    Update(ctx context.Context, collection, id string, vector []float32, metadata map[string]interface{}) error
    Delete(ctx context.Context, collection, id string) error
    UpdateIfVersion(ctx context.Context, collection, id string, vector []float32, metadata map[string]interface{}, expectedVersion uint64) error
    DeleteIfVersion(ctx context.Context, collection, id string, expectedVersion uint64) error
    DeleteBatch(ctx context.Context, collection string, ids []string) error
    ListByMetadata(ctx context.Context, collection, field string, value interface{}) ([]Record, error)
    InsertOwned(ctx context.Context, collection, id string, vector []float32, metadata map[string]interface{}) error
    UpdateOwned(ctx context.Context, collection, id string, vector []float32, metadata map[string]interface{}) error
    Upsert(ctx context.Context, collection, id string, vector []float32, metadata map[string]interface{}) error
    Rename(ctx context.Context, collection, oldID, newID string, vector []float32, metadata map[string]interface{}) error
    Commit(ctx context.Context) error
    Rollback(ctx context.Context) error
}
```

Cross-collection transactional mutations. All mutations are staged in memory and
applied atomically at `Commit`. The `*Owned` variants take ownership of
the caller's `vector` slice (avoiding a copy); the caller must not reuse the
slice after the call.

**Lifecycle:**

1. `db.BeginTx(ctx)` or `db.WithTx(ctx, fn)` starts a transaction.
2. Stage mutations via `Insert`, `Update`, `Delete`, etc.
3. Call `Commit` to atomically apply all staged mutations.
4. Call `Rollback` (or let the transaction be garbage-collected) to discard.

### type VersionConflictError

```go
type VersionConflictError struct {
    Collection      string
    ID              string
    ExpectedVersion uint64
    ActualVersion   uint64
}
```

Returned by `UpdateIfVersion` and `DeleteIfVersion` when the record version
does not match the expected version. Use `errors.Is(err, ErrVersionConflict)`
to detect.

### Transaction Example

```go
err := db.WithTx(ctx, func(tx libravdb.Tx) error {
    if err := tx.Insert(ctx, "users", "u1", userVec, userMeta); err != nil {
        return err
    }
    if err := tx.Insert(ctx, "docs", "d1", docVec, docMeta); err != nil {
        return err
    }
    return nil // commit
})
if err != nil {
    log.Printf("transaction failed: %v", err)
}
```

---

## Batch Operations

The batch API provides fine-grained control over bulk operations with chunking,
concurrency, retries, callbacks, and optional rollback.

### type BatchOperation

```go
type BatchOperation interface {
    Execute(ctx context.Context) (*BatchResult, error)
    Size() int
    EstimateMemory() int64
}
```

### Creating Batch Operations

```go
func (c *Collection) NewBatchInsert(entries []*VectorEntry, opts ...*BatchOptions) *BatchInsert
func (c *Collection) NewBatchUpdate(updates []*VectorUpdate, opts ...*BatchOptions) *BatchUpdate
func (c *Collection) NewBatchDelete(ids []string, opts ...*BatchOptions) *BatchDelete
```

### type BatchOptions

```go
type BatchOptions struct {
    ProgressCallback func(completed, total int)             `json:"-"`
    DetailedProgress func(progress *BatchProgress)          `json:"-"`
    ErrorCallback    func(item *BatchItemResult, err error) `json:"-"`
    ChunkSize        int                                    `json:"chunk_size"`
    MaxConcurrency   int                                    `json:"max_concurrency"`
    Timeout          time.Duration                          `json:"timeout"`
    MaxRetries       int                                    `json:"max_retries"`
    RetryDelay       time.Duration                          `json:"retry_delay"`
    FailFast         bool                                   `json:"fail_fast"`
    EnableRollback   bool                                   `json:"enable_rollback"`
}
```

`DefaultBatchOptions()` returns sensible defaults: `ChunkSize=1000`,
`MaxConcurrency=4`, `FailFast=false`, `Timeout=5m`, `MaxRetries=3`,
`RetryDelay=100ms`.

### type BatchResult

```go
type BatchResult struct {
    RollbackError    error              `json:"rollback_error,omitempty"`
    Errors           map[int]error      `json:"errors"`
    Items            []*BatchItemResult `json:"items"`
    Successful       int                `json:"successful"`
    Failed           int                `json:"failed"`
    Duration         time.Duration      `json:"duration"`
    RollbackRequired bool               `json:"rollback_required"`
}
```

### type BatchProgress

```go
type BatchProgress struct {
    LastError    error         `json:"last_error,omitempty"`
    Completed    int           `json:"completed"`
    Total        int           `json:"total"`
    Successful   int           `json:"successful"`
    Failed       int           `json:"failed"`
    CurrentChunk int           `json:"current_chunk"`
    TotalChunks  int           `json:"total_chunks"`
    ElapsedTime  time.Duration `json:"elapsed_time"`
    EstimatedETA time.Duration `json:"estimated_eta"`
    ItemsPerSec  float64       `json:"items_per_sec"`
}
```

### type VectorUpdate

```go
type VectorUpdate struct {
    Metadata map[string]interface{} `json:"metadata,omitempty"`
    ID       string                 `json:"id"`
    Vector   []float32              `json:"vector,omitempty"`
    Upsert   bool                   `json:"upsert"`
}
```

When `Upsert` is true, the update creates the record if it does not exist. When
false and the vector is nil, metadata-only update is performed.

### Batch Example

```go
entries := make([]*libravdb.VectorEntry, 0, 50000)
for i := 0; i < 50000; i++ {
    entries = append(entries, &libravdb.VectorEntry{
        ID:     fmt.Sprintf("vec_%d", i),
        Vector: randomVector(768),
    })
}

opts := libravdb.DefaultBatchOptions()
opts.ChunkSize = 2000
opts.MaxConcurrency = 8
opts.ProgressCallback = func(completed, total int) {
    fmt.Printf("\rProgress: %d/%d (%.1f%%)", completed, total,
        float64(completed)/float64(total)*100)
}

batch := col.NewBatchInsert(entries, opts)
result, err := batch.Execute(ctx)
if err != nil {
    log.Fatalf("batch insert failed: %v", err)
}
fmt.Printf("\nDone: %d successful, %d failed, took %v\n",
    result.Successful, result.Failed, result.Duration)
```

---

## Streaming Operations

Streaming operations provide backpressure-aware, high-throughput ingestion for
very large datasets.

### Creating Streaming Operations

```go
func (c *Collection) NewStreamingBatchInsert(opts ...*StreamingOptions) *StreamingBatchInsert
func (c *Collection) NewStreamingBatchUpdate(opts ...*StreamingOptions) *StreamingBatchUpdate
func (c *Collection) NewStreamingBatchDelete(opts ...*StreamingOptions) *StreamingBatchDelete
func (c *Collection) StreamFromReader(reader StreamingReader, opts ...*StreamingOptions) (*StreamingBatchInsert, error)
```

### type StreamingOptions

```go
type StreamingOptions struct {
    ProgressCallback      func(stats *StreamingStats)         `json:"-"`
    ErrorCallback         func(err error, entry *VectorEntry) `json:"-"`
    CompletionCallback    func(finalStats *StreamingStats)    `json:"-"`
    BufferSize            int                                 `json:"buffer_size"`
    ChunkSize             int                                 `json:"chunk_size"`
    MaxConcurrency        int                                 `json:"max_concurrency"`
    FlushInterval         time.Duration                       `json:"flush_interval"`
    MaxMemoryUsage        int64                               `json:"max_memory_usage"`
    BackpressureThreshold float64                             `json:"backpressure_threshold"`
    Timeout               time.Duration                       `json:"timeout"`
    EnableBackpressure    bool                                `json:"enable_backpressure"`
}
```

`DefaultStreamingOptions()` returns: `BufferSize=10000`, `ChunkSize=1000`,
`MaxConcurrency=4`, `FlushInterval=5s`, `MaxMemoryUsage=1GB`,
`BackpressureThreshold=0.8`, `Timeout=30m`, `EnableBackpressure=true`.

### Streaming Lifecycle

```go
stream := col.NewStreamingBatchInsert(opts)

// 1. Start background workers
if err := stream.Start(); err != nil {
    log.Fatal(err)
}

// 2. Send entries (blocks if backpressure is active)
for _, entry := range largeDataset {
    if err := stream.Send(entry); err != nil {
        log.Printf("send failed: %v", err)
    }
}

// 3. Close the input channel and wait for workers to finish
if err := stream.Close(); err != nil {
    log.Fatal(err)
}

// 4. Wait for all workers to drain
if err := stream.Wait(); err != nil {
    log.Fatal(err)
}

// 5. Read final statistics
stats := stream.Stats()
fmt.Printf("Processed %d entries in %v (%.0f/sec)\n",
    stats.TotalProcessed, stats.ElapsedTime, stats.ItemsPerSecond)
```

### type StreamingStats

```go
type StreamingStats struct {
    StartTime          time.Time        `json:"start_time"`
    LastUpdate         time.Time        `json:"last_update"`
    LastError          error            `json:"last_error,omitempty"`
    ErrorsByType       map[string]int64 `json:"errors_by_type,omitempty"`
    Status             string           `json:"status"`
    RecentErrors       []error          `json:"recent_errors,omitempty"`
    SuccessRate        float64          `json:"success_rate"`
    EstimatedETA       time.Duration    `json:"estimated_eta,omitempty"`
    BufferUtilization  float64          `json:"buffer_utilization"`
    TotalProcessed     int64            `json:"total_processed"`
    ErrorRate          float64          `json:"error_rate"`
    TotalReceived      int64            `json:"total_received"`
    ElapsedTime        time.Duration    `json:"elapsed_time"`
    CurrentMemoryUsage int64            `json:"current_memory_usage"`
    ActiveWorkers      int              `json:"active_workers"`
    QueuedItems        int              `json:"queued_items"`
    ItemsPerSecond     float64          `json:"items_per_second"`
    TotalFailed        int64            `json:"total_failed"`
    TotalSuccessful    int64            `json:"total_successful"`
    BackpressureActive bool `json:"backpressure_active"`
}
```

### Streaming Methods

```go
func (s *StreamingBatchInsert) Start() error
func (s *StreamingBatchInsert) Send(entry *VectorEntry) error
func (s *StreamingBatchInsert) SendBatch(entries []*VectorEntry) error
func (s *StreamingBatchInsert) Results() <-chan *StreamingResult
func (s *StreamingBatchInsert) Errors() <-chan error
func (s *StreamingBatchInsert) Stats() *StreamingStats
func (s *StreamingBatchInsert) Close() error
func (s *StreamingBatchInsert) Wait() error
```

`Send` blocks when the input buffer is full and backpressure is active. If the
buffer is full and backpressure is disabled, it returns `ErrBufferFull`.
`SendBatch` atomically submits multiple entries.

### type StreamingReader

```go
type StreamingReader interface {
    Read() (*VectorEntry, error)
    Close() error
}
```

Used with `StreamFromReader` to ingest from custom data sources.

```go
func NewChannelStreamingReader(ch <-chan *VectorEntry) *ChannelStreamingReader
```

---

## Graph Layer

The graph layer provides a property graph for managing edges and relationships
between vectors. It is an optional feature enabled via `WithGraph`.

### type Graph

```go
type Graph interface {
    BeginTxn() *graph.Txn
    AddEdge(txn *graph.Txn, src, tgt uint64, weight float32, kind uint8) error
    AddEdgeWithProperties(txn *graph.Txn, src, tgt uint64, weight float32, kind uint8, properties map[string]interface{}) error
    RemoveEdge(txn *graph.Txn, src, tgt uint64, kind uint8) error
    DropNodeEdges(txn *graph.Txn, nodeID uint64) error
    SetEdgeKindDirection(kind uint8, undirected bool)
    IsEdgeKindUndirected(kind uint8) bool
    Neighbors(nodeID uint64) ([]Edge, error)
    NeighborsWithProperties(nodeID uint64) ([]graph.EdgeView, error)
    NeighborsAtLSN(nodeID uint64, snapshotLSN uint64) ([]Edge, error)
    NeighborsAtLSNWithProperties(nodeID uint64, snapshotLSN uint64) ([]graph.EdgeView, error)
    Degree(nodeID uint64) (int, error)
    InboundNeighbors(nodeID uint64) ([]Edge, error)
    InboundNeighborsWithProperties(nodeID uint64) ([]graph.EdgeView, error)
    InboundDegree(nodeID uint64) (int, error)
    NeighborsAny(nodeID uint64, kindSet KindSet) ([]Edge, error)
    ForEachEdge(fn func(src, tgt uint64, edge Edge) bool)
    BFS(start uint64, maxDepth int, visit graph.VisitAction, bitset *graph.Bitset, frontier *graph.FrontierBuf) error
    BFSPattern(start uint64, edges []EdgePlan, maxDepth int, visit graph.VisitAction, bitset *graph.Bitset, frontier *graph.FrontierBuf) error
    GetBitset() (*graph.Bitset, error)
    PutBitset(b *graph.Bitset)
    GetFrontierBuf() (*graph.FrontierBuf, error)
    PutFrontierBuf(f *graph.FrontierBuf)
    RegisterVertexLabel(nodeID uint64, label string)
    GetLabelNodes(label string) []uint64
    Stats() graph.GraphStats
    GraphCentrality(nodeID uint64) float64
    CentralityAtLSN(nodeID uint64, snapshotLSN uint64) float64
    RecordPageRankPublication(snapshotLSN uint64, duration time.Duration)
    Close() error
}
```

### func NewGraph

```go
func NewGraph(config GraphConfig) (Graph, error)
```

Creates a new standalone graph instance.

### type GraphConfig

```go
type GraphConfig struct {
    EdgeSlots        int
    EdgeSlotSize     int
    EdgeShards       int
    PageSlots        int
    PageShards       int
    BitsetPoolSize   int
    FrontierPoolSize int
    ArenaPages       int
}
```

Zero-value fields use sensible defaults from the internal graph package.

### Hooks

```go
type InsertHook func(txn GraphTx, id uint64, vector []float32, metadata map[string]interface{}) error
type DeleteHook func(txn GraphTx, id uint64) error
```

Hooks are invoked during transaction commits, after the WAL write but before the
transaction is considered durable. `InsertHook` is called for each inserted
vector; `DeleteHook` for each deleted vector.

### type GraphTx

```go
type GraphTx interface {
    AddEdge(src, tgt uint64, weight float32, kind uint8) error
    RemoveEdge(src, tgt uint64, kind uint8) error
}
```

The graph transaction handle passed to hooks. Edges added/removed during a hook
are committed atomically with the vector mutation.

### type GraphFilter

```go
type GraphFilter interface {
    Test(idx uint64) bool
}
```

Used with `QueryBuilder.WithGraphFilter` to filter search candidates against a
pre-computed graph bitset.

---

## Configuration Options

### Database Options (`Option`)

All database options are functions of type `func(*Config) error`.

| Option | Signature | Description |
|--------|-----------|-------------|
| `WithCypherMultiPathMatch` | `(maxWork int) Option` | Positive work budget for grouped traversals. Zero disables them. |
| `WithDurability` | `(mode DurabilityMode) Option` | Defaults to `DurabilitySynchronous`. |
| `WithAsyncIndexing` | `(queueDepth, workers int) Option` | Queues HNSW construction separately from durable inserts. |
| `WithStoragePath` | `(path string) Option` | Sets the storage file path. Default: `"./data"`. |
| `WithMetrics` | `(enabled bool) Option` | Enables per-database operation totals via `db.Metrics()`. Default: `false`. |
| `WithTracing` | `(enabled bool) Option` | Enables distributed tracing spans. Default: `false`. |
| `WithMaxCollections` | `(max int) Option` | Maximum number of collections. Default: `100`. |
| `WithMaxConcurrentWrites` | `(max int) Option` | Bounds collection write execution parallelism. Default: `min(2, runtime.GOMAXPROCS(0))`. |
| `WithMaxWriteQueueDepth` | `(depth int) Option` | Bounds queued writers waiting for admission. Default: `128`. |
| `WithLogger` | `(logger Logger) Option` | Sets a logger for timing instrumentation during index rebuilds. |

### Collection Options (`CollectionOption`)

All collection options are functions of type `func(*CollectionConfig) error`.

**Dimension & Metric:**

| Option | Signature | Description |
|--------|-----------|-------------|
| `WithDimension` | `(dim int) CollectionOption` | Vector dimension (required). |
| `WithMetric` | `(metric DistanceMetric) CollectionOption` | Distance metric. |

**Index Configuration:**

| Option | Signature | Description |
|--------|-----------|-------------|
| `WithHNSW` | `(m, efConstruction, efSearch int) CollectionOption` | HNSW index parameters. |
| `WithFlat` | `() CollectionOption` | Brute-force exact search. |
| `WithIVFPQ` | `(nClusters, nProbes int) CollectionOption` | IVF-PQ index. |
| `WithAutoIndexSelection` | `(enabled bool) CollectionOption` | Automatic index selection by size. |
| `WithAutoIndexThresholds` | `(hnswThreshold, ivfpqThreshold int) CollectionOption` | Custom auto-index thresholds. |
| `WithSharding` | `(enabled bool) CollectionOption` | Enables sharding for HNSW/Flat indexes. |

**Vector Store:**

| Option | Signature | Description |
|--------|-----------|-------------|
| `WithRawVectorStoreMemory` | `() CollectionOption` | In-memory raw vector store (default). |
| `WithRawVectorStoreSlabby` | `(segmentCapacity int) CollectionOption` | Slabby-backed fixed-size vector store. |

**Persistence:**

| Option | Signature | Description |
|--------|-----------|-------------|
| `WithIndexPersistence` | `(enabled bool) CollectionOption` | Enable automatic index saves. |
| `WithPersistencePath` | `(path string) CollectionOption` | Path for automatic index saves. |
| `WithSaveInterval` | `(interval time.Duration) CollectionOption` | Interval between auto-saves. Default: `5m`. |

**Quantization:**

| Option | Signature | Description |
|--------|-----------|-------------|
| `WithQuantization` | `(config *quant.QuantizationConfig) CollectionOption` | Custom quantization config. |
| `WithProductQuantization` | `(codebooks, bits int, trainRatio float64) CollectionOption` | Product quantization. |
| `WithScalarQuantization` | `(bits int, trainRatio float64) CollectionOption` | Scalar quantization. |

**Memory Management:**

| Option | Signature | Description |
|--------|-----------|-------------|
| `WithMemoryLimit` | `(bytes int64) CollectionOption` | Maximum memory usage. |
| `WithMemoryMapping` | `(enabled bool) CollectionOption` | Enable OS memory mapping. |
| `WithCachePolicy` | `(policy CachePolicy) CollectionOption` | Cache eviction policy. |
| `WithMemoryConfig` | `(config *memory.MemoryConfig) CollectionOption` | Advanced memory config. |

**Metadata & Filtering:**

| Option | Signature | Description |
|--------|-----------|-------------|
| `WithMetadataSchema` | `(schema MetadataSchema) CollectionOption` | Define metadata field types. |
| `WithIndexedFields` | `(fields ...string) CollectionOption` | Index fields for fast filtering. |

**Batch Processing:**

| Option | Signature | Description |
|--------|-----------|-------------|
| `WithBatchConfig` | `(config BatchConfig) CollectionOption` | Full batch configuration. |
| `WithBatchChunkSize` | `(size int) CollectionOption` | Chunk size for batches. |
| `WithBatchConcurrency` | `(concurrency int) CollectionOption` | Max concurrency for batches. |

**Graph:**

| Option | Signature | Description |
|--------|-----------|-------------|
| `WithGraph` | `(g Graph) CollectionOption` | Attaches a graph instance to the collection. |

---

## Data Types

### type VectorEntry

```go
type VectorEntry struct {
    Metadata map[string]interface{} `json:"metadata,omitempty"`
    ID       string                 `json:"id"`
    Vector   []float32              `json:"vector"`
}
```

Input type for insert operations.

### type Record

```go
type Record struct {
    Metadata map[string]interface{} `json:"metadata,omitempty"`
    ID       string                 `json:"id"`
    Vector   []float32              `json:"vector"`
    Version  uint64                 `json:"version"`
    Ordinal  uint32                 `json:"ordinal"`
}
```

Output type for iteration and list operations. `Version` is a monotonically
increasing counter incremented on each update. `Ordinal` is the storage-level
slot identifier.

### type SearchResult

```go
type SearchResult struct {
    Metadata map[string]interface{} `json:"metadata,omitempty"`
    ID       string                 `json:"id"`
    Vector   []float32              `json:"vector,omitempty"`
    Version  uint64                 `json:"version"`
    Score    float32                `json:"score"`
    Ordinal  uint32                 `json:"ordinal,omitempty"`
}
```

A single search result. `Score` is a consumer-facing relevance score where
higher is always better. For cosine collections, this uses cosine similarity
semantics. Other metrics expose a normalized monotone relevance score.

### type SearchResults

```go
type SearchResults struct {
    Results []*SearchResult `json:"results"`
    Took    time.Duration   `json:"took"`
    Total   int             `json:"total"`
    Columns []string `json:"columns,omitempty"`
    ColumnTypes []uint16 `json:"column_types,omitempty"`
}
```

Complete search response. `Results` is ordered by descending score.

### type CollectionStats

```go
type CollectionStats struct {
    MemoryStats          *CollectionMemoryStats `json:"memory_stats,omitempty"`
    OptimizationStatus   *OptimizationStatus    `json:"optimization_status,omitempty"`
    RawVectorStoreStats  *RawVectorStoreStats   `json:"raw_vector_store_stats,omitempty"`
    IndexType            string                 `json:"index_type"`
    Name                 string                 `json:"name"`
    MemoryUsage          int64                  `json:"memory_usage"`
    Dimension            int                    `json:"dimension"`
    VectorCount          int                    `json:"vector_count"`
    LiveRecordCount      int                    `json:"live_record_count"`
    OrdinalUtilization   float64                `json:"ordinal_utilization"`
    NextOrdinal          uint32                 `json:"next_ordinal"`
    HasQuantization      bool                   `json:"has_quantization"`
    HasMemoryLimit       bool                   `json:"has_memory_limit"`
    MemoryMappingEnabled bool                   `json:"memory_mapping_enabled"`
}
```

### type CollectionMemoryStats

```go
type CollectionMemoryStats struct {
    Timestamp     time.Time `json:"timestamp"`
    PressureLevel string    `json:"pressure_level"`
    Total         int64     `json:"total"`
    Storage       int64     `json:"storage"`
    Index         int64     `json:"index"`
    Cache         int64     `json:"cache"`
    Quantized     int64     `json:"quantized"`
    MemoryMapped  int64     `json:"memory_mapped"`
    Limit         int64     `json:"limit"`
    Available     int64     `json:"available"`
}
```

### type RawVectorStoreStats

```go
type RawVectorStoreStats struct {
    Backend             string  `json:"backend"`
    VectorCount         int     `json:"vector_count"`
    Dimension           int     `json:"dimension"`
    BytesPerVector      int     `json:"bytes_per_vector"`
    MemoryUsage         int64   `json:"memory_usage"`
    ReservedBytes       int64   `json:"reserved_bytes"`
    ReservedDataBytes   int64   `json:"reserved_data_bytes"`
    ReservedMetaBytes   int64   `json:"reserved_meta_bytes"`
    ReservedGuardBytes  int64   `json:"reserved_guard_bytes"`
    LiveBytes           int64   `json:"live_bytes"`
    FreeBytes           int64   `json:"free_bytes"`
    CapacityUtilization float64 `json:"capacity_utilization"`
}
```

### type DatabaseStats

```go
type DatabaseStats struct {
    Collections     map[string]*CollectionStats `json:"collections"`
    CollectionCount int                         `json:"collection_count"`
    MemoryUsage     int64                       `json:"memory_usage"`
    Uptime          time.Duration               `json:"uptime"`
}
```

### type GlobalMemoryUsage

```go
type GlobalMemoryUsage struct {
    Timestamp         time.Time                         `json:"timestamp"`
    Collections       map[string]*CollectionMemoryStats `json:"collections"`
    TotalMemory       int64                             `json:"total_memory"`
    TotalIndex        int64                             `json:"total_index"`
    TotalCache        int64                             `json:"total_cache"`
    TotalQuantized    int64                             `json:"total_quantized"`
    TotalMemoryMapped int64                             `json:"total_memory_mapped"`
}
```

### type OptimizationOptions

```go
type OptimizationOptions struct {
    RebuildIndex bool `json:"rebuild_index"`
    OptimizeMemory bool `json:"optimize_memory"`
    CompactStorage bool `json:"compact_storage"`
    UpdateQuantization bool `json:"update_quantization"`
    ForceIndexTypeSwitch bool `json:"force_index_type_switch"`
}
```

### type OptimizationStatus

```go
type OptimizationStatus struct {
    LastOptimization         time.Time `json:"last_optimization"`
    RecommendedOptimizations []string  `json:"recommended_optimizations,omitempty"`
    InProgress               bool      `json:"in_progress"`
    CanOptimize              bool      `json:"can_optimize"`
}
```

### type BatchConfig

```go
type BatchConfig struct {
    ChunkSize int `json:"chunk_size"`
    MaxConcurrency int `json:"max_concurrency"`
    FailFast bool `json:"fail_fast"`
    TimeoutPerChunk time.Duration `json:"timeout_per_chunk"`
}
```

---

## Constants

### type DistanceMetric

```go
type DistanceMetric int

const (
    L2Distance     DistanceMetric = iota // Euclidean (L2) distance
    InnerProduct                         // Dot product similarity
    CosineDistance                       // Cosine distance
)
```

### type IndexType

```go
type IndexType int

const (
    HNSW  IndexType = iota // Hierarchical Navigable Small World
    IVFPQ                  // Inverted File with Product Quantization
    Flat                   // Brute-force exact search
)
```

### type CachePolicy

```go
type CachePolicy int

const (
    LRUCache  CachePolicy = iota // Least Recently Used
    LFUCache                     // Least Frequently Used
    FIFOCache                    // First In, First Out
)
```

### type FieldType

```go
type FieldType int

const (
    StringField      FieldType = iota // string
    IntField                          // int
    FloatField                        // float64
    BoolField                         // bool
    TimeField                         // time.Time
    StringArrayField                  // []string
    IntArrayField                     // []int
    FloatArrayField                   // []float64
)
```

### type MetadataSchema

```go
type MetadataSchema map[string]FieldType
```

Defines the expected types of metadata fields. Call `schema.Validate()` to
check for empty field names or invalid field type values.

---

## Error Handling

### Sentinel Errors

```go
// Lifecycle
var ErrDatabaseClosed     = errors.New("database is closed")
var ErrCollectionClosed   = errors.New("collection is closed")
var ErrCollectionExists   = errors.New("collection already exists")
var ErrTooManyCollections = errors.New("maximum number of collections exceeded")
var ErrCollectionNotFound = errors.New("collection not found")

// Validation
var ErrInvalidDimension   = errors.New("invalid vector dimension")
var ErrDimensionMismatch  = errors.New("collection dimension does not match")
var ErrInvalidK           = errors.New("k must be positive")
var ErrEmptyIndex         = errors.New("index is empty")

// Streaming
var ErrBackpressureActive = errors.New("backpressure is active, cannot send more data")
var ErrStreamingStopped   = errors.New("streaming operation has been stopped")
var ErrStreamingTimeout   = errors.New("streaming operation timed out")
var ErrBufferFull         = errors.New("streaming buffer is full")
var ErrWriteQueueFull     = errors.New("write queue is full")

// Memory
var ErrMemoryLimitExceeded    = errors.New("memory limit exceeded")
var ErrMemoryPressureCritical = errors.New("critical memory pressure detected")
var ErrMemoryMappingFailed    = errors.New("memory mapping operation failed")

// Quantization
var ErrQuantizationNotTrained     = errors.New("quantizer not trained")
var ErrQuantizationTrainingFailed = errors.New("quantization training failed")
var ErrQuantizationCorrupted      = errors.New("quantization data corrupted")

// Index
var ErrIndexCorrupted       = errors.New("index data corrupted")
var ErrIndexTypeMismatch    = errors.New("index type mismatch")
var ErrIndexRebuildRequired = errors.New("index rebuild required")

// Filter
var ErrFilterInvalid         = errors.New("invalid filter expression")
var ErrFilterExecutionFailed = errors.New("filter execution failed")
```

### type VectorDBError

```go
type VectorDBError struct {
    Timestamp      time.Time      `json:"timestamp"`
    Details        any            `json:"details,omitempty"`
    Cause          error          `json:"cause,omitempty"`
    Context        *ErrorContext  `json:"context,omitempty"`
    Message        string         `json:"message"`
    Code           ErrorCode      `json:"code"`
    Severity       ErrorSeverity  `json:"severity"`
    RecoveryAction RecoveryAction `json:"recovery_action"`
    RetryCount     int            `json:"retry_count"`
    MaxRetries     int            `json:"max_retries"`
    Retryable      bool           `json:"retryable"`
}
```

Structured error with machine-readable codes, severity levels, recovery hints,
and chaining via `Unwrap()`.

### type ErrorCode

```go
type ErrorCode int

const (
    ErrCodeUnknown             ErrorCode = iota
    ErrCodeInvalidVector
    ErrCodeIndexCorrupted
    ErrCodeStorageFailure
    ErrCodeMemoryExhausted
    ErrCodeTimeout
    ErrCodeRateLimited
    ErrCodeMemoryPressure
    ErrCodeMemoryMappingFailure
    ErrCodeCacheFailure
    ErrCodeQuantizationFailure
    ErrCodeQuantizationCorruption
    ErrCodeQuantizationTraining
    ErrCodeBatchFailure
    ErrCodeBatchTimeout
    ErrCodeBatchSizeLimit
    ErrCodeIndexFailure
    ErrCodeIndexRebuild
    ErrCodeFilterFailure
    ErrCodeFilterInvalid
)
```

### type ErrorSeverity

```go
type ErrorSeverity int

const (
    SeverityInfo     ErrorSeverity = iota
    SeverityWarning
    SeverityError
    SeverityCritical
    SeverityFatal
)
```

### type RecoveryAction

```go
type RecoveryAction int

const (
    RecoveryNone                 RecoveryAction = iota
    RecoveryRetry
    RecoveryFallback
    RecoveryGracefulDegradation
    RecoveryRestart
    RecoveryRebuild
)
```

### Creating Structured Errors

```go
func NewVectorDBError(code ErrorCode, message string, retryable bool) *VectorDBError
func NewVectorDBErrorWithContext(code ErrorCode, message string, retryable bool, component, operation string) *VectorDBError
```

Builder methods on `*VectorDBError`:

```go
func (e *VectorDBError) WithCause(cause error) *VectorDBError
func (e *VectorDBError) WithSeverity(severity ErrorSeverity) *VectorDBError
func (e *VectorDBError) WithRecoveryAction(action RecoveryAction) *VectorDBError
func (e *VectorDBError) WithMetadata(key string, value interface{}) *VectorDBError
func (e *VectorDBError) WithRequestID(requestID string) *VectorDBError
```

### Error Handling Example

```go
_, err := col.Search(ctx, queryVec, 10)
if err != nil {
    var vdbErr *libravdb.VectorDBError
    if errors.As(err, &vdbErr) {
        switch vdbErr.Code {
        case libravdb.ErrCodeMemoryExhausted:
            // trigger memory reclamation
        case libravdb.ErrCodeIndexCorrupted:
            // rebuild index
        }
        if vdbErr.IsRetryable() {
            // retry with backoff
        }
    } else if errors.Is(err, libravdb.ErrCollectionClosed) {
        // collection was closed, re-open or fail
    }
}
```

### type BatchError

```go
type BatchError struct {
    Timestamp   time.Time              `json:"timestamp"`
    Cause       error                  `json:"cause,omitempty"`
    ItemErrors  map[int]error          `json:"item_errors,omitempty"`
    Metadata    map[string]interface{} `json:"metadata,omitempty"`
    Message     string                 `json:"message"`
    Operation   string                 `json:"operation"`
    BatchSize   int                    `json:"batch_size"`
    Failed      int                    `json:"failed"`
    Processed   int                    `json:"processed"`
    Code        BatchErrorCode         `json:"code"`
    Duration    time.Duration          `json:"duration"`
    Recoverable bool                   `json:"recoverable"`
    Retryable   bool                   `json:"retryable"`
}
```

Batch-specific error with per-item error tracking.

```go
func NewBatchError(code BatchErrorCode, operation, message string, batchSize int) *BatchError
```

---

## Health & Observability

### type HealthStatus

```go
type HealthStatus struct {
    Timestamp  time.Time              `json:"timestamp"`
    Components map[string]HealthLevel `json:"components"`
    Details    map[string]any         `json:"details,omitempty"`
    Overall    HealthLevel            `json:"overall"`
}
```

### type HealthLevel

```go
type HealthLevel int

const (
    HealthUnknown   HealthLevel = iota
    HealthHealthy
    HealthDegraded
    HealthUnhealthy
    HealthCritical
)
```

### type HealthCheck

```go
type HealthCheck func(ctx context.Context) (HealthLevel, error)
```

### type SystemHealthMonitor

```go
type SystemHealthMonitor interface {
    GetHealthStatus() HealthStatus
    RegisterHealthCheck(name string, check HealthCheck) error
    UnregisterHealthCheck(name string) error
    Start(ctx context.Context) error
    Stop() error
}
```

### type CircuitBreaker

```go
type CircuitBreaker interface {
    Execute(ctx context.Context, fn func() error) error
    State() string
    Reset()
}
```

### type GracefulDegradationManager

```go
type GracefulDegradationManager interface {
    HandleMemoryPressure(ctx context.Context, pressureLevel int) error
    HandleQuantizationFailure(ctx context.Context, fallbackEnabled bool) error
    HandleIndexCorruption(ctx context.Context, rebuildEnabled bool) error
    GetDegradationLevel() int
    SetDegradationLevel(level int) error
}
```

### Recovery Orchestration

```go
func NewErrorRecoveryManager() *ErrorRecoveryManager
func NewAutomaticRecoveryOrchestrator(erm *ErrorRecoveryManager) *AutomaticRecoveryOrchestrator
```

The `ErrorRecoveryManager` coordinates pluggable recovery strategies per error
code. The `AutomaticRecoveryOrchestrator` provides cross-component recovery
coordination with attempt tracking and statistics.

```go
type RecoveryStats struct {
    ByErrorCode        map[ErrorCode]int `json:"by_error_code"`
    ByComponent        map[string]int    `json:"by_component"`
    ByRecoveryType     map[string]int    `json:"by_recovery_type"`
    TotalAttempts      int               `json:"total_attempts"`
    SuccessfulAttempts int               `json:"successful_attempts"`
    SuccessRate        float64           `json:"success_rate"`
    TotalDuration      time.Duration     `json:"total_duration"`
    AverageDuration    time.Duration     `json:"average_duration"`
}
```

---

## Logger Interface

```go
type Logger interface {
    Printf(format string, v ...interface{})
}
```

Compatible with the standard library's `log.Printf` signature. Set via
`WithLogger`. When set, the database emits timing instrumentation for index
rebuilds during transaction commits.

---

## Migration

```go
func Migrate(ctx context.Context, path string) error
```

Migrates a v1-format database at `path` to the current format. Returns an error
if the path does not contain a valid v1 database or migration fails.
`Open` handles this automatically; call `Migrate` directly only for pre-flight
migration or offline maintenance.

## Committed change feed

`Database.ChangeCheckpoint(ctx)` captures an opaque consumer checkpoint.
`Database.ReadChanges(ctx, after, limit)` returns compact record/graph mutation
references with bounded pagination and transaction positions. See
[the change-feed contract](change-feed.md) for bootstrap, history lineage, split
transactions, upgrade boundaries and retention semantics.
