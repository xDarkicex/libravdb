# Storage, transactions and recovery

## What persists

[Database.Open](../../libravdb/database.go) opens a file through
[internal/storage/singlefile](../../internal/storage/singlefile/engine.go).
The engine manages fixed pages and an append stream in the same database
file. A header identifies the file. Two metapages point to recovery
candidates. Checkpoints capture database state and the last applied log
sequence number (LSN). Index snapshots can be persisted alongside that state.

Use a file path and close the database when finished. Keep the database
and any associated feed metadata together when managing a deployment.
See [change feed persistence](../api/change-feed.md#persistence-and-cost)
for platform-specific constraints.

## Write boundaries

| Operation | Boundary |
| --- | --- |
| [Collection transaction](../../libravdb/tx.go) | `WithTx` commits on callback success and rolls back on callback error. `WithTxReceipt` returns the commit position. |
| [Epoch](../../libravdb/epoch_tx.go) | A pinned base snapshot plus staged record, vector and graph changes. A savepoint allows rollback within the epoch. |
| [Graph edge batch](../benchmarks/graph-edge-batches.md) | An independent SQL edge insert commits the batch together. In an epoch it joins the surrounding transaction. |

An epoch can create records and link them before committing. At commit,
the engine assigns graph node IDs and maps provisional edge endpoints to
those IDs. The record and graph frames enter one write-ahead log (WAL)
transaction. See the [record and edge atomicity tests](../../libravdb/epoch_graph_record_atomic_test.go).
Use the commit receipt when identifying your own write. Reading the latest
LSN separately can observe a later writer.

The commit lock coordinates append order and LSN assignment. Synchronous
durability enables WAL sync. With [asynchronous indexing](../configuration/configuration.md#database-settings),
HNSW construction can lag the durable insert. Owning a commit token alone
does not establish that background indexing has finished.

## Reopening a file

1. `openExistingWithHeader` reads the file identity. `selectRecoveryCandidate`
   checks the metapages and their referenced state. Opening fails if no
   candidate can be recovered.
2. The engine restores state and the last applied LSN from the chosen
   checkpoint. WAL replay accounts for committed work after that boundary,
   including graph mutations.
3. Index restoration uses persisted index data where available. Include
   rebuild time when measuring startup on a database without saved indexes.

## Retained history

A snapshot handle pins a read view. Close it promptly to release the pin.
Historical reads can fail after compaction has removed required versions.
A graph range additionally needs the relevant commit history. Compare
[projected graph results](../queries/temporal.md#querying-graph-history)
to answer when a query changed. Consume [mutation references](../api/change-feed.md)
to track writes. A feed page can split a transaction, so consumers that
publish atomic changes must buffer until the transaction boundary.
