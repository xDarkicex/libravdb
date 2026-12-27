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

### Large snapshots and upgrades

The [snapshot writer](../../internal/storage/singlefile/snapshot_stream.go)
uses the original 16-byte chunk header through 4,294,967,295 payload bytes.
Starting at 4 GiB, it writes a 16-byte header containing `LVS6`, a CRC32C
of the payload and a little-endian 64-bit payload length. Both metapages
already have 64-bit length fields. Recovery checks the file extent and the
selected metapage length before decoding the snapshot.

**Upgrade every process that opens the store before crossing 4 GiB.**
The first published wide snapshot upgrades the file header to version 6.
Older binaries reject that version, even if later checkpoints shrink.
The new reader accepts earlier files, including legacy snapshots between
2 and 4 GiB. Keep a pre-upgrade copy if rollback is required. WAL and
index chunks retain their separate 2 GiB limits.

At an estimated 3 GiB the encoder switches to streaming inline v9 records
through a private file in the destination directory. It flushes at record
boundaries with a 4 MiB buffer target and checks the checksum again during
the copy. Allow disk space for the temporary image and the output alongside
the original file. Compaction can also need space for its replacement file.
On macOS and Linux the reader can map the payload read-only. Recovery still
scans the full snapshot for integrity, and record directories and historical
versions require memory. Platforms without mapping use a full buffered read.

### Page-addressable snapshots

When a collection reaches 4,096 stored records, the next checkpoint can
write [snapshot codec v10](../../internal/storage/singlefile/snapshot_pages.go).
The writer retains v9 for smaller stores and falls back to v9 if page
offsets or directory extents would exceed their encoding limits. This reader accepts earlier
formats. **Keep a pre-upgrade copy if you may need to roll back.** Older
binaries cannot read v10 checkpoints. A backup made by the new binary can
also use v10.

The record directory holds relative byte offsets for large live payloads.
Pages target 64 KiB and end at record boundaries. A single large record can
extend a page beyond that target. On macOS and Linux the reader can map
immutable snapshots read-only. It uses a buffered copy when mapping is
unavailable or legacy catalog relocation could move the snapshot.

The full recovery path verifies the chunk checksum, each page checksum, record boundaries
and metadata encoding before publishing the directory. A damaged candidate
leaves the previous metapage eligible for recovery. The engine decodes
vectors and metadata independently on first access and keeps validated
[change references](../../internal/storage/singlefile/snapshot_changes.go)
by offset. This still requires reading the snapshot during recovery. When
measuring startup, report the first query separately and specify whether
the OS file cache was warm.

### Demand paging on writable opens

A synchronous checkpoint or vacuum can append an optional
[page directory](../../internal/storage/singlefile/demand_build.go) to the
index chunk in the same file. This requires v10, complete B-tree images,
bounded ordinal and node ranges, no tombstones, and an empty or add-only
graph history. The extra data includes sorted primary leaves, ordinal and
reverse lookup pages, and both directions of graph adjacency. Large row
values still live in the original snapshot pages.

On macOS and Linux, open checks the root checksum, snapshot identity and
WAL boundary, then maps the immutable regions. Point reads and traversal
check CRC32C on first access to each referenced page. A corrupt page can
therefore surface as a query error after a successful open. The first
indexed metadata lookup checks the secondary images and indexes the
offsets of their posting lists. Only requested lists are decoded.

### Short-lived writable handles

A small synchronous write reads the affected records and appends the
normal transaction to the WAL inside the same database file. The writer
still syncs the WAL before acknowledging the commit. Close can leave up to
1 MiB of these synced transactions after an eligible checkpoint. No daemon
or sidecar is needed. On reopen, the engine checks and replays that suffix
over the paged base. Reads combine the changed rows with the saved primary,
secondary and graph indexes. The limit counts bytes across successive opens.

A larger suffix, an unsupported transaction, an incomplete frame, a missing
root or an unavailable mapping takes the standard recovery path. An active
handle can switch to full recovery for a peer refresh, a scan, a historical
read or a checkpoint. It reconstructs the full directory and history from
the original snapshot and the exact WAL prefix already applied. Ordered
range cursors and larger primary deltas materialize the affected B-tree.
Measure open, the first operation and close separately when timing a CLI.

## Retained history

A snapshot handle pins a read view. Close it promptly to release the pin.
Historical reads can fail after compaction has removed required versions.
A graph range additionally needs the relevant commit history. Compare
[projected graph results](../queries/temporal.md#querying-graph-history)
to answer when a query changed. Consume [mutation references](../api/change-feed.md)
to track writes. A feed page can split a transaction, so consumers that
publish atomic changes must buffer until the transaction boundary.
