# SQL graph ingestion regression checks

## What grows with the workload

For a batch of B distinct fresh physical IDs against N committed rows, the
old SQL conflict path loaded N rows and performed BN + B(B−1)/2 comparisons.
The ID path now probes only distinct input keys and stages changes in input
order. An empty Record represents a missing ID. Storage rejects empty IDs.

At a pinned epoch the base version comes from GetAtLSN. Previously staged
record mutations are replayed against the requested keys once per statement.
A batch needs O(B) additional map space. This bound excludes storage,
constraints, historical version traversal and transaction validation.
DO UPDATE still inspects earlier transaction mutations during validation.
Non-ID targets retain their existing general comparison path.

Graph endpoint visibility tracks the latest presence change for each touched
key. The first lookup includes index construction. Subsequent lookups replay
only newly appended mutations. A rollback behind the index cursor discards
the index, including when a different mutation later occupies the same slot.
This saves work when records and edges share an epoch. An edge-only epoch
with no record mutations skips the index.

## Reproduction

Run from the module root on an otherwise idle machine.

```sh
go test ./libravdb -run 'Conflict|Upsert|EndpointVisibility|Savepoint' -count=1
go test ./libravdb -run '^$' -bench '^BenchmarkSQLConflictScale$' -benchmem -benchtime=5x -count=3
go test ./libravdb -run '^$' -bench '^BenchmarkEpochEndpointVisibility$' -benchmem -benchtime=200x -count=3
```

Use identical benchmark files on both revisions. Avoid comparing elapsed
times from different machines or using timing as a correctness gate. The
row-count tests check SQL instrumentation, including a graph-table hit,
a miss and repeated assignments. They count examined records, not probes.

## Local measurements

Apple M2, darwin/arm64, Go 1.25.7, base 4af6e49f. Single diagnostic runs,
with other processes active. Each SQL operation covers 64 rows after
preloading 32,768. Endpoint measurements average 200 lookups of one
provisional node after staging 4,096 records, including cold index creation.

| Operation | Base time | Patched time | Base bytes/op | Patched bytes/op |
| --- | ---: | ---: | ---: | ---: |
| Fresh ID upsert | 69.24 ms | 10.14 ms | 30,639,724 | 319,192 |
| Existing ID update | 50.13 ms | 7.95 ms | 30,910,340 | 449,363 |
| Epoch endpoint | 244.40 µs | 0.69 µs | 426,010 | 1,967 |

An isolated Python PCF replay used two native builds, eight documents,
4,096 distinct entities per document, 240 ASCII characters per entity,
64-row SQL batches and one separate edge epoch per document. Each entity
had one document-to-entity edge. The ID lookup and transaction-copy
changes reduced elapsed time from 28.46 to 8.65 seconds and peak RSS
from 351 to 325 MiB. This replay preceded the mixed-epoch optimization.
It did not include PDF extraction or the live corpus.

A separate sampled Go heap profile after GC with 32,768 graph records and
32,767 edges showed about 35 MiB in use, including about 10.5 MiB attributed
to metadata cloning and 4.2 MiB to change columns. This profile excludes
Python, native mappings and off-heap vectors. It cannot establish the cause
of an external process's resident memory.

## Allocation and memory follow-up

The reference for this section includes the ID fast path above. The older
unique benchmark constructed SQL inside its timer. The corrected harness
excludes statement construction, database setup, seeding and teardown. It
still measures parsing, execution, storage and index publication.

```sh
GOMAXPROCS=1 go test -p 1 ./libravdb -run '^$' -bench '^Benchmark(UniqueBatch|HNSWDeleteBatch)$' -benchtime=3x -count=3 -benchmem
```

Use fixed iteration counts because fresh inserts grow the table and the
delete benchmark seeds 512 plus the iteration count. Each unique operation
submits 32 rows after an initial 256. Each HNSW operation deletes one row
from an eight-dimensional vector collection with M=8.

| Operation | Before allocs/op | After allocs/op | Before bytes/op | After bytes/op |
| --- | ---: | ---: | ---: | ---: |
| Unique batch | 39,491 | 1,086 | 6,560,005 | 182,312 |
| HNSW delete | 2,748 | 168 | 1,022,680 | 542,616 |

The baseline is one three-iteration run. Patched results are medians of three
three-iteration runs. The unique runs each measured 1,086 allocations and
the delete runs measured 168, 168 and 169. Go heap counters exclude off-heap
arenas, memory mappings and Python allocations. The omitted benchmark input
construction accounted for about 101 allocations per unique batch.

### Secondary keys

The SQL statement now maintains a map from key to physical ID. Keys change
in statement order. Composite strings use byte lengths so an embedded zero
byte cannot make distinct tuples equal. SQL NULL contributes no binding.
With a single text key on ordinary single-file storage, the executor copies
only matching rows and requested physical IDs. Other layouts retain general
record visibility. The secondary key index is temporary. Building it still
takes one pass over N records per statement and O(N) key storage. Additional
constraints can require separate validation.

### HNSW

The write lock protects a private copy of the existing link topology. The
copy verifies every ordinal, ID and vector against storage, recreates node
storage and copies both directions of each level. Only a fully prepared
candidate can replace the live index after durable commit. Vector updates,
mismatches and unsupported configurations fall back to rebuilding. The
initial batch cutoff is 1/16 of the index, a tuning heuristic. The cost
remains linear in copied vector data and topology plus local edits. The
coordination ring is initialized on first graph insertion. A private copy
still needs new pools, and approximate search can choose different neighbors
than a rebuild. Exact equivalence of rankings is not guaranteed.

### Graph edges

SQLSession.add_outgoing_edges takes an explicit source table, source ID,
edge type, target table and ordered list of target IDs in an open epoch.
It resolves the shared source once and validates the entire destination
list before staging. Roll back on errors. General SQL still supports edge
properties and heterogeneous endpoints. PCF falls back to SQL when the
SDK or native library lacks the entry point.

For three batches of 2,048 edges, the old Python loop and native call both
returned 6,144 rows through MATCH. Median edge plus commit time was 62.0 ms
and 25.6 ms respectively. The sparse reverse-index comparison used four
batches of 4,096 edges. Both returned 16,384 rows. Peak process RSS via
macOS time -l fell from 252,313,600 to 168,509,440 bytes. Elapsed time in
that pair rose from 3.77 s to 4.31 s. These were separate synthetic runs
on a shared machine. The singleton map trades a shard lookup for avoiding
one 4 KiB page per property-free destination of in-degree one. A second
incoming edge promotes the first edge to normal page storage. A promoted
page stays paged until retirement.

A follow-up comparison rebuilt the final native library with and without
the reverse-index change, holding the other optimizations constant. Each
process used the same four-document Python harness and a new database.
Run order was paged, compact, compact, paged, paged, compact. All six
MATCH queries returned 16,384 edges.

| Reverse layout | Real seconds | Peak RSS bytes | Median RSS |
| --- | --- | --- | ---: |
| Paged | 3.94, 3.59, 3.45 | 245563392, 251166720, 243597312 | 234.2 MiB |
| Compact | 3.52, 3.43, 3.40 | 208224256, 180748288, 181288960 | 172.9 MiB |

Median RSS decreased by 26.2%. The initial elapsed-time increase did not
repeat. The sample is too small to infer a general throughput improvement
from the memory layout alone. The allocation tests and this comparison
do not measure the running certification process.

## Correctness checks and scope

The Go tests cover failed WAL publication, rollback, candidate ownership,
reopen and nearest-neighbor lookup, key-changing updates, tuple framing,
graph promotion and an invalid destination after a valid prefix. The SDK
test exercises Unicode IDs, error handling, commit and reopen. Use a rebuilt
native library with the matching Python sources. An already loaded library
will continue executing its original code.

Manual Boolean models checked the exclusivity and coverage of dispatch
choices for conflict scope, reverse page promotion and candidate publication.
The existing Go loop exceeded the automatic extractor's supported subset.
The models assume valid operation kinds, exclusive collection writes during
copy and ordered mutation replay. They omit allocator failures, concurrent
interleavings and search quality. Independent enumeration over two IDs,
four mutations, all cursor and rewind positions and one new mutation
matched full endpoint replay in 420,175 cases. These checks do not establish
equivalence of the complete database implementation.
