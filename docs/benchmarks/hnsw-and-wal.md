# HNSW construction, durable writes and restart

These historical measurements come from the original README. The source revision was not recorded. Use the commands below to establish a baseline for your checkout.

These are local Apple M2 measurements with Go 1.25 and 768-dimensional
`float32` vectors. HNSW construction numbers marked graph-ready preload vector
storage outside the timed region so graph topology cost is not confused with
the required owned-vector copy. Results are workload and hardware dependent;
use the commands below on deployment hardware.

## HNSW Construction And Search

The primary scale fixture contains 50,000 deduplicated LongMemEval messages and
100 held-out queries embedded with Nomic Embed Text v1.5 Q8 GGUF at 768
dimensions. Exact brute-force squared-L2 top-10 results provide ground truth.
Fixture SHA-256:
`a176d920c50b0d8e635c522e1452b4f282c0c99b9b223089c66a9ae86bf4a243`.

| Configuration | Graph-ready inserts/s | Recall@10, ef=200 | Higher-ef / repair outcome |
|---|---:|---:|---|
| `M=36`, serial | 628 | 1.000 | Exact at ef=200 and ef=300 |
| `M=36`, four workers | 1,706-1,929 | 0.996-1.000 | Schedule-dependent; some misses persisted through ef=300 |
| `M=24`, four workers | 2,602 | 0.998 | 0.999 from ef=216 through ef=300 |
| `M=16`, four workers | 2,946-3,408 | 0.996-0.998 | Up to 0.999 at ef=300 across repeated builds |
| `M=16`, serial | 1,122 | 0.999 | 1.000 at ef=300 |
| `M=36`, four workers plus synchronous repair | 1,246 | 1.000 | Repaired 47,445 of 50,000 nodes |

At `M=16` and `efSearch=200`, search measured approximately 0.33-0.39 ms
p50 and 0.66-0.78 ms p99. The exact serial `M=36` control measured p50
0.634 ms and p99 1.240 ms at ef=200.

Concurrent topology quality is schedule-dependent. Increasing `efSearch`
repairs shallow misses, but some concurrent builds retain topology misses
through ef=300. Blanket repair restores exact recall but touches almost the
entire graph and gives back most of the construction throughput.

The separate 5k normalized-random fixture remains an adversarial isotropic
topology test. On that fixture the ARM64 path produced 873.5 graph inserts/s at
`M=36`, recall@10=1.000, and 0 B/op with 0 allocs/op in HNSW traversal. It is
not presented as the production semantic workload.

Run the checked-in 5k parameter and concurrency benchmarks:

```bash
go test ./internal/index/hnsw \
  -run '^$' \
  -bench 'BenchmarkHNSWNomic768(BuildParam|Concurrent)' \
  -benchtime=1x \
  -count=1 \
  -benchmem
```

The 50k semantic benchmark needs the external fixture described in
[the fixture guide](semantic-scale.md).

```bash
LIBRAVDB_SEMANTIC_FIXTURE=/tmp/nomic-longmemeval-50k-gguf-q8.semantic.f32 \
go test ./internal/index/hnsw \
  -run '^$' \
  -bench '^BenchmarkHNSWSemanticScale$' \
  -benchtime=1x \
  -count=1 \
  -v
```

## Durable WAL And Asynchronous HNSW

The active WAL is the WAL inside `internal/storage/singlefile`, not the
standalone graph-store WAL package. These measurements include the canonical
768d vector write and synchronous durability acknowledgement, but exclude HNSW
construction unless stated otherwise.

| Workload | Measured result | WAL group occupancy |
|---|---:|---:|
| Durable, 8 pending writers | approximately 1.44k writes/s | 7.99 entries/transaction |
| Durable, 32 pending writers | 5.44k-5.61k writes/s | 31.88-31.93 entries/transaction |
| Durable 256-entry batches | approximately 49k vectors/s | 256 entries/transaction |
| Async HNSW, retained 28-entry/5 ms policy | 4.00k-4.40k durable acknowledgements/s; 3.33k-3.61k graph-ready/s | 28.4-28.7 entries/transaction |

Later off-heap WAL request and reusable descriptor work reduced the integrated
async HNSW path to approximately 537-548 B/op and 5 allocations/op while
retaining roughly 6.3k accepted writes/s when the bounded index queue has
capacity. Accepted throughput is not graph-ready throughput: once the queue is
full, backpressure forces the two rates to converge.

Reproduce the WAL and integrated asynchronous-index measurements:

```bash
go test ./internal/storage/singlefile \
  -run '^$' \
  -bench '^BenchmarkWALInsertConcurrent$' \
  -benchtime=3000x \
  -count=3 \
  -benchmem

go test ./libravdb \
  -run '^$' \
  -bench '^BenchmarkCollectionAsyncHNSWInsert$' \
  -benchtime=5000x \
  -count=3 \
  -benchmem
```

Restart benchmarks cover persisted-index loading and forced rebuild fallback:

```bash
go test ./libravdb \
  -run '^$' \
  -bench '^BenchmarkRestart.*(Persisted|Rebuild)$' \
  -benchtime=1x \
  -benchmem
```
