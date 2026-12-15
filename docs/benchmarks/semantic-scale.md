# Semantic HNSW Scale Validation

## Purpose

The existing 5k/768d benchmark uses normalized random vectors. It is useful as
an isotropic stress test, but it does not represent the clustered geometry of
production text embeddings. `BenchmarkHNSWSemanticScale` adds an opt-in scale
check over real Nomic embeddings without adding a 154 MB fixture to Git or CI.

The initial fixture uses:

- 50,000 deduplicated LongMemEval conversation messages.
- 100 held-out LongMemEval questions.
- Nomic Embed Text v1.5 Q8 GGUF, 768 dimensions, normalized float32 output.
- Document text truncated to 512 Unicode characters, matching a normal memory
  chunk rather than exercising the model's long-context path.
- Exact brute-force top-10 truth computed with LibraVDB's SIMD L2 kernels.

The question labels are not used as ground truth. Recall measures whether HNSW
returns the exact nearest vectors under squared L2 for the generated embedding
space.

## Generate

The generator imports the embedding engine from the sibling `libravdbd`
module, so run it with that module as the working directory. Metal access is
required on macOS.

```sh
cd ../libravdbd

LIBRAVDB_LLAMA_LIB=/opt/homebrew/opt/libravdbd/models/llama/llama-darwin-arm64/lib/libllama.dylib \
go run ../libraVDB/scripts/semanticfixture/generate.go \
  -backend gguf \
  -corpus ./data/longmemeval_s_cleaned.json \
  -model /opt/homebrew/opt/libravdbd/models/nomic-embed-text-v1.5/nomic-embed-text-v1.5.Q8_0.gguf \
  -llama-lib /opt/homebrew/opt/libravdbd/models/llama/llama-darwin-arm64/lib/libllama.dylib \
  -output /tmp/nomic-longmemeval-50k-gguf-q8.semantic.f32 \
  -vectors 50000 \
  -queries 100 \
  -max-chars 512
```

The file starts with a 64-byte header and stores document vectors followed by
query vectors as contiguous little-endian float32 values. The header contains
the dimension, vector/query counts, and the first 64 bits of the model SHA-256.

## Benchmark

```sh
LIBRAVDB_SEMANTIC_FIXTURE=/tmp/nomic-longmemeval-50k-gguf-q8.semantic.f32 \
go test ./internal/index/hnsw \
  -run '^$' \
  -bench '^BenchmarkHNSWSemanticScale$' \
  -benchtime=1x \
  -count=1 \
  -v
```

The benchmark builds the same `M=36`, `efConstruction=200` graph with one and
four construction workers. Vector ingestion is preloaded outside the timed
region, so `graph_ready_insert/s` measures topology construction rather than
the unavoidable owned-vector copy. It reports recall@10 and p50/p99 search
latency at `efSearch=200` and `300`.

`RawStoreCap` is set to the fixture count and `IDMapCapacity` is rounded up with
headroom before construction. Leaving `RawStoreCap=0` selects the 64 MB minimum
raw-vector pool, which is intentionally insufficient for 50k vectors at 768d.

Search measurements restore the host `GOMAXPROCS`, warm both ef values, and
alternate their execution order by query to avoid a systematic cache advantage.
Set `LIBRAVDB_SEMANTIC_WORKERS` to a positive integer to run only one
construction concurrency level during a diagnostic repeat.
Set `LIBRAVDB_SEMANTIC_M` to override the default `M=36` for a topology sweep.
Set `LIBRAVDB_SEMANTIC_SERIAL_PREFIX` to build a stable prefix before releasing
the configured construction workers.
Set `LIBRAVDB_SEMANTIC_REPAIR=1` to configure the deferred repair queue and
include a synchronous `FlushRepairs` in graph-ready construction time.
