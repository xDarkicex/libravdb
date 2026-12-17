# Four-hop anchored Cypher

On an Intel Core Ultra 5 236V under Ubuntu 24.04 (WSL2, linux/amd64, Go benchmark suffix -8), the final embedded query took 309 µs median unfiltered and 357 µs filtered. The paired FalkorDB 6.4.0 results were 616 µs and 533 µs. These are application latencies on this fixture. The comparison includes Python client, local transport and result decoding for FalkorDB, and in-process Go calls for LibraVDB. It does not isolate engine CPU time or establish a general ranking.

## Method

Use the [graph scale fixture](graph-scale.md) with 100,000 users and 600,000 directed friendships. For user i, age is i mod 36 and outgoing targets are (7i + j) mod 100000 for j from 1 through 6. Use the same indexed anchor and three warmups, then 1,000 warm reads per case, seed (7919i) mod 100000. The filtered variant adds WHERE n.age >= 18.

```cypher
MATCH (s:User {id: $id})-->()-->()-->()-->(n:User)
RETURN DISTINCT n.id LIMIT 100
```

Each stage includes the preceding changes. Compare each LibraVDB row to the preceding LibraVDB row and to the common master baseline (f2046052 with the same harness). Each FalkorDB row is a fresh run paired with the stage directly above. Percentiles use nearest rank in µs. The p99.9 is the second slowest observation, so treat it as exploratory. No timings were removed.

- **pre** is the existing branch at 2e9ad4de. The large difference from master already includes avoiding full collection materialization.
- **batch** copies up to eight final-hop adjacency lists under one reclamation guard, with snapshot validation and ordered fallback.
- **bound** skips redundant terminal evaluation after an unordered DISTINCT limit fills on eligible narrow numeric collections. The conservative work charge counts every possible trail in the copied batch. An exhausted estimate retries the exact pinned scan. Neither COUNT nor ordered reads use this shortcut.
- **adaptive** batches one level earlier on larger graphs with at least four siblings. Sparse or unsupported frontiers keep the existing cached reader. No vertex-only frontier merge is safe when two trails can have different used relationships.
- **scratch** leases pointer-free decision storage from the graph frontier pool. This saved 12,288 Go heap bytes per operation but raised both medians in isolation.
- **member** reuses the lease to cache anonymous vertex membership without materializing intermediate records. The combined change improves both medians relative to adaptive. Heap figures exclude the native slot, which occupies an existing 64 KiB pool unit per concurrent lease.

### Unfiltered

| Stage | p50 | p95 | p99 | p99.9 | Go B/op | Go allocs/op |
|---|---:|---:|---:|---:|---:|---:|
| master | 108926 | 123578 | 141378 | 170384 | 119915915 | 416377 |
| pre | 1594 | 2385 | 3098 | 7216 | 556446 | 1844 |
| FalkorDB | 598.675 | 820.684 | 935.612 | 1078.501 | — | — |
| batch | 1242 | 2007 | 2466 | 3926 | 345819 | 980 |
| FalkorDB | 584.028 | 839.503 | 928.992 | 1037.266 | — | — |
| bound | 475.7 | 719.7 | 917.0 | 2398 | 189602 | 774 |
| FalkorDB | 593.997 | 822.154 | 914.182 | 1015.831 | — | — |
| adaptive | 368.4 | 531.1 | 672.9 | 1141 | 154481 | 630 |
| FalkorDB | 608.868 | 836.837 | 972.452 | 1322.624 | — | — |
| scratch | 400.2 | 603.8 | 789.0 | 993.0 | 142193 | 629 |
| FalkorDB | 669.041 | 875.265 | 999.373 | 1048.101 | — | — |
| member | 308.6 | 449.4 | 673.6 | 974.7 | 117096 | 612 |
| FalkorDB | 615.809 | 810.428 | 949.65 | 1069.766 | — | — |

### Filtered

| Stage | p50 | p95 | p99 | p99.9 | Go B/op | Go allocs/op |
|---|---:|---:|---:|---:|---:|---:|
| master | 109973 | 128257 | 179382 | 329945 | 120598417 | 422862 |
| pre | 1822 | 2441 | 3411 | 6691 | 670610 | 7031 |
| FalkorDB | 560.359 | 805.533 | 934.462 | 1877.724 | — | — |
| batch | 1242 | 1793 | 2275 | 6856 | 459984 | 6167 |
| FalkorDB | 636.066 | 938.038 | 1135.271 | 3406.096 | — | — |
| bound | 599.6 | 829.6 | 1101 | 2679 | 215681 | 1659 |
| FalkorDB | 543.122 | 767.622 | 914.821 | 1737.558 | — | — |
| adaptive | 397.1 | 638.1 | 812.3 | 889.5 | 180559 | 1515 |
| FalkorDB | 570.862 | 826.591 | 985.513 | 9478.872 | — | — |
| scratch | 447.6 | 700.6 | 817.7 | 1277 | 168271 | 1514 |
| FalkorDB | 573.482 | 786.502 | 883.992 | 2000.252 | — | — |
| member | 356.7 | 548.4 | 697.0 | 825.6 | 143136 | 1496 |
| FalkorDB | 533.029 | 775.896 | 919.265 | 2148.448 | — | — |

## Allocation and correctness checks

A separate instrumented server run counted 545.039 unfiltered and 607.902 filtered calls per query across glibc malloc, calloc and realloc. The same FalkorDB binary and workload were used for every stage. This counter includes server background activity, excludes the Python client and does not measure Go heap objects, retained memory or all native allocation paths. Instrumented timings are excluded.

The independent DFS requires unique relationships along a trail, allows repeated vertices and checks distinct membership and cardinality without requiring an order. All 2,000 final LibraVDB reads passed. In every paired run FalkorDB returned u58333 for unfiltered seed 15476. A walk can reach it but no legal four-edge trail can. The harness reports this difference and retains the sample. The workloads therefore differ semantically on that seed.

The profile showed irregular lookups and adjacency work. No assembly or GPU code was added. Existing amd64 distance kernels use Avo. There is no demonstrated contiguous numeric bottleneck in this query to justify a new platform kernel.

## Reproduce

Use the pinned Python environment described in the scale fixture. Run the correctness check separately from timing.

```bash
export LIBRA_SCALE_DIR="$(mktemp -d)" LIBRA_SCALE_N=100000 FOUR_HOP_ONLY=1
go test ./libravdb -run '^TestGraphScaleSeeds$' -count=1
go test ./libravdb -run '^$' -bench '^BenchmarkGraphScale$/h4' -benchtime=1000x -benchmem
python benchmark/falkor_scale.py

# Optional separate glibc diagnostic for the disposable local server
d=$(mktemp -d)
gcc -O2 -shared -fPIC benchmark/testdata/falkor_alloc.c -o "$d/count.so"
FALKOR_ALLOC_COUNTER="$d/calls" FALKOR_ALLOC_LIB="$d/count.so" python benchmark/falkor_scale.py
```
