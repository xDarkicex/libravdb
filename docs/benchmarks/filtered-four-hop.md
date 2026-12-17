# Reducing allocations in filtered four-hop reads

On the [same 100k-user, 600k-relationship fixture](four-hop.md), filtered reads went from 1,496 to 521 Go heap allocations (65.2% fewer) and from 143,135 to 105,200 bytes (26.5% fewer). The final filtered query used 23 more allocations than its unfiltered control. Public results still need independently owned metadata maps.

## Changes in measurement order

1. **filtered-base** reruns the previous membership-cache version on the same hardware. Master uses the prior f2046052 measurement with the same harness.
2. **prepared** resolves the property key, numeric constant and operator once. An exact numeric metadata hit uses the same comparison implementation as general Cypher before creating a binding. Missing, nonnumeric or special fields take the normal evaluation path. Invalid literals retain lazy error handling.
3. **direct** stores eligible bounded DISTINCT IDs in one contiguous slice of public result objects. It keeps lexical binding IDs, scores and column types. The filtered p99 increased in this step despite lower allocation and median latency.
4. **sized** reserves space for the DISTINCT set from SKIP, LIMIT and collection size with a 256-entry cap. Actual sets can still grow.
5. **sized-long** repeats the final pair with 10,000 queries per case to probe the tail. It is the same code.

Each FalkorDB row is paired with the preceding LibraVDB row. Latencies are µs, nearest rank, 1,000 samples per row except the long pair. These are end-to-end embedded Go versus local Python-client/server measurements under WSL2. The long filtered p99.9 was 1.482 ms versus 0.663 ms in the shorter run. The large variation for both engines warrants repeated trials before inferring a stable tail advantage.

### Filtered

| Stage | p50 | p95 | p99 | p99.9 | Go B/op | Go allocs/op |
|---|---:|---:|---:|---:|---:|---:|
| master | 109973 | 128257 | 179382 | 329945 | 120598417 | 422862 |
| filtered-base | 366.4 | 609.8 | 750.7 | 1114 | 143135 | 1496 |
| FalkorDB | 534.44 | 747.489 | 878.019 | 1767.145 | — | — |
| prepared | 358.6 | 556.1 | 738.4 | 1074 | 124160 | 635 |
| FalkorDB | 570.829 | 814.252 | 958.834 | 1918.379 | — | — |
| direct | 304.1 | 501.8 | 791.2 | 987.4 | 108608 | 528 |
| FalkorDB | 538.468 | 793.76 | 983.462 | 1682.245 | — | — |
| sized | 275.6 | 430.2 | 545.2 | 663.2 | 105200 | 521 |
| FalkorDB | 556.342 | 791.658 | 911.457 | 1764.215 | — | — |
| sized-long | 275.6 | 416.5 | 573.4 | 1482 | 105200 | 521 |
| FalkorDB | 632.958 | 898.887 | 1183.285 | 16998.716 | — | — |

### Unfiltered control

| Stage | p50 | p95 | p99 | p99.9 | Go B/op | Go allocs/op |
|---|---:|---:|---:|---:|---:|---:|
| master | 108926 | 123578 | 141378 | 170384 | 119915915 | 416377 |
| filtered-base | 333.6 | 658.1 | 1028 | 1288 | 117096 | 612 |
| FalkorDB | 613.4 | 867.254 | 1035.098 | 1202.826 | — | — |
| prepared | 329.2 | 508.1 | 697.1 | 895.3 | 117128 | 612 |
| FalkorDB | 567.838 | 786.407 | 883.903 | 1033.807 | — | — |
| direct | 304.7 | 456.0 | 563.9 | 840.2 | 101576 | 505 |
| FalkorDB | 638.2 | 948.68 | 1142.805 | 1553.553 | — | — |
| sized | 314.7 | 500.5 | 583.1 | 722.9 | 98168 | 498 |
| FalkorDB | 584.668 | 802.92 | 919.116 | 1107.953 | — | — |
| sized-long | 219.9 | 359.0 | 549.0 | 1218 | 98168 | 498 |
| FalkorDB | 563.078 | 792.198 | 939.171 | 1279.264 | — | — |

## Native allocations and correctness

The unchanged FalkorDB 6.4.0 server was sampled separately from latency. The original and repeat glibc measurements were 607.902 and 606.078 calls per filtered query, 545.039 and 543.443 unfiltered. These are shared reference measurements. Server malloc, calloc and realloc calls include background activity and exclude Python client allocations. They are not equivalent to Go heap allocations.

All 20,000 final results passed independent relationship-unique DFS validation. The long FalkorDB run yielded walk-only endpoints for 10 unfiltered seeds and 8 filtered seeds. No samples were discarded. A separate regression compares the optimized path with a named intermediate forcing general execution, including mixed types, adjacent integers above 2^53, decimal comparisons, missing keys, counts, projection aliases and pagination.

For the longer run use the [same setup](four-hop.md#reproduce) with FOUR_HOP_ONLY=1, LIBRA_SCALE_LONG=1 and Go -benchtime=10000x. Leave allocator instrumentation disabled during timing.
