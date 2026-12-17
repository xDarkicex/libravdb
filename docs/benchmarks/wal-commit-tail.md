# Mixed graph latency and WAL commits

On the [mixed graph workload](mixed-graph.md#workload-and-measurement), the final 6,000-pair run reduced p99.9 from 33.20 to 13.26 ms. The isolated request now bypasses a default group timer. The writer still waits for WAL sync and propagates failures. Explicit batching settings remain in effect. The second change appends change-feed rows to 256-row blocks after a large flat prefix fills. Snapshot readers retain their published length and checkpoints keep the existing on-disk representation.

## Matched stages

One synchronous insert followed by one filtered four-hop read, 1,000 pairs per stage, 100k users and 600k initial edges on WSL2. See the linked workload for fixture, commands, DFS validation and allocator methodology. Master reuses the unchanged f2046052 measurement. Incremental is 27acadb2. Scheduling adds 4ef2650e. Blocks includes both fixes. Each comparison has a fresh FalkorDB 6.4.0 AOF always run. Embedded Go and local Python client timings differ in transport. Go process heap counters and separate native server allocation counts measure different things. Native bytes were unavailable.

Nearest-rank microseconds. Pair times sum each round before ranking. At this size p99.9 is the second slowest observation. Host Git maintenance overlapped early runs, so use the balanced repeats below for tail comparisons.

| Engine | Operation | p50 | p95 | p99 | p99.9 | Go B/op | Allocations/op |
|---|---|---:|---:|---:|---:|---:|---:|
| Master | insert | 3113.122 | 3862.718 | 14976.287 | 46286.160 | 73735.4 | 48.45 |
| Master | read | 113138.640 | 129510.804 | 145033.068 | 174316.865 | 120792446.8 | 424865.09 |
| Master | pair | 116631.753 | 133270.213 | 153603.499 | 188370.259 | 120866182.3 | 424913.55 |
| Incremental | insert | 2551.288 | 3304.346 | 3713.862 | 17165.109 | 70723.0 | 43.15 |
| Incremental | read | 278.289 | 409.514 | 492.460 | 690.580 | 104534.2 | 513.57 |
| Incremental | pair | 2851.421 | 3613.743 | 4095.204 | 17677.934 | 175257.2 | 556.72 |
| FalkorDB (Incremental) | insert | 1925.319 | 2580.97 | 3510.937 | 15069.888 | - | 503.835 |
| FalkorDB (Incremental) | read | 800.148 | 1018.425 | 1167.488 | 1760.247 | - | 626.971 |
| FalkorDB (Incremental) | pair | 2729.379 | 3505.073 | 4694.982 | 15936.191 | - | 1130.806 |
| Scheduling | insert | 1332.189 | 1756.288 | 2319.055 | 12788.029 | 70712.1 | 43.11 |
| Scheduling | read | 280.681 | 421.948 | 511.965 | 782.207 | 104534.3 | 513.57 |
| Scheduling | pair | 1638.646 | 2113.540 | 2635.763 | 13100.518 | 175246.3 | 556.68 |
| FalkorDB (Scheduling) | insert | 1729.145 | 2256.008 | 2945.446 | 6396.729 | - | 499.07 |
| FalkorDB (Scheduling) | read | 780.979 | 996.009 | 1081.541 | 1887.046 | - | 631.345 |
| FalkorDB (Scheduling) | pair | 2516.424 | 3222.784 | 3977.751 | 8008.488 | - | 1130.415 |
| Blocks | insert | 1120.644 | 1831.370 | 2229.718 | 10109.880 | 6858.7 | 43.08 |
| Blocks | read | 278.762 | 444.940 | 639.868 | 947.381 | 104534.4 | 513.57 |
| Blocks | pair | 1411.457 | 2215.982 | 2610.750 | 10618.200 | 111393.1 | 556.65 |
| FalkorDB (Blocks) | insert | 1477.922 | 1975.514 | 2407.451 | 6232.584 | - | 504.377 |
| FalkorDB (Blocks) | read | 662.71 | 863.466 | 1026.505 | 1421.694 | - | 625.814 |
| FalkorDB (Blocks) | pair | 2133.09 | 2798.302 | 3324.944 | 7654.278 | - | 1130.191 |

## Timing-only repeats

Six fresh fixture copies per variant in balanced order, including first writes. Set `LIBRA_MIXED_TIMING_ONLY=1 LIBRA_MIXED_SAMPLES=1` with the mixed benchmark environment and run `go test ./libravdb -run '^TestGraphMixedScale$' -count=6 -v`. Pool the 6,000 SAMPLE_NS rows per variant and convert ns to µs. Per-node disables incremental publication and uses source invalidation. Compare within each set. The first set tests scheduling against the per-node control. The second tests both changes. No allocation sampling during these runs.

| Set | Variant | Operation | p50 | p95 | p99 | p99.9 | Max |
|---|---|---|---:|---:|---:|---:|---:|
| pooled | Per-node | insert | 2371.92 | 3255.04 | 3695.41 | 22474.72 | 71273.1 |
| pooled | Per-node | read | 306.77 | 449.38 | 541.28 | 704.95 | 1315.03 |
| pooled | Per-node | pair | 2694.01 | 3594.59 | 4051.91 | 23172.36 | 72242.3 |
| pooled | Incremental | insert | 2416.31 | 3306.15 | 3799.99 | 23867.95 | 55090.27 |
| pooled | Incremental | read | 291.23 | 435.83 | 527.23 | 683.39 | 2303.68 |
| pooled | Incremental | pair | 2730.83 | 3635.44 | 4148.91 | 24551.34 | 55413.74 |
| pooled | Scheduling | insert | 1030.95 | 1503.91 | 1838.92 | 14644.18 | 49849.58 |
| pooled | Scheduling | read | 233.36 | 352.87 | 430.4 | 752.44 | 1831.07 |
| pooled | Scheduling | pair | 1275.82 | 1807.07 | 2185.69 | 15246.8 | 50204.8 |
| pooled2 | Incremental | insert | 2382.97 | 3250.25 | 3640.73 | 32852.54 | 61256.55 |
| pooled2 | Incremental | read | 301.45 | 433.61 | 519.77 | 715.24 | 1851.15 |
| pooled2 | Incremental | pair | 2697.85 | 3584.4 | 4029.68 | 33195.68 | 61668.66 |
| pooled2 | Scheduling | insert | 1004.97 | 1486.06 | 1893.82 | 16465.61 | 70554.51 |
| pooled2 | Scheduling | read | 228.28 | 356.02 | 431.65 | 697.11 | 2196.35 |
| pooled2 | Scheduling | pair | 1245.19 | 1791.83 | 2214.11 | 17130.8 | 70888.15 |
| pooled2 | Blocks | insert | 1035.97 | 1536.16 | 2014.91 | 12516.11 | 38820.97 |
| pooled2 | Blocks | read | 247.52 | 376.1 | 457.3 | 674.27 | 1426.42 |
| pooled2 | Blocks | pair | 1293.11 | 1838.54 | 2362.91 | 13257.56 | 39145.46 |

The blocks reduced mean insert bytes by 90.3% with similar allocation counts. In the second set their median and p99 pair times rose 3.8% and 6.7% versus scheduling alone. Their p99.9 fell 22.6%. Storage variance is visible even across unchanged runs. The final matched pair beats FalkorDB through p99 but trails at p99.9. This serial test cannot predict throughput under concurrent writers.

## WAL profile

Temporary Go overlay timers ran separately from the benchmark. Across 3,000 inserts before scheduling, median group wait was 1,140 µs and p99.9 was 2,081 µs. Staging and publishing incremental adjacency together took 0.74 µs median and 4.69 µs p99.9. After scheduling, median wait was 0.12 µs. These samples point to commit overhead and cannot attribute every tail event to the cache.

Across five fresh opens per variant, recording the first pending commit took 42.88–44.35 ms with scheduling alone and 19–66 µs with blocks. The previous append copied retained change history. First-write sync still took 15–20 ms with blocks.

Final instrumented run, 5,000 inserts in µs. Phases can overlap and percentiles are independent.

| Phase | p50 | p95 | p99 | p99.9 |
|---|---:|---:|---:|---:|
| Insert | 1011.24 | 1453.35 | 1715.43 | 12345.73 |
| Adjacency maintenance | 0.58 | 1.03 | 1.30 | 1.77 |
| Group wait | 0.12 | 0.20 | 0.31 | 0.53 |
| WAL begin | 16.92 | 29.90 | 43.93 | 91.43 |
| WAL append | 6.19 | 11.82 | 18.80 | 56.16 |
| WAL sync | 934.85 | 1328.06 | 1575.45 | 12171.92 |
| Pending commit | 1.14 | 2.57 | 4.52 | 61.48 |

The slowest insert took 19.87 ms, including 19.66 ms in sync. No asynchronous acknowledgment or weaker durability mode was used.
