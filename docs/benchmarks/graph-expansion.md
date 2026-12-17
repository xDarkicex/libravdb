# Cypher expansion and dependency benchmarks

Windows amd64, Intel Core Ultra 5 236V, Go 1.27.5, eight logical processors. Reference master f2046052. [Per-stage measurements](graph-expansion-windows.csv) include heap allocation counts, allocated bytes and the serial read latency distribution. The benchmark uses QueryPerformanceCounter on Windows. No GPU or external graph engine is required.

## Workload

The nine read templates follow [FalkorDB's query generator at c7865793](https://github.com/FalkorDB/benchmark/blob/c78657939ef10e1f56ef7816584b8c4304cb8e10/src/queries_repository.rs). A deterministic cyclic graph has 128 users, age i mod 36, and six Friend edges per user to (7i+j) mod 128 for j from 1 through 6. IDs are strings. Native inserts preserve numeric age values. The fixture enables grouped MATCH with a million work units. Queries use the embedded parameterized API. Read seeds rotate over user IDs. One-hop results retain multiplicity. Longer expansions use DISTINCT with LIMIT 100. Filtered variants compare only the terminal age with 18.

The three SQL write controls insert one vertex, one edge or both in two separate synchronous statements. They do not reproduce upstream MERGE, date or capacity rules. For the edge insert control keep the fixed iteration count below 16,384 unique pairs. Parallel reads cycle through the point lookup and unfiltered expansions. The historical case pins the commit before adding a self-loop. Multi-source starts from every user. These synthetic measurements cannot establish a speed ratio against the PDF. There is no matched FalkorDB process, data distribution, persistence configuration, network layer or resident-memory measurement here.

## Reproduction

Run master with the same benchmark and Windows clock files overlaid. The first series uses 100 iterations per workload. Stages are cumulative. Fusion uses a short exact relationship trail. Distinct streams endpoint IDs. Count streams ungrouped COUNT(*). Mask memoizes terminal numeric filters. Reuse caches bounded adjacency within the query. Terminal replaces the filter-only mask with a bounded table of final contributions. Only the last comparison includes historical and multi-source reads.

```powershell
go test ./libravdb -run '^Test(ExpansionWorkload|FusedReference)$' -bench '^BenchmarkFalkor$' -benchtime=100x -benchmem
go test ./libravdb -run '^$' -bench '^BenchmarkFalkor$/(hop4|count|historical|parallel)' -benchtime=1000x -benchmem
go test ./libravdb -run '^$' -bench '^BenchmarkFalkor$/multi_source' -benchtime=20x -benchmem
```

## Results

Old and new refer to master and the optimized executor. The first five rows use 1,000 iterations per build, multi-source uses 20. In microseconds per query, except parallel which is elapsed microseconds per completed operation across workers.

| Case | Mean old → new | p50 old → new | p95 old → new | p99 old → new | Allocations old → new |
|---|---:|---:|---:|---:|---:|
| Four hops | 2418 → 675 | 1579 → 330 | 9794 → 1070 | 15094 → 9912 | 13662 → 1720 |
| Four hops filtered | 3463 → 895 | 2394 → 441 | 11393 → 1388 | 16095 → 11414 | 19966 → 2824 |
| Four-hop COUNT(*) | 2520 → 744 | 1754 → 278 | 8430 → 916 | 15924 → 13309 | 10983 → 1299 |
| Historical filtered | 2506 → 689 | — | — | — | 19967 → 2826 |
| Parallel mix | 282 → 205 | — | — | — | 3816 → 1052 |
| All-source three hops | 26623 → 1311 | 26293 → 1210 | 29016 → 1700 | 32115 → 1771 | 276178 → 1693 |

The 100-iteration runs are exploratory. Fusion alone was slower in the first comparison and individual p99 values varied substantially. Treat the 20-sample p99 as a maximum. These results measure the combined changes on this fixture. The executor still loads graph records and walks legal trails, so there is no general asymptotic speedup guarantee.

## Semantics

The fast path handles one mandatory, fixed, outbound chain of two through eight anonymous relationships with unconstrained anonymous intermediate vertices. It keeps relationship identity including direction normalization for undirected kinds. Only a fully validated trail can contribute a count or a distinct endpoint. The first occurrence determines pagination order. Work charges and cancellation remain active even after reaching LIMIT. Cached decisions are query-local and require the same snapshot, a terminal-only deterministic condition and compatible row width. More complex queries retain the general path or projection logic. Existing EXISTS short-circuiting and temporal provenance handling remain intact.

## Causal DAG

The existing topological dynamic program already accumulates each reachable predecessor once and checks BIGINT overflow. The first change packs reachable states into indexed storage and shares first-edge allocation across sources. The second uses the known unique outgoing degree to avoid growing state arrays for large fans. Input validation still includes duplicate dependencies outside the reachable subgraph. Cycles are errors only when reachable. Removed rows are skipped. Preallocation is capped at 4,096 input entries and can cost extra space when most input rows are removed.

Median of three 250 ms runs per stage. The first four fixtures have 1,024 source steps, with two edges per step in the diamond. The SQL case measures the existing 22-target query end to end.

| Shape | Baseline µs | Indexed µs | Degree-sized µs | Bytes/op before → after | Allocations before → after |
|---|---:|---:|---:|---:|---:|
| Chain | 858 | 612 | 599 | 1037147 → 914125 | 7755 → 5664 |
| Fan | 632 | 632 | 540 | 877637 → 814932 | 5185 → 4126 |
| Diamond | 1156 | 967 | 867 | 1289985 → 1108336 | 6244 → 4141 |
| Disconnected | 309 | 180 | 179 | 398067 → 243561 | 1072 → 21 |
| SQL causal_dag | 87 | 75 | 78 | 86073 → 85640 | 659 → 605 |

```powershell
go test ./libravdb -run 'Causal|DependencyDAG|TemporalAlgebra' -bench '^Benchmark(DependencyDAG|WalkRead)$/^(dag|chain|fan|diamond|isolated)$' -benchtime=250ms -benchmem -count=3
```

## Limits

There is no cross-query adjacency cache. The single-query tables have at most 256 adjacency slots and 512 endpoint slots. They reuse live or historical overlay results across repeated visits, including across multiple starts. They do not replace general traversal with a Boolean matrix product. No SIMD instructions, GPU kernels or changes to persistence were added. DISTINCT endpoint identity, relationship history and arithmetic path counts are different operations. An unconditional Boolean frontier union would lose multiplicity and could admit invalid repeated relationships.
