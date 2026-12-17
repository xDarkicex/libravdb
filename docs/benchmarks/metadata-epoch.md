# Metadata updates on Windows amd64

Baseline f2046052 (v1.6.47), Core Ultra 5 236V, Go 1.27.5, 8 logical processors. Each operation uses 1,024 IDs in a fixed permutation. The Windows clock uses QueryPerformanceCounter. Percentiles use nearest ranks. Heap figures count allocation traffic, excluding native arenas and retained RSS.

## Merge and sort

10,000 operations per row after 16 warmups, microseconds per batch. These calls isolate the transaction overlay before WAL preparation. Same and changed supply one field and retain two. The staging copy change affects SQL, outside this measurement.

| Stage | Patch | p50 | p95 | p99 | p99.9 | B/op | allocs/op |
|---|---|---:|---:|---:|---:|---:|---:|
| Master | same | 411.1 | 1052 | 1524 | 2928 | 484837 | 2056 |
| Master | changed | 403.4 | 1004 | 1343 | 1877 | 484833 | 2056 |
| Previous map sizing and scratch | same | 494.1 | 1405 | 2236 | 9400 | 484838 | 2056 |
| Previous map sizing and scratch | changed | 366.9 | 1071 | 1457 | 3664 | 484833 | 2056 |
| Scalar sharing | same | 224.4 | 531.3 | 764.8 | 1344 | 140767 | 8 |
| Scalar sharing | changed | 423.6 | 1022 | 1388 | 8598 | 484833 | 2056 |
| Native sort keys | same | 195.9 | 457.1 | 696.7 | 1406 | 131293 | 7 |
| Native sort keys | changed | 398.1 | 934.7 | 1238 | 2858 | 475361 | 2055 |
| Fused comparison | same | 192.2 | 433 | 664.4 | 978 | 131295 | 7 |
| Fused comparison | changed | 422.5 | 946.8 | 1187 | 1633 | 475361 | 2055 |
| Reuse staged map | same | 187.4 | 408.7 | 678.8 | 957.5 | 131294 | 7 |
| Reuse staged map | changed | 423.9 | 985.7 | 1225 | 1641 | 475362 | 2055 |
| Public snapshot isolation | same | 181.5 | 436.8 | 675.2 | 1201 | 131294 | 7 |
| Public snapshot isolation | changed | 418.9 | 970.7 | 1269 | 1874 | 475362 | 2055 |

The changed-patch median rose 3.8% versus master. Changing a value still requires a private map. The previous branch's matching run included a long scheduling interruption. Treat timing differences between short runs cautiously. Native scratch stores ID prefixes and positions, up to 1 MiB per eligible collection. Maps remain GC-visible. An engine may separately retain a cleared 512 KiB reference array. Public snapshot reads now copy metadata for caller isolation.

## Synchronous upserts

One writer, fresh disk database per run, 16 warmups then 1,000 committed batches. Times in milliseconds. The p99.9 rank is the second slowest observation. A longer master attempt was interrupted under memory pressure. These are exploratory measurements. They include auto-checkpoints and exclude setup and shutdown.

| Same title | p50 | p95 | p99 | p99.9 | B/op | allocs/op |
|---|---:|---:|---:|---:|---:|---:|
| Master | 6.510 | 11.539 | 530.060 | 2287.015 | 4530510 | 21633 |
| Scalar sharing | 6.477 | 10.468 | 541.828 | 2182.143 | 4530158 | 21633 |
| Native sort keys | 6.573 | 12.334 | 524.638 | 2223.696 | 4520894 | 21632 |
| Fused comparison | 5.984 | 9.594 | 219.895 | 830.560 | 4523445 | 21633 |
| Reuse staged map | 5.890 | 9.060 | 217.121 | 860.742 | 4179589 | 19585 |
| Public snapshot isolation | 5.786 | 8.977 | 218.475 | 787.205 | 4178701 | 19585 |
| Neo4j Community 5.26.35 | 2.662 | 5.707 | 10.259 | 21.600 | 3919081 | unavailable |

| Alternating title | p50 | p95 | p99 | p99.9 | B/op | allocs/op |
|---|---:|---:|---:|---:|---:|---:|
| Master | 7.052 | 11.742 | 872.119 | 2423.448 | 5010784 | 21634 |
| Public snapshot isolation | 7.015 | 12.974 | 868.498 | 2324.898 | 4657459 | 19585 |
| Neo4j Community 5.26.35 | 5.080 | 9.910 | 13.470 | 18.104 | 7523566 | unavailable |
| Master repeat | 7.064 | 11.629 | 901.201 | 2358.764 | 5010821 | 21634 |
| Branch repeat with interruption | 6.554 | 14.711 | 834.741 | 71983.442 | 4657364 | 19585 |
| Branch rerun | 6.807 | 10.414 | 847.123 | 2290.626 | 4657187 | 19585 |

The alternating workload changes every title between two four-byte strings. Its p95 rose 10.5% on the branch in the first pair. The reverse-order run included a long interruption (about 2,548 seconds of benchmark time with about 30 seconds of process CPU time). The subsequent branch rerun was faster than master at p95. No consistent p95 improvement is established. Fewer allocated bytes do not imply better tail latency. A separate instrumented run is needed to attribute stalls to individual commit phases.

Both databases are embedded and use a unique string ID. LibraVDB uses a graph table, synchronous commits and JSON ingestion. Neo4j uses an indexed MERGE and SET with prebuilt Java maps and default transaction durability. An unchanged SET may do less work than a LibraVDB update, which records a new version even for identical values. Neo4j does not provide the equivalent LibraVDB temporal history in this fixture. JVM allocation bytes include all threads via ThreadMXBean. Go figures use the benchmark runtime allocation counters. The byte counts are approximate across runtimes. Neither measures SSD writes.

## Reproduction

Copy the two metadata benchmark files from libravdb (metadata_epoch_bench_test.go and metadata_clock_windows_test.go) into the same package in a clean v1.6.47 checkout. Run each revision serially. Run each durable case in a separate process to avoid reusing history. Timing the full test suite concurrently distorts percentiles.

```powershell
go test ./libravdb -run '^$' -bench '^BenchmarkMetadataEpoch$/(same|changed)$' -benchtime=10000x -benchmem -count=1
go test ./libravdb -run '^$' -bench '^BenchmarkMetadataEpoch$/durable$' -benchtime=1000x -benchmem -count=1
go test ./libravdb -run '^$' -bench '^BenchmarkMetadataEpoch$/alternating$' -benchtime=1000x -benchmem -count=1
```

Use JDK 21 and set NEO4J_HOME to the extracted Neo4j Community distribution. Each invocation prints its fresh database path and leaves it available for inspection.

```powershell
javac -proc:none -cp "$env:NEO4J_HOME\lib\*" -d "$env:TEMP" benchmark/metadata/MetadataEpoch.java
java -Xms512m -Xmx1536m -cp "$env:TEMP;$env:NEO4J_HOME\lib\*" MetadataEpoch 1000
java -Xms512m -Xmx1536m -cp "$env:TEMP;$env:NEO4J_HOME\lib\*" MetadataEpoch 1000 alternating
```
