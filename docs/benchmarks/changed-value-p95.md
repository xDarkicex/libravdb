# Synchronous metadata commit latency on Windows

Each row is one run of `BenchmarkMetadataEpoch` on Windows amd64 with
GOMAXPROCS 8 and CGO disabled. Each sample includes an epoch transaction,
a JSON upsert of 1,024 graph table rows, and synchronous commit. After 16
warmups, the benchmark measures 1,000 commits using QueryPerformanceCounter.
It checks the final title and a retained field. Runs were serial, with the
same benchmark harness copied onto master at f2046052.

Before is the working branch with lexer v0.1.17. Lexer changes only the
dependency to v0.1.18. Final also preserves spare capacity for the live
change feed while limiting the checkpoint reader to the captured prefix.
All latency percentiles are milliseconds. Heap metrics are per transaction
and exclude native allocations.

## Alternating values, in run order

| Build | p50 | p95 | p99 | p99.9 | Heap bytes | Allocs |
|---|---:|---:|---:|---:|---:|---:|
| Master 1 | 7.548 | 13.521 | 846.794 | 2245.489 | 5011287 | 21634 |
| Before | 7.136 | 14.745 | 70.336 | 182.903 | 4142890 | 19583 |
| Lexer 1 | 6.825 | 12.282 | 63.734 | 129.806 | 4142866 | 19583 |
| Master 2 | 6.790 | 11.033 | 895.276 | 2257.978 | 5010624 | 21634 |
| Final 1 | 6.958 | 10.931 | 72.264 | 119.992 | 3649399 | 19583 |
| Lexer 2 | 6.771 | 11.659 | 68.095 | 128.194 | 4142567 | 19583 |
| Final 2 | 6.818 | 10.016 | 58.706 | 139.938 | 3649235 | 19583 |

## Repeated values

| Build | p50 | p95 | p99 | p99.9 | Heap bytes | Allocs |
|---|---:|---:|---:|---:|---:|---:|
| Master | 6.649 | 11.661 | 641.703 | 2181.924 | 4530537 | 21633 |
| Before | 5.937 | 10.969 | 61.864 | 137.624 | 4137575 | 19585 |
| Lexer | 6.064 | 11.179 | 63.200 | 125.685 | 4137471 | 19585 |
| Final | 5.931 | 9.743 | 42.892 | 132.374 | 3644300 | 19585 |

The capacity change saved about 493 KB per commit versus the lexer build.
Allocation counts rounded to the same integer. Both final alternating p95
results beat both master runs. The final p50 was slightly higher than
the lexer-only runs. At 1,000 samples p99.9 is the second slowest commit.
Small differences at that percentile and the timing shift after the lexer
bump alone should be treated as run variation.

Run each workload separately with a fresh database.

```powershell
go test ./libravdb -run '^$' -bench '^BenchmarkMetadataEpoch$/alternating$' -benchtime 1000x -benchmem
go test ./libravdb -run '^$' -bench '^BenchmarkMetadataEpoch$/durable$' -benchtime 1000x -benchmem
```
