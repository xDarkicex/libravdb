# Checkpoint latency on Windows amd64

Intel Core Ultra 5 236V, Go 1.27.5, eight logical processors, one synchronous writer. The baseline is v1.6.47 at f2046052, measured using the same benchmark files. The second row includes the metadata optimizations on this branch before the checkpoint work. Each subsequent row adds one step. Intermediate results are experiments, including a version that deferred reclaiming space on a busy file. The final version bounds that growth with compaction.

Each case creates a fresh database, inserts 1,024 graph table records, warms up for 16 transactions and measures 1,000 more. Every transaction upserts 1,024 records in a fixed shuffled order using JSON in an epoch. The first case sets an identical title. The second alternates titles every commit. No sync setting changes. Setup and shutdown are outside the timing window. A background checkpoint can finish after the last timed commit. A 1,000-sample nearest-rank p99.9 is the second largest sample. Treat the exact number as exploratory.

B/op and allocs/op include concurrent Go runtime allocations during the timed window. Native memory is separate. The engine may retain one previous native image up to 128 MiB for history reuse plus the current encoder's workspace. The index of byte spans uses Go memory. Collection sorting scratch and comparison buffers are described in [the metadata report](metadata-epoch.md).


## Repeated values

| Stage | p50 ms | p95 ms | p99 ms | p99.9 ms | B/op | allocs/op |
|---|---:|---:|---:|---:|---:|---:|
| Master f2046052 | 7.207 | 15.564 | 512.115 | 2219.984 | 4530783 | 21633 |
| Metadata branch before checkpoint work | 6.651 | 41.963 | 412.105 | 1141.795 | 4180390 | 19586 |
| Independent scheduling | 5.875 | 9.350 | 34.492 | 657.840 | 5354747 | 19586 |
| Publish through captured LSN | 5.747 | 9.628 | 50.422 | 112.702 | 4630059 | 19583 |
| Reuse encoded history | 5.838 | 10.031 | 66.600 | 133.375 | 4632203 | 19583 |
| Share frozen history prefixes | 5.808 | 10.045 | 60.851 | 145.600 | 4137761 | 19583 |
| Compact with WAL suffix | 6.066 | 11.039 | 83.394 | 166.757 | 4138543 | 19586 |
| Stage replacement outside commit lock | 5.975 | 9.118 | 57.800 | 130.143 | 4138444 | 19585 |
| Repeat, branch first | 6.009 | 11.390 | 56.742 | 113.762 | 4137482 | 19585 |
| Repeat, master second | 6.778 | 11.323 | 610.428 | 2125.909 | 4530264 | 21633 |

## Changing every value

| Stage | p50 ms | p95 ms | p99 ms | p99.9 ms | B/op | allocs/op |
|---|---:|---:|---:|---:|---:|---:|
| Master f2046052 | 7.136 | 11.946 | 835.097 | 2302.256 | 5011067 | 21634 |
| Metadata branch before checkpoint work | 7.188 | 46.741 | 1291.854 | 2536.893 | 4657272 | 19585 |
| Independent scheduling | 6.672 | 11.830 | 67.326 | 1957.294 | 4674095 | 19584 |
| Publish through captured LSN | 6.444 | 11.002 | 48.804 | 1899.974 | 4530895 | 19584 |
| Reuse encoded history | 6.971 | 15.713 | 68.612 | 129.878 | 4636666 | 19582 |
| Share frozen history prefixes | 7.042 | 13.870 | 107.636 | 160.235 | 4142357 | 19582 |
| Compact with WAL suffix | 7.118 | 14.269 | 84.203 | 191.344 | 4143211 | 19584 |
| Stage replacement outside commit lock | 6.981 | 14.661 | 64.396 | 134.700 | 4143022 | 19584 |
| Repeat, branch first | 7.186 | 12.820 | 79.352 | 151.094 | 4142706 | 19583 |
| Repeat, master second | 6.991 | 12.043 | 878.431 | 2391.604 | 5010802 | 21634 |

## Interpreting the two runs

Changed-value p95 was 22.7% and 6.5% higher than master. p50 was within 3% of master in both directions. p99.9 fell by 94.1% and 93.7%. For repeated values p99.9 fell by 94.1% and 94.6%. Repeated-value p95 was faster on the first run and essentially flat on the repeat. The data do not establish a uniform latency win. The tests measure synthetic serialized commits on this Windows machine only.

## Durability and scope

The WAL remains synchronous. Each published header and metapage uses the captured LSN. Publication checks the engine state, generation, metapage epoch, file identity, tail offset and byte count. A continuous sequence of local bulk transactions can extend a checkpoint. A peer append, retention change or file replacement invalidates the earlier proof. The engine still forces a synchronous checkpoint at the existing backpressure limit.

Ordinary append leaves the newer WAL in place. Compaction preserves committed graph frames through the captured LSN, then copies the complete later WAL byte range. The replacement is validated and synced before switching files. Closing the engine still waits for the worker. Vector collections retain the existing synchronous checkpoint path. No query or retention mode was removed.

The encoder reuses unchanged history bytes and serializes appended versions. It still writes a self-contained snapshot using the existing format. This is incremental encoding, not a new on-disk dirty-page format. Long immutable slices share their backing storage until the worker joins. Concurrent pruning copies on write. Backups retain independent history storage.

## Reproduction

Use the two benchmark files listed in [metadata-epoch.md](metadata-epoch.md) on both revisions. Run these processes serially. The repeat reverses the order of binaries and cases.

```powershell
go test ./libravdb -run '^$' -bench '^BenchmarkMetadataEpoch$/durable$' -benchtime=1000x -count=1 -benchmem
go test ./libravdb -run '^$' -bench '^BenchmarkMetadataEpoch$/alternating$' -benchtime=1000x -count=1 -benchmem
go test -race ./internal/storage/singlefile -count=1
go test ./... -count=1 -timeout=20m
go test -tags=integration ./tests/... -count=1
```
