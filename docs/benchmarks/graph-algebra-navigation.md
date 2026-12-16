# CPU graph traversal and vector navigation

Branch `codex/graph-algebra-vector-navigation` started at `9b2271e8`. Results are Windows/amd64 on an Intel Core Ultra 5 236V. All timings are medians of three short Go benchmark runs with eight logical processors. Treat small differences as noise. The fixtures are synthetic and were run locally. GPU work is deferred.

## Graph correctness and latency

A path below its minimum length is distinct from an accepting path to the same vertex. In the first band, FIFO order gives the earliest accepting arrival the most remaining hops. Later bands can start at different depths, so the search also allows a shorter local arrival to expand again. The regression fixtures cover a direct edge hiding a three-hop witness and a two-band query where only the later arrival can reach the endpoint.

The frontier grows beyond its pooled slot. Sparse IDs and oversized state tuples spill to maps. Storage grows with the number of states. Tests cover 12,000 queued items, wrapped rollback, and IDs through the maximum uint64.

| Measurement | Baseline | After initial change | Before queue follow-up | Baseline → final bytes/op |
| --- | ---: | ---: | ---: | ---: |
| 128-edge chain | 29.80 µs | 30.66 µs after minimum-step fix, 29.88 µs after overflow fix | 30.34 µs | 96 → 96 |
| Full queue pop and push | 1.65 ns | 2.33 ns after overflow fix | 2.49 ns | 0 → 0 |
| SQL JOIN MATCH, 2,052 rows | 3.266 ms | 1.431 ms with packed traversal | 1.389 ms | 1,181,094 → 1,199,950 |

The initial growth implementation slowed the queue microbenchmark. See the follow-up below. The final SQL join used 15,560 allocations versus 15,355. The test verifies each seed and target pair.

For eligible single-band SQL joins, one uint64 holds up to 64 independent origins at each vertex. Bitwise OR merges arrivals, and the algorithm suppresses already accepted pairs only after the minimum depth. Unmapped endpoints, source predicates, seed labels, limits and unsupported sizes fall back to the existing traversal. Randomized tests compare the packed results with explicit walk sets at each depth.

A 512-vertex dense batch took 208 µs with push only, 18.7 µs with a reusable transpose and 1.405 ms including transpose construction. Production considers pull only at 1,024 or more vertices, at least 16 edges per vertex on average, and more than half the vertices active. This is a heuristic. Benchmarks of the dense kernel deliberately allow transpose construction on the smaller fixture to isolate its cost.

### Frontier growth follow-up

Five-run medians on the same Windows machine, 300 ms per benchmark. Churn pops one item and pushes one into a nearly full queue. Growth starts with the standard heap queue, pushes 12,000 entries and verifies FIFO order while draining it.

| Implementation | Churn, ns/op | Growth, µs/op | Growth allocations | Chain, µs/op |
| --- | ---: | ---: | ---: | ---: |
| Separate growth helper | 2.782 | 109.87 | 2 | 34.04 |
| Manual slot arithmetic | 2.588 | 95.97 | 2 | 31.45 |
| Double via append | 1.667 | 76.15 | 3 | 30.32 |
| Inline two slice copies | 2.371 | 86.90 | 2 | 30.28 |
| **Selected whole copy and wrapped prefix** | **1.711** | **91.28** | **2** | **31.20** |

Before the wraparound optimization, a separate seven-run comparison in one test binary measured 1.765 ns for the growing queue versus 1.716 ns for the original fixed queue, a remaining 2.9% difference. Both allocated zero bytes during churn.

The compiler reported inline costs of 88 for the separate helper and 77 for the selected implementation against a budget of 80. The append variant used 516 KB per growth run versus 393 KB for explicit doubling. All churn variants allocated zero bytes. The small differences in chain timing are sensitive to machine load.

At capacity C with head h, the live logical interval is [h, h+C). Copying the old buffer preserves [h, C). Copying its prefix [0, h) to [C, C+h) restores the rest without changing head or tail. Thus every saved rollback offset remains valid after any number of growths. The repeated-growth test exercises all 153 starting offsets for capacities 1 through 17, rollback and regrowth, including band and step values.

### Checking capacity only on wraparound

For a ring of capacity C, the read position h is nonnegative and the logical write position t satisfies h ≤ t ≤ h+C. A full ring therefore requires t ≥ C. Only in that branch do we subtract C and compare the wrapped write position with h. Equality means the ring is full. Growth preserves logical offsets as above, so the next write goes directly to t. Pop updates the read position once.

The reference was compiled from master at 9b2271e8 alongside the working implementation in the same Go test binary using a temporary overlay. Each comparison alternated execution order. The first four rows use six samples per implementation at 250 ms. The last uses twelve at 450 ms. Each benchmark pops then pushes, keeping occupancy one below capacity.

| Trial | Master ns/op | Growing ns/op |
| --- | ---: | ---: |
| Before | 1.7180 | 1.7725 |
| Single read-position update | 1.6720 | 1.7085 |
| Cached tail and additive capacity check, discarded | 1.6700 | 2.1560 |
| Wrapped-position check | 1.7170 | 1.7015 |
| Longer confirmation | 1.7105 | 1.7030 |

Both paths allocated zero bytes per operation. The last difference is below 0.5% and the sample ranges overlap. Treat this as parity. The 12,000-item growth and drain median was 88.39 µs with two allocations in the confirmation run versus 96.64 µs before. The chain benchmark was 31.03 µs versus 30.81 µs. Those auxiliary workloads used three samples each. Master cannot drain 12,000 queued items without loss.

The independent FIFO model checks 300,000 randomized operations across six starting capacities including zero, with speculative pushes, rollback, repeated wraparound and complete drains.

## Segmented frontier and reusable traversal contexts

These results supersede the earlier contiguous queue measurements for graph-owned buffers. A 64 KiB primary ring holds 4,092 entries. At capacity, each additional page comes from the graph's segmented ShardedFreeList. A live spill keeps the ring full by moving the next queued entry into each slot vacated by a pop. Neither expansion nor rollback relocates the whole ring. The page links point into off-heap slots and the segment index identifies the owner for release.

Bitsets and frontiers are leased separately to preserve the existing API. The graph caches descriptors and primary slots up to peak demand. On return, additional pages go back to their original freelists. Close rejects new leases and defers freeing the scratch pools until the last active lease returns. Callers must pair every successful Get with one Put. Allocation failures now propagate as errors. This changes the previous fallback behavior on pool failure.

### Windows tail latency

The benchmark uses QueryPerformanceCounter and includes two timer reads in each measurement. Values are nanoseconds with 100 ns clock resolution. Each column reports the median of three run-specific percentiles, with 20,000 operations after 32 warmups per run. A p99.9 estimate has only about 20 tail observations per run. Timing is sensitive to Windows scheduling. No other benchmark ran concurrently. The harness was overlaid on master at 9b2271e8. Master rejected the 4,093rd push and therefore has no valid 12,000-entry time.

Lease gets and returns both components. Chain adds a 32-edge BFS. Width cases push then drain the stated count, checking every ID, band and step. The first series creates the chain visitor per operation. The final comparison reuses it to isolate the traversal allocations.

| Stage | Workload | p50 | p95 | p99 | p99.9 | B/op | allocs/op |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Master before | Lease | 300 | 400 | 700 | 4200 | 144 | 2 |
| Master before | Chain | 8500 | 11400 | 23800 | 99300 | 168 | 4 |
| Master before | Width4000 | 7800 | 10500 | 14900 | 65500 | 144 | 2 |
| Branch before | Lease | 300 | 500 | 900 | 4200 | 192 | 2 |
| Branch before | Chain | 8600 | 11500 | 15700 | 66600 | 216 | 4 |
| Branch before | Width4000 | 7500 | 9900 | 14100 | 59600 | 192 | 2 |
| Branch before | Width12000 | 46100 | 197100 | 274500 | 369700 | 393409 | 4 |
| Master step 1 | Lease | 300 | 400 | 700 | 4900 | 144 | 2 |
| Master step 1 | Chain | 8500 | 11500 | 26700 | 100500 | 168 | 4 |
| Master step 1 | Width4000 | 8000 | 10700 | 16300 | 82200 | 144 | 2 |
| Segmented | Lease | 300 | 500 | 2400 | 7200 | 240 | 2 |
| Segmented | Chain | 8600 | 11600 | 24800 | 96700 | 264 | 4 |
| Segmented | Width4000 | 11600 | 16000 | 24100 | 95500 | 240 | 2 |
| Segmented | Width12000 | 52200 | 71700 | 112700 | 228800 | 240 | 2 |
| Master step 2 | Lease | 300 | 400 | 700 | 5700 | 144 | 2 |
| Master step 2 | Chain | 8500 | 11500 | 23200 | 101200 | 168 | 4 |
| Master step 2 | Width4000 | 7800 | 10400 | 16300 | 62600 | 144 | 2 |
| Reused contexts | Lease | 200 | 200 | 200 | 1100 | 0 | 0 |
| Reused contexts | Chain | 8300 | 11000 | 15000 | 84700 | 24 | 2 |
| Reused contexts | Width4000 | 11100 | 15100 | 20200 | 102200 | 0 | 0 |
| Reused contexts | Width12000 | 51600 | 70000 | 105200 | 258000 | 0 | 0 |
| Master reused visitor | Lease | 300 | 400 | 600 | 4200 | 144 | 2 |
| Master reused visitor | Chain | 8500 | 11400 | 21300 | 81500 | 144 | 2 |
| Master reused visitor | Width4000 | 7800 | 10600 | 18400 | 71300 | 144 | 2 |
| Final reused visitor | Lease | 200 | 200 | 200 | 300 | 0 | 0 |
| Final reused visitor | Chain | 8200 | 10800 | 12800 | 82800 | 0 | 0 |
| Final reused visitor | Width4000 | 11100 | 17400 | 22200 | 100400 | 0 | 0 |
| Final reused visitor | Width12000 | 51500 | 70100 | 110800 | 248700 | 0 | 0 |

The 12,000-entry path removed about 393 KB/op and substantially reduced p95 and p99 compared with heap growth. Median time increased. The 4,000-entry case regressed versus master because spill dispatch increased the compiler cost of Push and Pop beyond the inline budget. An experiment moving refill into Pop did not recover this cost and was discarded. The chain's p99.9 was close to master with the reused visitor. Zero allocations here are a warmed result for these workloads. First leases, new allocator segments, sparse visited sets, multi-band maps, query result materialization and standalone heap test queues have separate costs.

Run `go test ./internal/graph -run '^$' -bench '^BenchmarkTraversalLease$' -benchmem -benchtime=20000x -count=3` to reproduce the final measurements.

## Segmented frontier fast path

This follow-up supersedes the initial segmented measurements above. The primary queue still has 4,092 slots. A contiguous enqueue now accepts the existing 16-byte NodeDepth value directly in PushEntry. All production BFS and temporal traversal call sites use this entry point. The three-argument Push method remains available for compatibility. The compiler inlined PushEntry and Pop at cost 80 each on this Go build. It did not inline the compatibility wrapper.

Pop advances the live spill cursor when it consumes the last item of a page. The oldest pointer keeps drained pages reachable until spill, rollback or Clear. The spill path detaches only the drained prefix and returns it to the idle list before reusing any pages. Rollback detaches the same prefix before walking backwards, so it cannot restore already-consumed entries. Tests cycle through partial and complete draining, speculative enqueues and repeated reuse without clearing or growing the pool.

### Queue measurements by change

Numbers are nanoseconds, using the same timer and percentiles as above. Each row shows the median of three 20,000-operation runs. Compare each branch measurement with its paired master run because CPU frequency and scheduling varied substantially between trials. Width4000 and Width12000 retain the original three-argument calls. Entry4000 and Entry12000 exercise the new BFS path with identical contents and FIFO checks. The master overlay provides a forwarding adapter for Entry cases. Compare against master Width4000 to avoid charging master for the adapter. Master cannot process Width12000 or Entry12000 correctly. Star4000 adds and drains 4,000 neighbors through graph BFS, including the callback, and checks the visit count. An earlier Star4000 pilot using 10,000 operations measured master at 138100 / 196500 / 288400 / 541400 and the PushEntry stage at 145200 / 211300 / 285400 / 396400.

| Stage | Code | Workload | p50 | p95 | p99 | p99.9 | B/op | allocs/op |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Before | master | Width4000 | 8800 | 12100 | 27700 | 81000 | 144 | 2 |
| Before | master | Chain | 9300 | 12200 | 34700 | 82600 | 144 | 2 |
| Before | branch | Width4000 | 14500 | 20200 | 36800 | 87500 | 0 | 0 |
| Before | branch | Width12000 | 57600 | 88200 | 151300 | 244500 | 0 | 0 |
| Before | branch | Chain | 10600 | 11100 | 26000 | 89400 | 0 | 0 |
| Layout and nosplit (discarded) | master | Width4000 | 7800 | 10600 | 15500 | 64700 | 144 | 2 |
| Layout and nosplit (discarded) | master | Chain | 8500 | 11500 | 21000 | 84700 | 144 | 2 |
| Layout and nosplit (discarded) | branch | Width4000 | 11000 | 14900 | 19400 | 98800 | 0 | 0 |
| Layout and nosplit (discarded) | branch | Width12000 | 50900 | 66400 | 99200 | 279900 | 0 | 0 |
| Layout and nosplit (discarded) | branch | Chain | 8200 | 10700 | 13800 | 73300 | 0 | 0 |
| Deferred recycling | master | Width4000 | 11200 | 14200 | 19400 | 60700 | 144 | 2 |
| Deferred recycling | master | Chain | 22800 | 26600 | 37800 | 105300 | 144 | 2 |
| Deferred recycling | branch | Width4000 | 20200 | 20400 | 31000 | 91100 | 0 | 0 |
| Deferred recycling | branch | Width12000 | 83400 | 105300 | 152800 | 271000 | 0 | 0 |
| Deferred recycling | branch | Chain | 23300 | 23700 | 35600 | 97600 | 0 | 0 |
| Inline Pop | master | Width4000 | 11200 | 14300 | 19000 | 60600 | 144 | 2 |
| Inline Pop | master | Chain | 22800 | 27100 | 35700 | 108000 | 144 | 2 |
| Inline Pop | branch | Width4000 | 15100 | 15100 | 22900 | 66500 | 0 | 0 |
| Inline Pop | branch | Width12000 | 70600 | 76800 | 115200 | 246000 | 0 | 0 |
| Inline Pop | branch | Chain | 23300 | 24600 | 38700 | 111700 | 0 | 0 |
| Wrapped write helper | master | Width4000 | 11200 | 15300 | 24800 | 55100 | 144 | 2 |
| Wrapped write helper | master | Chain | 22900 | 25800 | 36600 | 104200 | 144 | 2 |
| Wrapped write helper | branch | Width4000 | 15100 | 15500 | 22600 | 70600 | 0 | 0 |
| Wrapped write helper | branch | Width12000 | 80900 | 99800 | 143400 | 263700 | 0 | 0 |
| Wrapped write helper | branch | Chain | 23300 | 23600 | 36100 | 89800 | 0 | 0 |
| PushEntry | master | Width4000 | 11000 | 14400 | 18300 | 62800 | 144 | 2 |
| PushEntry | master | Entry4000 | 11200 | 14300 | 17800 | 52900 | 144 | 2 |
| PushEntry | master | Chain | 23300 | 27100 | 37200 | 112800 | 144 | 2 |
| PushEntry | branch | Width4000 | 14700 | 15100 | 18200 | 58900 | 0 | 0 |
| PushEntry | branch | Entry4000 | 8800 | 9000 | 10300 | 40700 | 0 | 0 |
| PushEntry | branch | Width12000 | 81000 | 96000 | 116000 | 208100 | 0 | 0 |
| PushEntry | branch | Entry12000 | 63700 | 67900 | 90000 | 195500 | 0 | 0 |
| PushEntry | branch | Chain | 23300 | 23400 | 29500 | 78800 | 0 | 0 |
| Combined wrap and spill | master | Width4000 | 7300 | 10100 | 16800 | 64700 | 144 | 2 |
| Combined wrap and spill | master | Entry4000 | 7900 | 10900 | 17900 | 73200 | 144 | 2 |
| Combined wrap and spill | master | Star4000 | 143100 | 210100 | 296200 | 518600 | 144 | 2 |
| Combined wrap and spill | master | Chain | 8600 | 11900 | 25700 | 111400 | 144 | 2 |
| Combined wrap and spill | branch | Width4000 | 9600 | 12500 | 15300 | 100200 | 0 | 0 |
| Combined wrap and spill | branch | Entry4000 | 7100 | 9200 | 10600 | 64000 | 0 | 0 |
| Combined wrap and spill | branch | Width12000 | 45300 | 57400 | 92200 | 252100 | 0 | 0 |
| Combined wrap and spill | branch | Entry12000 | 40000 | 50800 | 75800 | 298100 | 0 | 0 |
| Combined wrap and spill | branch | Star4000 | 138600 | 179100 | 306100 | 574200 | 0 | 0 |
| Combined wrap and spill | branch | Chain | 8200 | 9500 | 11700 | 93100 | 0 | 0 |

The first paired run of the combined wrap and spill path reached master parity or better at all four queue percentiles. The compatibility wrapper still costs more at p50, p95 and p99.9. These serial synthetic tests do not establish production tail latency under contention.

### SQL lease lifetime regression

The full regression suite exposed concurrent JOIN MATCH returning incomplete results. The executor returned the same bitset and queue explicitly and again via defer. Reuse allowed the second return to clear a different traversal. Only the deferred releases remain. The original concurrent test passed 500 repetitions after the fix. Another 500 repetitions passed after adding assertions for the exact target IDs and projected slugs in addition to row counts.

A repeat using the same queue harness follows. It measures queue and traversal behavior, excluding the SQL executor. The p99.9 variation across these repeats motivates the longer alternating runs.

| Stage | Code | Workload | p50 | p95 | p99 | p99.9 | B/op | allocs/op |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SQL lease fix | master | Star4000 | 138400 | 195000 | 281100 | 511900 | 144 | 2 |
| SQL lease fix | master | Lease | 300 | 400 | 700 | 3600 | 144 | 2 |
| SQL lease fix | master | Chain | 8500 | 11500 | 20900 | 91800 | 144 | 2 |
| SQL lease fix | master | Width4000 | 7200 | 9900 | 17600 | 62200 | 144 | 2 |
| SQL lease fix | master | Entry4000 | 7800 | 10500 | 18000 | 72200 | 144 | 2 |
| SQL lease fix | branch | Star4000 | 138400 | 182400 | 287700 | 465800 | 0 | 0 |
| SQL lease fix | branch | Lease | 100 | 200 | 200 | 200 | 0 | 0 |
| SQL lease fix | branch | Chain | 8200 | 10000 | 12700 | 74400 | 0 | 0 |
| SQL lease fix | branch | Width4000 | 9600 | 12500 | 15300 | 116200 | 0 | 0 |
| SQL lease fix | branch | Width12000 | 45200 | 58900 | 98600 | 373000 | 0 | 0 |
| SQL lease fix | branch | Entry4000 | 7100 | 9300 | 11100 | 96500 | 0 | 0 |
| SQL lease fix | branch | Entry12000 | 39900 | 51500 | 84900 | 348300 | 0 | 0 |

### Longer confirmation for 4,000 entries

Six runs per implementation with 100,000 operations each alternated which binary ran first. Values are medians of the six run-specific percentiles in microseconds. Master uses its native Push. The branch uses PushEntry as in production traversal.

| Code | p50 | p95 | p99 | p99.9 | B/op | allocs/op |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Master | 7.20 | 9.65 | 16.15 | 71.80 | 144 | 2 |
| Branch | 7.15 | 9.40 | 11.15 | 70.40 | 0 | 0 |

The p99.9 ranges overlapped (64.9–92.5 µs for master and 64.4–75.4 µs for the branch). The clearest gain was at p99. Treat the median and p99.9 as parity.

## Visited overflow and multi-band dominance

The graph-owned bitset now leases extra 128 KiB slots from the existing segmented bitset pool on demand. The dense bitset remains the first lookup for small IDs. A sparse slot holds three blocks of 1,024 hash entries each. Probes check all three key fields and follow a child block after 12 occupied positions. New children leave existing entries in place. Cleared bits keep their table positions until the next generation, so a rollback cannot break another key's lookup.

- Sparse words hold 64 marks each and reserve an impossible band number.
- Oversized (node, band, step) tuples receive unique descending IDs within a traversal. A hash match alone never identifies a state.
- Dominance entries use an impossible step number. The stored minimum is offset by one to distinguish an accepted zero-hop visit from an empty entry. Only accepting states in variable-length later bands participate. A strictly shorter arrival must still expand.

Clear advances a generation counter. On wrap it clears stamps across every allocated block. The owning graph keeps state slabs for reuse at each context's peak demand until scratch shutdown. This trades GC-managed maps for retained off-heap capacity. Even a single sparse mark can trigger one additional 128 KiB slot on a cold context. Pool growth and descriptor creation can still allocate on the Go heap. Standalone heap bitsets in tests use Go-managed blocks. Check Bitset.Err before clearing if manipulating traversal scratch directly. Graph BFS and the temporal BFS executor propagate allocation failures.

### Paired latency measurements

Windows/amd64, Intel Core Ultra 5 236V. Each stage was paired with a fresh master build using source overlays for the same benchmark harness. Each percentile is the median of three run-specific percentiles after 32 warmups and 20,000 timed operations per run. Times are **microseconds**. The benchmark includes leasing and returning scratch space. It excludes graph construction and reuses the callback. At 20,000 samples only about 20 observations are beyond p99.9, so small differences at that percentile should be treated cautiously.

Dense and Sparse each traverse 129 vertices in a two-hop tree. Sparse shifts the IDs above the dense bitset's range. Tuple applies a bounded pattern to the sparse tree. Multi traverses two edge kinds with a variable-length second band and checks 128 accepting endpoints. These trees have unique paths. Master obtains the expected counts and checksums on them even though it cannot remember high IDs. Overflow writes and checks 512 widely spaced high IDs directly. Master failed that correctness check, so its timing is omitted.

| Stage | Code | Case | p50 | p95 | p99 | p99.9 | B/op | allocs/op |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Before | master | Dense | 17.4 | 24.1 | 50.5 | 152.7 | 144 | 2 |
| Before | master | Sparse | 17.3 | 23.0 | 46.4 | 143.1 | 144 | 2 |
| Before | master | Tuple | 17.6 | 24.0 | 48.1 | 137.6 | 144 | 2 |
| Before | master | Multi | 32.9 | 45.7 | 75.0 | 233.0 | 144 | 2 |
| Before | branch | Dense | 17.7 | 23.2 | 35.4 | 145.2 | 0 | 0 |
| Before | branch | Sparse | 21.2 | 28.2 | 47.2 | 138.8 | 0 | 0 |
| Before | branch | Tuple | 19.7 | 26.0 | 34.6 | 128.0 | 0 | 0 |
| Before | branch | Multi | 47.5 | 62.9 | 107.1 | 357.8 | 0 | 0 |
| Before | branch | Overflow | 5.3 | 7.0 | 8.1 | 43.9 | 0 | 0 |
| Sparse words | master | Dense | 17.5 | 23.6 | 48.3 | 134.0 | 144 | 2 |
| Sparse words | master | Sparse | 17.3 | 23.0 | 44.3 | 138.6 | 144 | 2 |
| Sparse words | master | Tuple | 17.6 | 23.9 | 48.4 | 144.6 | 144 | 2 |
| Sparse words | master | Multi | 32.9 | 44.4 | 74.0 | 210.1 | 144 | 2 |
| Sparse words | branch | Dense | 17.1 | 22.5 | 33.8 | 154.9 | 0 | 0 |
| Sparse words | branch | Sparse | 15.9 | 21.0 | 34.9 | 127.2 | 0 | 0 |
| Sparse words | branch | Tuple | 19.4 | 25.7 | 39.3 | 152.8 | 0 | 0 |
| Sparse words | branch | Multi | 37.4 | 49.9 | 96.8 | 354.7 | 0 | 0 |
| Sparse words | branch | Overflow | 3.3 | 4.4 | 4.9 | 16.4 | 0 | 0 |
| Pattern keys | master | Dense | 17.4 | 23.6 | 46.3 | 137.4 | 144 | 2 |
| Pattern keys | master | Sparse | 17.3 | 23.4 | 44.7 | 132.2 | 144 | 2 |
| Pattern keys | master | Tuple | 17.6 | 23.4 | 43.7 | 126.8 | 144 | 2 |
| Pattern keys | master | Multi | 32.9 | 47.1 | 84.1 | 197.3 | 144 | 2 |
| Pattern keys | branch | Dense | 17.1 | 22.5 | 26.9 | 140.5 | 0 | 0 |
| Pattern keys | branch | Sparse | 15.9 | 20.9 | 27.2 | 144.6 | 0 | 0 |
| Pattern keys | branch | Tuple | 16.7 | 22.3 | 42.0 | 134.5 | 0 | 0 |
| Pattern keys | branch | Multi | 36.0 | 48.0 | 86.6 | 231.6 | 0 | 0 |
| Pattern keys | branch | Overflow | 3.4 | 4.4 | 5.1 | 20.0 | 0 | 0 |
| Dominance | master | Dense | 17.4 | 23.1 | 40.4 | 138.3 | 144 | 2 |
| Dominance | master | Sparse | 17.3 | 23.6 | 47.9 | 128.8 | 144 | 2 |
| Dominance | master | Tuple | 17.6 | 24.1 | 50.0 | 141.0 | 144 | 2 |
| Dominance | master | Multi | 33.1 | 52.2 | 110.9 | 219.1 | 144 | 2 |
| Dominance | branch | Dense | 17.0 | 22.6 | 29.7 | 144.3 | 0 | 0 |
| Dominance | branch | Sparse | 15.9 | 21.0 | 26.0 | 110.8 | 0 | 0 |
| Dominance | branch | Tuple | 16.5 | 22.0 | 33.9 | 123.4 | 0 | 0 |
| Dominance | branch | Multi | 33.0 | 44.0 | 73.7 | 218.9 | 0 | 0 |
| Dominance | branch | Overflow | 3.3 | 4.4 | 5.1 | 24.5 | 0 | 0 |

The pre-change branch already reported zero warm allocations because its maps retained capacity. The change removes those maps from the graph's visited state. It does not eliminate all Go-managed memory in query execution. Multi p99 fell from 107.1 to 73.7 µs on the branch. The dense control's p99.9 was 144.3 µs versus 138.3 µs on the final master run.

### Correctness checks

The reference test enumerates each walk layer without dominance pruning and compares accepting vertex sets for every band in 300 deterministic cyclic patterns. Additional tests exercise 20,000 sparse marks, 5,000 steps on the maximum vertex ID, exact hash collisions across multiple slots, rollback, generation wrap, zero-hop minima, shorter later arrivals, growth errors and eight concurrent leases spanning graph close.

Run `go test ./internal/graph -run '^$' -bench '^BenchmarkTraversalVisited$' -benchmem -benchtime=20000x -count=3` for the current branch.

### Dense reset follow-up

The earlier dense p99.9 gap did not repeat consistently. We measured one implementation change. Each dense Set now expands a half-open range of word indices to include the new mark. A fresh lease begins with zeroed data. ClearBit only removes marks, so it never needs to expand the range. Clearing the range therefore removes every possible dense mark, including marks before and after speculative rollback. Sparse state still resets independently by generation.

For IDs 1 through 129 the reset touches three words (24 bytes) instead of 16,376 words (131,008 bytes). Widely separated dense IDs can still span the full buffer. No extra off-heap pages or per-visit Go allocations are required.

Each stage alternated the order of master and branch binaries for six 60,000-operation runs per binary. Master was 9b2271e8. The figures are medians of run percentiles in microseconds, including scratch acquisition and release.

| Stage | Code | p50 | p95 | p99 | p99.9 | p99.9 range | B/op | allocs/op |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Before | master | 17.40 | 23.65 | 46.75 | 167.05 | 149.5–178.3 | 144 | 2 |
| Before | branch | 17.10 | 22.70 | 42.40 | 165.50 | 151.7–183.9 | 0 | 0 |
| After | master | 17.30 | 22.90 | 42.65 | 156.30 | 140.5–172.9 | 144 | 2 |
| After | branch | 15.60 | 20.25 | 31.95 | 151.00 | 140.8–161.7 | 0 | 0 |

The final p99 was 25% lower than its paired master run. The p99.9 ranges overlap and master also got faster between stages. Treat dense p99.9 as parity. The results do not establish a speedup at that percentile.

The controls below use three alternating runs of 20,000 operations for each workload. The direct overflow case still fails on master. The branch's multi-band p99.9 remained above master in this shorter series, although its absolute value decreased. All warmed branch cases retained zero allocations.

| Stage | Code | Case | p50 | p95 | p99 | p99.9 | B/op | allocs/op |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Before | master | Dense | 17.4 | 23.3 | 41.4 | 170.0 | 144 | 2 |
| Before | branch | Dense | 17.0 | 22.3 | 31.5 | 162.8 | 0 | 0 |
| Before | master | Sparse | 17.2 | 22.9 | 44.0 | 157.5 | 144 | 2 |
| Before | branch | Sparse | 15.9 | 20.9 | 35.7 | 164.7 | 0 | 0 |
| Before | master | Tuple | 17.5 | 23.0 | 41.1 | 166.3 | 144 | 2 |
| Before | branch | Tuple | 16.5 | 21.7 | 35.5 | 157.0 | 0 | 0 |
| Before | master | Multi | 32.8 | 43.2 | 75.1 | 234.6 | 144 | 2 |
| Before | branch | Multi | 33.0 | 43.7 | 91.6 | 246.4 | 0 | 0 |
| Before | branch | Overflow | 3.4 | 4.3 | 5.1 | 29.5 | 0 | 0 |
| After | master | Dense | 17.4 | 22.9 | 40.4 | 152.7 | 144 | 2 |
| After | branch | Dense | 15.6 | 20.5 | 31.4 | 149.2 | 0 | 0 |
| After | master | Sparse | 17.3 | 23.4 | 46.8 | 149.0 | 144 | 2 |
| After | branch | Sparse | 15.9 | 19.4 | 29.4 | 137.3 | 0 | 0 |
| After | master | Tuple | 17.5 | 23.3 | 42.9 | 168.1 | 144 | 2 |
| After | branch | Tuple | 16.5 | 21.5 | 30.2 | 161.7 | 0 | 0 |
| After | master | Multi | 32.8 | 43.6 | 76.3 | 218.2 | 144 | 2 |
| After | branch | Multi | 31.5 | 41.5 | 73.5 | 228.5 | 0 | 0 |
| After | branch | Overflow | 3.4 | 4.4 | 5.5 | 25.9 | 0 | 0 |

For the longer dense measurement, use `go test ./internal/graph -run '^$' -bench '^BenchmarkTraversalVisited$/^Dense$' -benchmem -benchtime=60000x -count=6`. For paired comparisons use the same harness on both revisions and alternate single runs. The new tests compare the visited set against an independent bitmap after 65,536 randomized mark and rollback operations and check lease reuse across word, dense and sparse boundaries.

### Multi-band FIFO follow-up

Single-seed FIFO traversal can share an accepting visited key within a band if every preceding band has exactly one possible length. Each previous band adds the same number of hops and one queue transition to every arrival. Therefore queue depth orders arrivals by local step. The first accepted visit to a vertex has the greatest remaining hop budget. A later accepted visit cannot add an endpoint. Steps below the minimum keep separate keys.

BeginFIFOPattern applies this rule through the first variable-length band, including after fixed zero-hop transitions. Subsequent bands keep their distinct step keys and off-heap dominance minima. The live and temporal BFS executors use this rule. Generic BeginPattern callers retain the previous behavior. The regression tests cover a too-early arrival followed by an accepted visit, duplicate suppression, a reused bitset switching to a variable prefix, and an unavailable overflow allocator.

The Multi fixture uses a one-hop first band and a second band of one to two hops. The longer comparison alternates execution order across six runs per binary of 60,000 operations each, on Windows/amd64 against master 9b2271e8. Values are medians of per-run percentiles in microseconds.

| Stage | Code | p50 | p95 | p99 | p99.9 | p99.9 range | B/op | allocs/op |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Before | master | 32.90 | 46.45 | 92.80 | 265.00 | 217.4–311.1 | 144 | 2 |
| Before | branch | 31.55 | 42.75 | 86.20 | 252.30 | 225.3–376.2 | 0 | 0 |
| After | master | 32.70 | 45.40 | 91.65 | 256.90 | 233.5–334.9 | 144 | 2 |
| After | branch | 32.50 | 43.05 | 88.70 | 218.30 | 213.8–246.1 | 0 | 0 |

The earlier p99.9 gap was not consistent in the longer baseline. The final branch median p99.9 was 15% below paired master. Run ranges overlap. Branch p50, p95 and p99 rose slightly from the previous branch run. This is a tail-latency result for the measured fixture.

The shorter control series uses three alternating runs of 20,000 operations each. Variable allows one to two hops in the first band, forcing full later-band tracking even though this tree contains only one matching first-band hop. Its final p99.9 was close to master. Master fails the direct overflow correctness check as described above.

| Stage | Code | Case | p50 | p95 | p99 | p99.9 | B/op | allocs/op |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Before | master | Multi | 32.8 | 47.4 | 99.6 | 231.9 | 144 | 2 |
| Before | branch | Multi | 32.9 | 43.8 | 85.9 | 237.3 | 0 | 0 |
| Before | master | Variable | 44.0 | 59.4 | 113.2 | 271.9 | 144 | 2 |
| Before | branch | Variable | 44.6 | 59.9 | 123.5 | 331.4 | 0 | 0 |
| Before | master | Dense | 17.4 | 23.3 | 49.0 | 164.0 | 144 | 2 |
| Before | branch | Dense | 15.7 | 20.3 | 28.2 | 134.8 | 0 | 0 |
| Before | master | Sparse | 17.3 | 22.7 | 41.6 | 155.3 | 144 | 2 |
| Before | branch | Sparse | 16.0 | 21.3 | 37.9 | 162.6 | 0 | 0 |
| Before | master | Tuple | 17.4 | 22.9 | 45.1 | 152.5 | 144 | 2 |
| Before | branch | Tuple | 17.2 | 22.5 | 40.6 | 181.9 | 0 | 0 |
| Before | branch | Overflow | 3.4 | 4.4 | 5.0 | 39.3 | 0 | 0 |
| After | master | Multi | 32.6 | 42.5 | 69.6 | 228.9 | 144 | 2 |
| After | branch | Multi | 32.5 | 42.2 | 74.1 | 202.6 | 0 | 0 |
| After | master | Variable | 43.9 | 58.9 | 109.2 | 271.1 | 144 | 2 |
| After | branch | Variable | 44.7 | 55.9 | 96.6 | 273.3 | 0 | 0 |
| After | master | Dense | 17.4 | 23.2 | 43.3 | 169.9 | 144 | 2 |
| After | branch | Dense | 15.7 | 20.5 | 33.1 | 156.9 | 0 | 0 |
| After | master | Sparse | 17.3 | 23.2 | 48.5 | 186.5 | 144 | 2 |
| After | branch | Sparse | 15.9 | 20.8 | 26.9 | 135.7 | 0 | 0 |
| After | master | Tuple | 17.4 | 22.7 | 40.5 | 163.9 | 144 | 2 |
| After | branch | Tuple | 17.2 | 22.7 | 39.3 | 164.5 | 0 | 0 |
| After | branch | Overflow | 3.4 | 4.4 | 5.5 | 36.5 | 0 | 0 |

Use `go test ./internal/graph -run '^$' -bench '^BenchmarkTraversalVisited$/^Multi$' -benchmem -benchtime=60000x -count=6` to repeat the long branch measurement. For paired runs apply the same harness to master and alternate individual runs.

## HNSW

The seeded fixture has 512 training/index vectors of dimension 64 and 32 held-out queries. It uses 4-bit scalar quantization, k = 10 and a beam of 64. Exact top ten results come from exhaustive scoring. The coverage test separately counts misses during traversal, beam retention, budget truncation and rescoring. For all three metrics the standard path retained 320/320 after reranking 32. This is a fixture result, not a general recall guarantee.

| Search | Initial | Immediately after metric change | Final |
| --- | ---: | ---: | ---: |
| Squared L2 | 68.21 µs | 61.88 µs | 68.68 µs |
| Cosine | 103.41 µs | 41.43 µs | 95.16 µs |
| Negative inner product | 105.78 µs | 42.11 µs | 95.79 µs |

The large intermediate cosine and inner-product gains did not reproduce on the final branch. Non-L2 scoring uses the configured metric and normalizes decompressed cosine vectors. Final standard searches allocated 750 bytes and 21 objects per operation.

- `libravdb.WithRerankBudget(ctx, 32)` limits rescoring separately from the beam. Zero keeps the default. Positive limits are at least k and filtered searches retain full reranking. Paired final L2 runs took 70.90 µs at full budget and 64.38 µs at 32, both at 750 bytes/op.
- `libravdb.WithTwoBitNavigation(ctx)` enables experimental sign and magnitude planes with per-vector magnitude centroids. The popcount kernel computes the dot product of the reconstructed vectors. Tail dimensions and metric conversions are checked against scalar decoding. This is a CPU adaptation. It retains the canonical vectors and lazily adds cached codes. One query added 36,000 bytes of code headers and planes, excluding map and allocator overhead. The cache is released with the nodes.
- Final L2 routing took 64.15 µs with two-bit codes versus 68.68 µs standard, with 857 versus 750 bytes/op. Top-ten hits after full reranking were 315/320 for L2, 302/320 for inner product and 305/320 for cosine. Rescoring cannot restore candidates that the approximate search dropped. Leave it disabled when recall is paramount.
- The extra AVX2 prefetch experiment increased standard L2 from 70.04 to 78.55 µs and was reverted. Existing prefetch paths remain intact.

## Historical distance centrality

`db.DistanceCentralityAtLSN(ctx, collection, lsn)` pins an exact snapshot and resolves historical vertex identities. It uses all outgoing edge kinds within the visible collection, with one hop per edge. For each source let r be the number of other reachable vertices, S the sum of their shortest distances and N the visible vertex count. Harmonic centrality is the sum of reciprocal distances. Corrected closeness is r² / ((N − 1) S). Isolates score zero. A historical identity that cannot be reconstructed returns an error. This API recomputes the specified snapshot.

| Workload | Queue reference | Always packed | Final |
| --- | ---: | ---: | ---: |
| 68-record snapshot including storage lookup | 110.73 µs | 129.93 µs | 112.70 µs |
| 512-vertex dense calculation, transpose reused | 43.68 ms | 0.375 ms | 0.420 ms |
| Same dense calculation including transpose build | 43.68 ms | — | 1.940 ms |

Small or sparse snapshots use the queue. The 68-record case returned to 100,723 bytes/op from 103,027. Dense calculations including transpose construction used 1,705,216 bytes/op versus 24,576 for the queue. The dense measurement excludes snapshot reads and exercises the kernel directly. Cold here means constructing the transpose, not evicting filesystem caches.

## Reproduction

```powershell
go test ./... -count=1
go test ./internal/graph -run 'TestFrontier|TestAlgebra|TestLaterBand' -bench '^Benchmark(Algebra|FrontierChurn|FrontierGrowth)$' -benchmem -benchtime=300ms -count=5
go test ./libravdb -run 'TestDistance(AtLSN|Parity)|TestPacked' -bench '^Benchmark(PackedJoin|DistanceAtLSN|DistanceDense|PackedDense|PackedDenseCold|DistanceDenseCold)$' -count=3 -benchmem -benchtime=200ms
go test ./internal/index/hnsw -run 'TestNavigation|TestRerankBudget|TestTwoBit' -v -bench 'BenchmarkBudget|BenchmarkNavigationMetrics|BenchmarkTwoBit' -benchmem -benchtime=200ms -count=3
```

New APIs and kernels use in-branch scalar or disabled-mode comparisons where master had no equivalent. The earlier per-change numbers reflect the implementation stages. Run timings separately from the full test suite to avoid contention.
