# Read allocations and flat checkpoints

**Historical regression.** See the [recovery and retest](memory_bursts.md).
The first eight-reader Get burst after flat 100k
ingest was slower than master on Windows. The normal suite runs metadata
and single-reader Get first, so it missed this transition. See the
[post-ingest checks](#post-ingest-checks) before using these results.

[Raw measurements](memory_reads.csv) cover 27 workloads, three builds and six
rounds on Windows amd64 with Go 1.27.5. Each round ran the builds in a
different order, covering all six permutations. Each fixture ran in a new
process with the same TestMemoryBaseline workload and 128-dimensional vectors.

- **Master** (`base`) used 0128d017 and memory v1.3.0.
- **Prior** (`next`) used the [initial recovery changes](memory_phase0.md)
  with memory v1.4.1, including the solo writer and batch locking changes.
- **Candidate** (`read`) added the read and checkpoint changes below.
  After this run, early equality checks were restricted to scalar predicates
  to preserve composite cloning semantics. The fixture uses string predicates.
  The separate API benchmarks below include this guard. The final build
  also uses exact-length vector copies and separates the engine lock from
  the status flags. It was retested on the API and post-ingest workloads.

## Where the allocations went

Sampled allocation profiles of the prior build showed a second vector and
metadata copy in ListByMetadata after Get had already produced isolated
rows. Indexed reads now compact the owned candidates in place. Unindexed
single-file scans check scalar equality before copying each matching row.
The table uses medians per call except for ingest, which uses bytes per row.

| Workload | Prior bytes | Candidate bytes | Prior allocations | Candidate allocations | Prior p99 µs | Candidate p99 µs |
|---|---:|---:|---:|---:|---:|---:|
| flat 10k metadata | 201648.98 | 96723.01 | 730.01 | 313.01 | 315.35 | 241.85 |
| flat 10k filtered | 115887.63 | 23931.14 | 731.79 | 235.33 | 1198.35 | 1043.45 |
| flat 100k ingest | 5458 | 3436.44 | 12.15 | 12.13 | 48420.3 | 47794.3 |
| flat 100k metadata | 2044709.79 | 984635.22 | 7047.01 | 3015.01 | 2593.95 | 1887.55 |
| flat 100k filtered | 116059.44 | 24176.16 | 731.99 | 235.78 | 6600.3 | 6460 |
| hnsw 10k metadata | 201648.52 | 96720.19 | 730.01 | 313 | 349.05 | 237.35 |
| hnsw 10k filtered | 123104.56 | 31131.2 | 830.97 | 334.49 | 1393.1 | 1296.05 |

For 1,000 flat 100k metadata calls, median GC CPU time fell from 1,200
to 531 ms and cycles from 38 to 18. GC CPU time sums work across cores.
The phase clock also includes ID conversion and latency sampling.

Filtered queries still rank the same overfetched candidates. A single
scalar equality predicate can reject a row under the storage read lock
before copying its payload. Its score stays in the ranking window, so a
rejection cannot promote a hit from outside the original window. Ordinal-only
candidates still load vectors for exact rescoring. Custom filters keep the
original post-hydration path. The search still pays for distance calculations.

## Checkpoint cost and memory

The 100k ingest profile attributed about 192 MiB of allocations to growing
the flat snapshot encoder and 33 MiB to copying the body into a second
buffer. The encoder now sizes and writes the same pinned generation,
including the header in the allocation. The v2 format and CRC are unchanged.

Median 100k ingest peak working set fell from 452.85 to 374.31 MiB versus
the prior build. Live heap stayed near 61 MiB and scannable heap near
45.6 MiB. Metadata maps remain the largest sampled live allocation source.
This change addresses temporary allocation volume. It does not eliminate
the checkpoint stall. Ingest p99 per 1,000-row batch was 47.79 ms, versus
48.42 ms prior and 47.27 ms on master.

## Throughput

Values are median rows/s for ingest and calls/s otherwise. Changes compare
the candidate with each baseline. Wins count higher throughput in paired
rounds against master / prior. Small differences are descriptive. In
particular, eight-reader flat 100k Get and single-reader HNSW top-10 were
slightly below master, with three and four wins respectively.

| Fixture | Phase | Workers | Master | Prior | Candidate | vs master | vs prior | Wins / 6 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| flat 10k | ingest | 1 | 139,064 | 188,370 | 189,243 | +36.08% | +0.46% | 6 / 3 |
| flat 10k | metadata | 1 | 8,104 | 11,045 | 17,400 | +114.72% | +57.54% | 6 / 5 |
| flat 10k | get | 1 | 1,286,604 | 1,263,531 | 1,291,685 | +0.39% | +2.23% | 3 / 3 |
| flat 10k | get | 8 | 2,906,246 | 2,990,110 | 3,003,500 | +3.35% | +0.45% | 5 / 2 |
| flat 10k | top10 | 1 | 1,888 | 1,908 | 1,926 | +2.03% | +0.93% | 6 / 4 |
| flat 10k | top10 | 8 | 8,700 | 9,218 | 9,595 | +10.28% | +4.09% | 6 / 5 |
| flat 10k | filtered | 1 | 1,569 | 1,523 | 1,610 | +2.61% | +5.70% | 5 / 6 |
| flat 10k | update | 1 | 885 | 2,025 | 2,122 | +139.78% | +4.77% | 6 / 3 |
| flat 10k | mixed | 10 | 8,804 | 20,774 | 20,733 | +135.50% | -0.20% | 6 / 4 |
| flat 100k | ingest | 1 | 96,958 | 119,624 | 125,706 | +29.65% | +5.08% | 6 / 6 |
| flat 100k | metadata | 1 | 1,036 | 1,054 | 1,601 | +54.52% | +51.91% | 6 / 6 |
| flat 100k | get | 1 | 1,094,495 | 1,125,992 | 1,125,615 | +2.84% | -0.03% | 4 / 3 |
| flat 100k | get | 8 | 3,352,498 | 3,373,533 | 3,351,171 | -0.04% | -0.66% | 3 / 3 |
| flat 100k | top10 | 1 | 179 | 182 | 186 | +3.77% | +2.37% | 5 / 5 |
| flat 100k | top10 | 8 | 943 | 951 | 953 | +1.09% | +0.20% | 4 / 3 |
| flat 100k | filtered | 1 | 174 | 176 | 184 | +5.98% | +4.98% | 5 / 5 |
| flat 100k | update | 1 | 870 | 2,035 | 2,158 | +147.92% | +6.04% | 6 / 5 |
| flat 100k | mixed | 10 | 8,910 | 20,812 | 21,079 | +136.56% | +1.28% | 6 / 4 |
| hnsw 10k | ingest | 1 | 11,208 | 11,380 | 11,400 | +1.72% | +0.18% | 6 / 4 |
| hnsw 10k | metadata | 1 | 9,777 | 10,109 | 18,672 | +90.98% | +84.71% | 6 / 6 |
| hnsw 10k | get | 1 | 1,149,620 | 1,292,600 | 1,288,617 | +12.09% | -0.31% | 5 / 3 |
| hnsw 10k | get | 8 | 2,599,021 | 2,653,225 | 2,739,323 | +5.40% | +3.25% | 4 / 4 |
| hnsw 10k | top10 | 1 | 1,627 | 1,635 | 1,624 | -0.14% | -0.65% | 4 / 2 |
| hnsw 10k | top10 | 8 | 8,282 | 8,457 | 8,452 | +2.06% | -0.05% | 3 / 3 |
| hnsw 10k | filtered | 1 | 1,349 | 1,328 | 1,412 | +4.69% | +6.35% | 6 / 6 |
| hnsw 10k | update | 1 | 463 | 681 | 681 | +46.96% | -0.05% | 6 / 3 |
| hnsw 10k | mixed | 10 | 5,508 | 8,407 | 8,396 | +52.42% | -0.13% | 6 / 3 |

## API allocations

The [API samples](memory_reads_api.csv) used four alternating pairs of test
binaries with `-test.run=^$ -test.bench=BenchmarkOwnedReads -test.benchtime=500ms`.
For a local check run `go test ./benchmark/cmd/report -run '^$' -bench '^BenchmarkOwnedReads$' -benchmem -benchtime=500ms -count=4`.
This separate flat 10k fixture precomputes IDs and uses the Go benchmark
clock. With one metadata field and a 512-byte vector, Get allocated 848
bytes in three allocations versus 928 bytes in four on master. The extra
allocations in the phase report include instrumentation and ID generation.
Returning mutable data still requires private payloads. The metadata
benchmark checks 100 results and the filtered benchmark checks the expected
single match among the nearest 100 candidates.

| API | Master B/op | Candidate B/op | Master allocations | Candidate allocations |
|---|---:|---:|---:|---:|
| Get | 928 | 848 | 4 | 3 |
| ListByMetadata | 209,600 | 96,672 | 825 | 308 |
| Filtered search | 117,032 | 25,199 | 720 | 224 |

## Post-ingest checks

The [follow-up measurements](memory_reads_checks.csv) used the same
fixtures, stats and 16 warmup rounds. Test overlays skipped unrelated
timed phases. Each comparison alternated build order for six pairs.
Throughput is the median number of calls per second.

| Run | Phase | Master | Candidate | Change |
|---|---|---:|---:|---:|
| confirm53 | Flat Get, 8 readers, 1M | 3,219,388 | 2,935,372 | −8.82% |
| again53 | Same binaries, 1M | 3,192,083 | 2,891,195 | −9.43% |
| dual53 | Flat Get, 8 readers, 3M | 3,200,480 | 3,286,561 | +2.69% |
| dual53 | Subsequent 3M without per-call timers | 3,479,482 | 3,707,968 | +6.57% |
| last53 | Final flat Get, 8 readers, 1M | 3,214,646 | 2,982,775 | −7.21% |
| last53 | Final HNSW top-10, 1 reader, 4k | 1,608 | 1,616 | +0.48% |
| pure53 | Final flat Get, first 1M without per-call timers | 3,509,677 | 3,426,209 | −2.38% |
| pure53 | Subsequent 1M with timers | 3,306,010 | 3,388,299 | +2.49% |

The CSV marks phases without per-call timers as `untimed`. Their wall
time is measured and the zero percentile fields are unavailable.
The first three runs used the scalar guard before the final copy and
layout changes. The final allocation checks still measured 848 B and
3 allocations for Get, 96,672 B and 308 for metadata, and about 25,199 B
and 224 for filtered search.

In a [separate Windows run](memory_reads_faults.csv), the final build
and master each ran two consecutive 1M Get phases after ingest. For each
pair and build the two Get rows appear in execution order. Faults are
process-wide deltas from K32GetProcessMemoryInfo around each timed phase.

| Phase | Master faults | Candidate faults | Master units/s | Candidate units/s | Master / candidate p99 µs |
|---|---:|---:|---:|---:|---:|
| Ingest | 196,740 | 172,705 | 96,958 | 125,505 | 46,566 / 48,046 |
| First Get burst | 869 | 18,168 | 3,249,421 | 3,041,055 | 10.75 / 11.10 |
| Second Get burst | 39 | 1,656 | 3,300,519 | 3,351,877 | 10.70 / 10.85 |

The lower ingest peak coincides with more page faults during the initial
read burst. The counter includes soft faults and does not identify the
faulting allocation. These observations do not establish a single cause.
Changing lock striping or reverting the checkpoint encoder alone did not
reliably restore the first burst. No artificial warmup or extra memory
reservation was added to production.
