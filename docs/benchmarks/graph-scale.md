# Anchored graph reads at scale

[Raw stage results](graph-scale.csv) cover 162 measurements on an Intel Core Ultra 5 236V with eight logical processors. The Go benchmark uses Go 1.27.5 and the same harness on master f2046052 and the feature branch. Windows results use QueryPerformanceCounter. Linux results use Ubuntu 24.04 on WSL 2, with the Go binary cross-compiled for linux/amd64 with CGO disabled.

## Matched reads

Each graph has N users, IDs u0 through u(N−1), numeric age i modulo 36, and six directed Friend edges from i to (7i+j) modulo N for j from 1 through 6. This gives 60,000 or 600,000 edges. The User ID is indexed in both databases. The fixture is synthetic and distinct from the original vendor report. The nine parameterized Cypher shapes follow [FalkorDB benchmark c7865793](https://github.com/FalkorDB/benchmark/blob/c78657939ef10e1f56ef7816584b8c4304cb8e10/src/queries_repository.rs). Zero hops returns a user. Expansions return IDs with LIMIT 100, DISTINCT from two hops onward, and optionally a terminal age >= 18 predicate.

One serial reader runs three initial probes at 0, 19 and N−1, then seeds (7919 × i) modulo N starting at i = 0. The 10,000-user graph uses 100 iterations per shape and the 100,000-user graph uses 30. The CSV contains nearest-rank percentiles. The p99 at 30 samples is the maximum, unsuitable for tail guarantees. The Go benchmark mean includes benchmark-loop bookkeeping. Percentiles use per-query timers. Setup, indexing and shutdown are excluded.

LibraVDB runs embedded with synchronous durability. FalkorDB Lite 0.14.0 loads graph module 6.4.0 via the FalkorDB Python 1.8.2 client and a local server. FalkorDB timings include client transport and result decoding. The comparison describes these application paths, not isolated engine execution. The measurements cover warm reads only. No write, durability, resident memory or concurrency comparison is implied.

All times below are microseconds. The three mean columns use the same WSL environment.

| Users | Hops | Master mean | LibraVDB mean | FalkorDB mean | LibraVDB p50 | FalkorDB p50 |
|---:|---|---:|---:|---:|---:|---:|
| 10000 | 0 | 5918.0 | 7.1 | 235.8 | 6.0 | 212.7 |
| 10000 | 1 | 5961.1 | 18.1 | 273.2 | 15.9 | 250.9 |
| 10000 | 1 filtered | 6216.3 | 21.7 | 309.5 | 20.0 | 299.2 |
| 10000 | 2 | 6147.2 | 76.1 | 327.1 | 77.6 | 317.9 |
| 10000 | 2 filtered | 6150.2 | 106.2 | 332.1 | 102.8 | 322.2 |
| 10000 | 3 | 6324.3 | 290.4 | 447.0 | 293.8 | 425.7 |
| 10000 | 3 filtered | 6407.6 | 334.8 | 403.2 | 312.7 | 375.5 |
| 10000 | 4 | 7578.1 | 1100.2 | 568.3 | 1021.0 | 545.8 |
| 10000 | 4 filtered | 8316.9 | 1465.8 | 600.1 | 1319.0 | 544.2 |
| 100000 | 0 | 102676.3 | 6.5 | 301.8 | 5.8 | 291.9 |
| 100000 | 1 | 103262.9 | 22.7 | 380.5 | 19.0 | 351.0 |
| 100000 | 1 filtered | 107232.0 | 27.1 | 392.3 | 24.4 | 386.7 |
| 100000 | 2 | 106407.1 | 90.1 | 402.9 | 86.7 | 395.8 |
| 100000 | 2 filtered | 105435.7 | 99.4 | 333.7 | 91.6 | 314.4 |
| 100000 | 3 | 109676.8 | 338.8 | 452.7 | 312.4 | 440.2 |
| 100000 | 3 filtered | 105261.9 | 347.7 | 453.8 | 331.9 | 423.8 |
| 100000 | 4 | 105108.2 | 1487.5 | 715.0 | 1438.0 | 693.9 |
| 100000 | 4 filtered | 107096.1 | 1763.4 | 675.7 | 1655.0 | 646.1 |

## Result validation

Independent enumerators in Go and Python track used directed relationships. When there are over 100 possible answers, any 100 valid distinct IDs satisfy the unordered LIMIT. The Go validation replays all measured seeds outside timing. Python validates the timed results after collecting the samples. Both passed all 1,170 timed cases.

A separate warmup probe exposed a semantic difference on both sizes. The sixth outgoing edge of u(N−1) is a self-loop. At two hops FalkorDB returned that starting ID in addition to the valid endpoints, both with and without the age filter. Returning to this ID in two hops requires using the self-loop twice. LibraVDB excludes that trail. No timed seed was removed. The Python harness reports this known extra ID separately and fails on mismatches in timed queries.

## Native Windows stages

The profile of the original branch attributed 3.08 of 3.27 cumulative CPU seconds inside executeCypherMultiPath to loadVertices. The CSV records each change in order. Times below are mean milliseconds for 100,000 users. Bytes are allocated Go heap bytes per filtered four-hop query.

| Stage | Point | Four hops | Four hops filtered | Bytes | Allocations |
|---|---:|---:|---:|---:|---:|
| master | 103.194 | 96.037 | 97.217 | 120599278 | 422866 |
| branch at 942c17eb | 97.204 | 93.505 | 97.271 | 120304035 | 416695 |
| overlay | 82.306 | 93.698 | 98.400 | 100752507 | 416436 |
| anchor | 0.008 | 1.650 | 2.853 | 2014778 | 14822 |
| leaf | 0.007 | 1.494 | 1.856 | 670933 | 7032 |

The overlay step skips rebuilding a snapshot through an empty write set. This reduced bytes but did not consistently improve latency. The anchor step resolves the starting ID and loads reached records through the reverse directory. The leaf step avoids retaining terminal records for eligible DISTINCT and COUNT chains and evaluates a qualified terminal predicate using the existing scalar evaluator. The remaining four-hop workload can still examine 1,296 candidate trails per seed.

The fast path requires a fresh single-owner, unsharded graph read, a string ID anchor with its table label and a supported fixed-length pattern. The storage reader validates the latest commit, reverse identity and payload together under a read lock. If the live lookup becomes invalid, the query discards partial results and retries using the original pinned epoch through the general reader. Historical, staged, multi-owner, unanchored, mixed, scoped and more complex patterns retain the scan. The live record count preserves the existing collection work charge even when the query allocates only reached records.

## Reproduction

Use a fresh directory reserved for these fixtures. The Go benchmark reopens its generated files if present. Seed once before measuring so the first timed run also uses a reopened file. Run the same test files on master, including the expansionQuery helper and Windows benchmark clock. On Linux the Windows clock file is automatically excluded.

```bash
export LIBRA_SCALE_DIR="$(mktemp -d)"
for n in 10000 100000; do
  export LIBRA_SCALE_N="$n"
  it=100
  if [ "$n" = 100000 ]; then it=30; fi
  go test ./libravdb -run '^TestGraphScaleSeeds$' -count=1
  go test ./libravdb -run '^$' -bench '^BenchmarkGraphScale$' -benchtime="${it}x" -benchmem
done
python3 -m venv "$LIBRA_SCALE_DIR/venv"
"$LIBRA_SCALE_DIR/venv/bin/pip" install falkordblite==0.14.0 falkordb==1.8.2
"$LIBRA_SCALE_DIR/venv/bin/python" benchmark/falkor_scale.py
```

The Python output arrays report vertex count, hops, filter flag, iterations, mean ns, p50 µs, p95 µs and p99 µs. The original WSL anchor measurements included the first use after seeding. The final and master measurements reopened those databases.
