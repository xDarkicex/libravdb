# Changelog

All releases follow [Go module versioning](https://go.dev/doc/modules/version-numbers). The Go module path is `github.com/xDarkicex/libravdb` (major version 1). Human release numbers are mapped to Go module versions below.

## 1.6.84 - 2026-12-30

### Lower memory use for keyed shortest paths

- Use an indexed source lookup for eligible `shortestPath` queries with two labeled string IDs in a single graph table. Read visible neighbors on demand and stop when breadth-first search finds the unique destination.
- Preserve the scan for historical snapshots, transaction overlays, finite work budgets and graphs with multiple owners. Retry against the pinned snapshot if a concurrent commit invalidates a point read.
- Add snapshot parity and allocation regression tests. In six paired one-hop Libra Code runs on 1,084,401 vertices, median peak RSS fell from 4,254 MiB to 128 MiB and median wall time fell from 4.56 s to 145 ms. The returned path was identical in every run.

## 1.6.83 - 2026-12-30

### Compact record storage

- Store eligible fresh metadata inserts in immutable segments backed by `github.com/xDarkicex/memory`. Resolve ordinals directly and promote individual rows to mutable storage on update or delete.
- Reuse transaction and packed-row buffers, stream primary B-tree inserts from a compact directory, and keep large homogeneous change-feed blocks in native arenas. Preserve WAL and snapshot encoding.
- Add regressions for concurrent snapshots, hash-table growth, rollback, indexed updates, change-feed pagination, history and reopen. In a [synthetic 1,066,981-row benchmark](docs/benchmarks/checkpoint-allocations.md#compact-record-storage-in-v1683), median Go heap traffic fell from 1.43 GB to 39.9 MB and peak working set fell from 955 MB to 638 MB.

## 1.6.82 - 2026-12-30

### Lower heap usage for bulk ingestion and graph checkpoints

- Pack eligible batches of at least 1,024 fresh metadata rows into off-heap arenas. WAL writes, snapshots and direct text indexes consume the encoded rows without constructing a map for each record.
- Reuse B-tree split buffers and WAL descriptors. Packed batches checkpoint at the 256 MiB WAL threshold, avoiding repeated snapshot copies while retaining WAL sync. Small records can require more replay after a crash.
- Use segmented checkpoint writes and arena-backed graph columns. Large bulk loads can publish the compacted file directly at close.
- In the [native IR benchmark](docs/benchmarks/checkpoint-allocations.md), symbol-phase allocations fell from 44.89 million to 4.48 million. The full index took 28.67 seconds versus 55.47 seconds for the saved control. Host throughput varied between runs.
- Added regression coverage for packed row encoding, rollback, WAL recovery, graph ordering and B-tree cursor replacement.

## 1.6.81 - 2026-12-30

### Faster staging for native graph edge batches

- Normalize JSON properties concurrently with endpoint resolution for batches of at least 1,024 edges with a property column. Validation preserves input order, reports the first invalid row and stages the whole batch atomically.
- Reuse consecutive source lookups and skip snapshot reads when an epoch mutation determines endpoint visibility. Large unqualified batches with one graph table use a smaller ID cache.
- Encode small property objects directly from parsed JSON, reuse property storage across rows and transfer large batches into empty transaction logs. Existing property envelopes, WAL records and graph pages remain compatible.
- Added the 4,096-edge `BenchmarkGraphPropertyBatch` staging benchmark and regression tests for canonical bytes, error ordering, rollback and bidirectional Cypher traversal after reopen.

## 1.6.80 - 2026-12-30

### Transaction-bound prepared handles

- Call `SQLSession.Prepare` in Go or `session.prepare` in Python and TypeScript. Execute against the same epoch with fresh parameters, session settings and read-your-own-writes visibility.
- Reuse private plans for eligible reads and fully parameterized `INSERT ... VALUES` statements. Missing bindings fail before execution. Other supported statements use normal SQL planning.
- Invalidate handles on commit, full rollback, failed commit or session close. Savepoint rollback preserves handles. Added session-scoped C ABI calls, lifecycle and concurrency regressions, and a 32-row staging benchmark.

## 1.6.79 - 2026-12-30

### Repeatable SQL sampling

- Use `ORDER BY RANDOM(42)` or a bound integer seed to reproduce a sample across executions, prepared statements, compaction and database reopen. Sorting depends on the seed and stable row IDs.
- Plain limited scans retain at most `LIMIT + OFFSET` qualifying candidates. `EXPLAIN ANALYZE` reports `repeatable_sample` for the native seeded scan. Existing `RANDOM()` sampling keeps its reservoir algorithm.
- Added regression coverage for pagination, concurrent parameter rebinding, filters, historical and staged reads, PostgreSQL parameter types and the TypeScript SDK.

## 1.6.78 - 2026-12-30

### Native SQL highlighting and snippets

- Use `HIGHLIGHT` for full text, `SNIPPET` for a dense passage and `MATCH_OFFSETS` for Unicode code point ranges. Bind queries, passage lengths and custom markers as SQL parameters.
- Match positive Boolean clauses, prefixes, phrases and proximity expressions with the native BM25 tokenizer. Standalone projections recognize identifier components. BM25 and hybrid RRF queries use the index tokenizer.
- Return offsets as JSON arrays through the C ABI and PostgreSQL wire protocol. No changes to the single-file format.

## 1.6.77 - 2026-12-30

### Streaming SDK cursors and cancellation

- Fetch a single SELECT in batches with Go `QueryCursor`, Python `db.cursor` or TypeScript `db.cursor`. Eligible live scans resume by ordinal and release storage locks between batches. Sorts and other blocking queries buffer the native result once.
- Cancel reads with Go contexts, cursor cancellation or a TypeScript `AbortSignal`. The C ABI now exposes open, fetch, cancel and close operations and drains outstanding readers when closing their database.

## 1.6.76 - 2026-12-30

### Optional indexed hybrid retrieval

- Wrap `VECTOR_DISTANCE` in `INDEXED(signal, candidates)` inside a two-signal BM25 RRF query to opt into approximate retrieval. The engine merges the top hits from each index, checks filters and reranks both signals on the surviving rows.
- `EXPLAIN ANALYZE` reports the actual mode, requested candidate limit, vector index hits and union size. Unwrapped queries and historical reads retain exact ranking.

## 1.6.75 - 2026-12-30

### Positional BM25, phrases and proximity

- Store delta-encoded positions per indexed column. Rebuild older frequency-only images from rows and preserve existing BM25 declarations, tokenization and weights.
- Match adjacent words with `"token cache"`, ordered gaps with `"token cache"~2`, or either order with `token NEAR/2 cache`. Combine these with Boolean operators and weighted RRF. Quoted multiword queries now match phrases. Use explicit OR for alternatives.
- Test repeated tokens, Unicode, field boundaries, weighted scores, historical and staged reads, prepared parameters, checkpoint recovery and client bindings. Compare positional matches with exhaustive scans. See [phrases and proximity](docs/queries/sql.md#phrases-and-proximity) for scoring and compatibility.

## 1.6.74 - 2026-12-30

### Composite, covering and partial indexes

- Plan selective live queries using equality and IN on consecutive leading keys with an optional final range. Cover filters, projections and sort keys from the in-memory index when possible.
- Persist INCLUDE columns and partial WHERE conditions using equality to a literal, IS NULL or IS NOT NULL. Recheck eligibility after parameter binding. Report index_key_columns, covering_index and partial_index in EXPLAIN ANALYZE.
- Compare results against scans and exercise concurrent prepared reads, updates, deletion, reopen, historical visibility, PostgreSQL and TypeScript. Run `go test ./libravdb -run '^$' -bench '^BenchmarkSQLCompound$' -benchmem` for the 10,000-row warm lookup comparison. See [SQL index planning](docs/queries/sql.md#composite-covering-and-partial-indexes) for cold build costs and compatibility.

## 1.6.73 - 2026-12-30

### Weighted reciprocal rank fusion

- Accept positive literal and bound weights in RRF. Apply each multiplier to its reciprocal rank in the live hybrid, exhaustive and mixed query paths.
- Compare paginated live results with exhaustive epoch rankings across prepared weight changes. Test uniform score scaling and reject invalid weights.

## 1.6.72 - 2026-12-30

### Boolean BM25 search

- Combine terms and prefixes with AND, OR, NOT and parentheses. Keep whitespace alternatives and support symbolic operators. Exclusions filter without adding rank and duplicate terms score once.
- Exercise precedence, Unicode tokenization, malformed input, negation, nested groups and SQL bindings. Existing BM25 indexes need no rebuild.

## 1.6.71 - 2026-12-30

### Trigram and fuzzy search

- Add TRIGRAM_SIMILARITY, FUZZY_MATCH and LEVENSHTEIN. Selective positive similarity thresholds use TRIGRAM(column) indexes with exact rechecks and a scan fallback.
- Compare numeric SQL scores without six-decimal formatting. Cover misspellings, Unicode, NULL, duplicate candidates, updates, zero thresholds and integer comparisons.

## 1.6.70 - 2026-12-30

### Expression indexes

- Create non-unique indexes on LOWER, UPPER or TRIM of one text column. Live equality queries reuse derived keys and recheck the full filter. EXPLAIN ANALYZE reports the index and build work.
- Cover Unicode lookups, writes, deletion, reopen and DROP INDEX. Accept both C spellings of long long in SDK checks and allow zero elapsed clock ticks in Windows timing assertions.

## 1.6.69 - 2026-12-30

### Secondary-index-aware SQL planning

- Use [single-column secondary indexes](docs/queries/sql.md#secondary-index-planning) for selective equality, `IN`, range and `BETWEEN` predicates on live reads and filtered aggregates. Intersect eligible AND conditions, union fully covered OR branches and recheck the full predicate. Keep scans for dense filters and preserve transaction and snapshot visibility.
- Read persisted text postings directly where possible. Build other comparison keys on demand and refresh them from recent writes. Report the selected indexes and cold build work separately in `EXPLAIN ANALYZE`.
- Compare indexed results with scans and test prepared parameters, schema changes, reopen, concurrent reads, PostgreSQL clients and TypeScript. Use direct metadata lookups with a case-insensitive fallback for scans and candidate checks.
- Run `go test ./libravdb -run '^$' -bench '^BenchmarkSQLSecondary$' -benchmem -benchtime=300ms -count=6`. On an Apple M2 with 10,000 rows, six-run warm medians versus v1.6.68 fell from 1.436 ms to 2.37 µs for indexed equality, 1.809 ms to 4.86 µs for IN and 1.408 ms to 8.12 µs for a nine-row range. A dense ordered filter fell from 1.859 ms to 1.495 ms. Index selection added four allocations (128 bytes) for that scan.

## 1.6.68 - 2026-12-30

### General SQL EXPLAIN ANALYZE

- Extend [`EXPLAIN ANALYZE`](docs/queries/sql.md#explain-analyze) to read-only SQL through native and PostgreSQL wire clients. Run the statement once and return a JSONB report with the execution strategy, instrumented rows examined, rows returned, index probes, plan reuse and elapsed time. Keep the graph report fields and reject multi-statement input.
- Report BM25 posting visits and exact reciprocal rank fusion work, including per-signal candidates, vector distances, ranking time and the optimized fusion window buffer size.
- Add regression tests for prepared and concurrent execution, snapshots, epoch reads, graph compatibility, PostgreSQL clients and TypeScript. Share request-local execution state and immutable projection bindings to reduce allocations on ordinary reads.
- Measure reporting overhead with `go test ./libravdb -run '^$' -bench '^BenchmarkSQLExplain$' -benchmem -benchtime=350ms -count=5`. On an Apple M2, five-run medians for ordinary and analyzed reads were 2.72 and 4.33 µs for primary-key lookup, 1.42 and 1.44 ms for an ordered scan, and 4.67 and 5.22 ms for BM25 plus vector fusion over 10,000 rows.

## 1.6.67 - 2026-12-30

### SQL ordering and pagination

- Fix [`LIMIT 0` and compound `ORDER BY`](docs/queries/sql.md#projection-aliases-ordering-and-pagination). Literal and bound zero limits now return an empty page, including when a prepared statement reuses a previous positive limit. Ordinary table reads preserve the selected columns without scanning rows.
- Compare each sort key in its own direction before applying offsets and limits. Cover aliases, hidden keys, joins, nested queries, historical reads, global set-operation pages and vector-distance ties. Compound distance ordering evaluates eligible rows before truncation, which can cost more than a single-key nearest-neighbor search.
- Add 36 differential comparisons against SQLite, portable Go regressions and a TypeScript prepared-statement test. SQLite comparisons run when the `sqlite3` CLI is available.
- Keep a bounded heap for eligible ordered scans. On an Apple M2, ten alternating runs of `BenchmarkSQLOrderLimit` over 10,000 rows gave median single-key top-10 times of 14.63 ms in 1.6.66 and 1.86 ms in 1.6.67. Compound top-10 took 16.04 ms and 2.21 ms respectively. The previous release ignored secondary keys. The corrected zero-limit query took 0.95 µs.

## 1.6.66 - 2026-12-30

### Random sampling

- Add [random sampling](docs/queries/sql.md#random-sampling) with `ORDER BY RANDOM() LIMIT $k` and scalar `RANDOM()` values in `[0, 1)`. Plain single-table reads sample without replacement in one pass and shuffle the retained rows. Prepared executions draw fresh samples.
- Reject invalid bound limits and offsets in scalar queries. Cover uniform selection, filtering, distinct values, pagination, historical reads, staged writes, concurrent execution and TypeScript bindings in regression tests.
- Sampling 10 of 10,000 rows took 0.52 ms and allocated 12.6 kB per query, compared with 27.06 ms and 153.9 MB for fetching both projected columns for all rows and shuffling in Go. Reproduce the five-run medians on an Apple M2 with `go test ./libravdb -run '^$' -bench '^BenchmarkRandomSample$' -benchmem -benchtime=300ms -count=5`.

## 1.6.65 - 2026-12-30

### Native prepared statements

- Add [Go prepared statements](docs/api/go.md#prepared-statements), C `DatabasePrepare`, `DatabaseExecutePrepared` and `DatabaseFinalize`, and TypeScript `db.prepare(sql)`, `stmt.execute(params)` and `stmt.finalize()`. Rebind on every execution and replan after schema changes. Each handle can retain one eligible read plan outside the shared 256-entry cache.
- Skip catalog qualifier rewriting for SQL without a dot. Ordinary point, file and filtered lookups took 10–22% less time than v1.6.64 on an Apple M2.
- With 512 rotating SQL strings, prepared lookups took 2.58 µs versus 4.04 µs for ordinary calls in this release. At 193 strings both were about 2.2 µs. These are medians of five warm Go runs, excluding preparation. Run `go test ./libravdb -run '^$' -bench '^Benchmark(NativeStatement|StatementWorkingSet)$' -benchmem -count=5` or `npm run bench` in `sdk/typescript` for the SDK comparison.
- Cover concurrent execution, cache eviction, schema and snapshot changes, peer writes, hybrid ranking, errors and closed handles in regression tests.

## 1.6.64 - 2026-12-30

### Exact BM25 and vector retrieval

- Optimize [reciprocal rank fusion](docs/queries/vector.md#exact-bm25-and-vector-fusion) for live single-table queries with BM25 and one vector signal. Rank both signals in one storage view, retain every eligible text match and reconstruct exact vector ranks from counts. Copy only the winning rows.
- Apply disjunctions and full-text filters before ranking in the general single-table RRF path. Preserve the exhaustive path for joins, transaction overlays, historical reads and additional signals.
- Add regression tests for exact scores, ties, pagination, updates, concurrent reads and a winner outside both individual top tens. Reduce standalone BM25 allocations and skip predicate evaluation on unfiltered searches.
- Run `go test ./libravdb -run '^$' -bench '^BenchmarkHybridRRF$' -benchmem` to reproduce the 10,000-row, 128-dimensional benchmark. Across five top-ten workloads on an Apple M2, median latency fell 43–71% and allocated bytes per query fell 91–99.9% compared with v1.6.63.

## 1.6.63 - 2026-12-30

### Shared relational scalar evaluator

- Use [scalar expressions](docs/queries/sql.md#predicates-and-scalar-expressions) in projections, filters, join conditions, `HAVING`, sort keys, update assignments and delete predicates. Combine `CASE`, arithmetic, `COALESCE` and `NULLIF` with Unicode text functions and `ABS`, `ROUND`, `FLOOR` and `CEIL`.
- Evaluate eligible constant calls such as `LOWER($query)` once per statement. Recheck the full predicate after an exact ID lookup. Support multiple sort keys and expressions on columns omitted from the result.
- Check assignments against the original rows before staging writes. Cover NULL logic, rollback, historical reads, bound parameters, PostgreSQL result types and TypeScript execution with regression tests.
- Run `go test ./libravdb -run '^$' -bench '^BenchmarkRelationalScalar' -benchmem` to measure point queries, scans, projections, ordering and updates that match no rows.

## 1.6.62 - 2026-12-30

### Persistent BM25 search

- Create a [weighted BM25 index](docs/queries/sql.md#persistent-bm25-search) on text columns with `CREATE INDEX … USING BM25`. The optional identifier tokenizer indexes whole names and their case, acronym, digit and underscore components.
- Use `bm25('symbols', $q) AS score` for ranked matches, prefix alternatives, SQL filters and pagination. Combine BM25 and vector distance with `RRF`.
- Maintain postings on writes and WAL replay. Store checksummed index data in the database file and rebuild missing or invalid images. Historical and transactional queries score the rows visible to the reader.
- Add Go and TypeScript regressions and search and bulk-load benchmarks. On an Apple M2, the 1,000-row load and close benchmark took 61.3 ms without an index and 74.1 ms with the four-column index maintained during writes. Upgrade all writers before creating BM25 indexes.

## 1.6.61 - 2026-12-30

### TypeScript SDK and native bindings

- Bind all 46 C exports. Use `openSQLSession()` for manual epoch control or `transaction(fn)` for synchronous callbacks with automatic cleanup. SQL failures expose the native code and SQLSTATE through `SQLError`.
- Stage uniform rows with `upsertRows`, one source's edges with `addOutgoingEdges` or packed UTF-8 columns with `addGraphEdges`. Use `total` for SQL affected-row counts.
- Correct nested filter serialization, add range and array predicates, accept bigint versions and check native database close status.
- Align the npm package with the engine version. Run `npm test` in `sdk/typescript` to rebuild the native library and check ABI coverage. Run `npm run bench` to measure SQL lookups, committed upserts and graph staging.

## 1.6.60 - 2026-12-30

### SQL predicate safety and visibility across handles

- Reject unsupported relational filter and sort expressions during planning. Previously, an UPDATE or DELETE with a supported condition and an unsupported function joined by AND could modify every row matching the supported condition.
- Refresh committed row changes before live SQL queries on other handles to the same store in this process, including cached plans. Unchanged reads skip filesystem checks. Pinned epochs retain their original view.
- Add regression tests for compound filters, joins, indexed lookups, scans, concurrent readers and snapshots. No storage migration is required.

## 1.6.59 - 2026-12-29

### Integer properties in Cypher MATCH

- Restore declared INTEGER and BIGINT vertex properties from decimal text on private graph table bindings, including records written by earlier versions. Column types follow the table that owns each vertex.
- Use numeric literals or integer parameters for integer filters. Quoted numbers are strings. Text columns and vertex IDs retain their string values, and nulls stay null.
- Preserve exact signed 64-bit comparisons without rewriting the database. Regression tests cover range checks, nulls, integer precision and cross-table traversal.

## 1.6.58 - 2026-12-27

### Ordered Cypher MATCH queries

- Standalone MATCH queries can sort by qualified properties omitted from RETURN when the projection has no DISTINCT or aggregates. For example, `ORDER BY rh.id, row.id, cell.id, ch.id LIMIT 15` keeps the four IDs out of the result unless explicitly requested.
- Indexed fixed-length paths can visit starting IDs and first-hop IDs in order, finishing tied groups before stopping at SKIP plus LIMIT. Small windows over text keys can use a top-K heap. Unordered MATCH keeps its existing traversal behavior.
- Across 100 warm Python SDK runs on the NEC fixture, median three-hop lookup times with hidden sort keys were 5.24 ms for page 0740 (15 rows) and 3.26 ms for page 0164 (10 rows). Both ordered results matched a full sort with the IDs projected.

## 1.6.57 - 2026-12-27

### Faster indexed Cypher MATCH queries

- Use secondary indexes for text equality predicates on eligible fixed-length paths within a single graph table. A predicate on an intermediate or final vertex can narrow the starting nodes. The executor rechecks the full predicate and preserves duplicate matches.
- For eligible unfiltered chains, find starting nodes from the first edge type. Stop traversal once a simple unordered projection satisfies LIMIT. Use ORDER BY when the choice of returned rows matters.
- On the NEC fixture, warm Python three-hop cell lookups took about 4.6 ms for page 0740 and 3.0 ms for page 0164. Full results matched the reference scan, including repeated headers. The Go benchmark accepts a fixture path through `LIBRAVDB_NEC_STORE`.

## 1.6.56 - 2026-12-27

### Streaming snapshots and recovery

**Upgrade every reader and writer before crossing 4 GiB.** Keep a pre-upgrade backup for rollback. Publishing a snapshot of 4 GiB or larger upgrades the file header to version 6. Older binaries cannot open that version.

- Recover existing snapshots between 2 and 4 GiB that earlier readers rejected, including stores where both metapages reference large snapshots.
- Stream large checkpoints, compactions and backups through a temporary file. Use 64-bit snapshot lengths and verify CRC32C before publication. Allow space for the temporary image alongside the output.
- Preserve earlier checkpoints on failed snapshot appends and replay WAL across large snapshots. Separate WAL and index chunk limits remain unchanged.

See [large snapshots and upgrades](docs/architecture/storage.md#large-snapshots-and-upgrades).

## 1.6.55 - 2026-12-22

### Cold graph queries and checkpoint serialization

- Start eligible one-hop graph queries from a known endpoint, including reverse-direction lookups. Check string predicates before decoding nested metadata while retaining the original predicate evaluation and first-access page checksum validation.
- Reuse bulk WAL payload sizes and page-directory layout during checkpoint creation to avoid repeated index encoding.
- In 30 cold one-shot PCF command runs per graph query, medians were 76.49 ms for `PCF_HAS_ENTITY`, 69.47 ms for `CONTAINS` and 63.37 ms for `COLUMN_HEADER_OF`. All 90 graph command runs were below 100 ms. The unindexed `SPASA` text lookup median was 80.76 ms, with two runs above 100 ms.
- On the matching 34,709-item invoice suite, create, ingestion and close took a median 2.139 s, compared with 2.164 s on v1.6.53 and 2.205 s on v1.6.54. Median close was 115.70 ms, and the file was 61.18 MiB.

## 1.6.54 - 2026-12-22

### Writable single-file recovery ([#54](https://github.com/xDarkicex/libravdb/pull/54))

**Upgrade all readers before writers and keep a pre-upgrade backup.** New checkpoints can use snapshot codec v10 and file headers through v5. Older binaries may reject upgraded databases. Existing databases remain readable by the new engine.

- Restore primary B-trees, secondary postings and graph adjacency from checkpoints. Eligible writable databases load record and index pages on demand and check their integrity on first access.
- Resolve historical point reads by ID and commit time without replaying the entire retained history on indexed files. General scans and uncovered history can still require full recovery.
- Spread WAL packing across commits and reclaim obsolete checkpoint pages while preserving retained versions. Default unlimited retention still grows with history. Atomic replacement uses a temporary sibling on supported clone filesystems.
- Improve JOIN MATCH filtering and destination lookup while respecting transaction-local changes.

In fresh-process PCF runs with 1.5 GiB of input per workload, median open was 6.99 ms for mixed writes and 5.57 ms for overwrites. Two of 18,432 opens exceeded 100 ms. Neither workload required a full rewrite. See [storage and retention details](docs/architecture/overview.md#single-file-retention-and-wal-compaction).

## 1.6.53 - 2026-12-18

### Vector storage and batch writes ([#53](https://github.com/xDarkicex/libravdb/pull/53))

- Reduce memory use by sharing repeated string labels and packing consecutive writes in the change feed. Reads still return independent vectors and metadata. The WAL and snapshot formats are unchanged.
- Filter scalar equality matches before copying payloads and reduce allocations during point reads and search.
- Validate queued batches against the current schema and keep it stable through persistence. A concurrent `ALTER TABLE` can no longer leave a batch using stale validation rules.
- Upgrade `github.com/xDarkicex/memory` to v1.4.1, including the IDMap slot reuse fix.

### Performance

The table shows median eight-reader `Get` throughput and p99 latency within each host. Windows and macOS used v1.6.52 as the baseline. The Windows and Linux measurements predate the final batch schema fix. The Apple M2 measurements include it.

| Host | Index and rows | Baseline → candidate (million reads/s) | Change | p99 (µs) |
| --- | --- | ---: | ---: | ---: |
| Windows amd64, EPYC 9V45 | HNSW 10k | 2.94 → 3.18 | +8.4% | 4.50 → 4.25 |
| Windows amd64, EPYC 9V45 | Flat 100k | 1.97 → 2.45 | +24.7% | 6.40 → 4.65 |
| macOS arm64, Apple M2 | HNSW 10k | 4.99 → 5.92 | +18.7% | 3.00 → 2.67 |
| macOS arm64, Apple M2 | Flat 10k | 4.71 → 5.71 | +21.1% | 3.96 → 2.58 |
| macOS arm64, Apple M2 | Flat 100k | 2.61 → 4.01 | +53.6% | 4.96 → 2.90 |

- **Windows** — Flat 100k live heap after ingest fell from 61.03 to 19.80 MiB. Flat 10k concurrent read p99 rose from 4.75 to 5.40 µs, and eight-reader HNSW top-10 search throughput fell 2.3%.
- **Linux amd64, Core i3-10110U** — In six pairs against a reconstruction of the earlier optimized storage layout, HNSW reads rose from 2.22M to 2.32M/s (+4.6%). Flat 100k reads fell from 1.94M to 1.83M/s (−5.6%). This comparison uses a different baseline from the table.
- **Apple Silicon** — Ingest throughput rose 4.9% for HNSW 10k and 30.1% for flat 100k. The M2 runs used Go 1.25.7 and `GOMAXPROCS=4`, with 12 rounds for HNSW and six per flat workload. The adapted fixture stopped after concurrent reads and omitted RSS and page-fault counters.

See the [Windows and Linux report](https://github.com/xDarkicex/libravdb/blob/v1.6.53/benchmark/memory_label_reads.md) and [Apple M2 measurements](https://github.com/xDarkicex/libravdb/blob/v1.6.53/benchmark/memory_m2.csv). The M2 CSV identifies v1.6.52 as `master`, the pre-fix build as `pr` and the merged source as `fixed`.

## 1.6.52 - 2026-12-18

### Opt-in metrics ([#51](https://github.com/xDarkicex/libravdb/pull/51))

- Operation metrics now default to off. Use `WithMetrics(true)` and
  `db.Metrics()` for per-database counters and cumulative durations.
  The embedded library no longer imports the Prometheus client.

### Development dependencies ([#52](https://github.com/xDarkicex/libravdb/pull/52))

- Moved Avo into a separate Go module. Regenerate SIMD assembly and stubs
  with the existing `go generate ./internal/util/simd` command.
- Moved pgx and GORM compatibility tests into `compat/postgres`. Run
  `go -C compat/postgres test ./...` alongside the root test suite.

## 1.6.51 - 2026-12-17

### Temporal queries

- Restrict `VERSIONS OF` reads to the requested record when `WHERE id = $id` or `WHERE id = @id` binds a string. This avoids enumerating and sorting unrelated record IDs during history lookup and exact verification.
- Keep the full SQL filter in place. Regression tests cover repeated bindings, quoted IDs, missing records and predicates that cannot safely narrow the read.

## 1.6.50 - 2026-12-17

### Large catalog recovery ([#50](https://github.com/xDarkicex/libravdb/pull/50))

- Preserve column names across catalog rebuilds when 16-bit name offsets wrap beyond 64 KiB. The reader checks candidate names against the stored identifier hash.
- Recover the primary key name `id` when an earlier rebuild copied incorrect bytes but retained the matching hash.

## 1.6.49 - 2026-12-16

### Benchmark reporting ([#48](https://github.com/xDarkicex/libravdb/pull/48))

- Add a single-client benchmark harness for Windows, Linux, and macOS that reports throughput, latency percentiles, and system metrics across 13 workloads.
- Use the Windows performance counter for precise timing and publish [native Windows 11 results](benchmark/windows/runs/20261217T073102Z_windows-amd64_fec77822.md) with 1,000 samples per workload at scale 1,000.

### ARM64 graph predicates ([#49](https://github.com/xDarkicex/libravdb/pull/49))

- Accelerate signed integer comparisons with NEON on ARM64. Apple M2 measurements showed 3.06× faster mask generation with no clear improvement in whole-query latency.
- Update `github.com/xDarkicex/memory` to v1.3.0 for portable spin helpers on RISC-V.

## 1.6.48 - 2026-12-16

### Metadata and checkpoints ([#45](https://github.com/xDarkicex/libravdb/pull/45))

- Reduce allocations during metadata merges and exact comparisons in bulk epoch updates.
- Reuse immutable record history in background checkpoints and bound checkpoint file growth through compaction.
- Update the SQL lexer to v0.1.18.

### Graph queries and durable writes ([#46](https://github.com/xDarkicex/libravdb/pull/46))

- Resolve anchored Cypher reads on demand and stream endpoint DISTINCT and COUNT(*) for eligible bounded traversals.
- Batch numeric filters and endpoint lookups. Use AVX2 predicate masks on supported amd64 CPUs and a scalar fallback elsewhere.
- Track adjacency changes per source and update eligible cached rows incrementally while preserving historical snapshot visibility.
- Pack causal DAG state and add regression coverage for work limits and BIGINT overflow.
- Skip the default batching delay for isolated graph writes while retaining synchronous WAL acknowledgment.
- Append change history in blocks to avoid copying retained rows on the first write after reopening a large database.
- Add mixed read/write benchmarks against FalkorDB and validate graph results with independent trail enumeration.

## 1.6.47 - 2026-12-16

### Epoch upserts and recovery

- Add JSON row upserts for metadata tables with explicit string IDs in Go, CGo and Python. Roll back the active epoch if staging fails.
- Speed up large batches by indexing pending mutations, reusing validated JSON and encoding rows in parallel while preserving WAL order.
- Preserve graph endpoints during WAL recovery by reusing durable record IDs when updating existing records.
- Reduce checkpoint allocations by reusing B-tree page pools and snapshot images. Include record histories in captured backups.

## 1.6.46 - 2026-12-16

### Graph, storage and vector search

- Fix WAL completion notification handling before recycling request slots.
- Preserve traversal paths across minimum hop constraints and reuse graph traversal scratch with segmented off-heap frontiers.
- Batch eligible SQL JOIN MATCH traversals and fix duplicate scratch releases during concurrent queries.
- Add historical distance centrality with harmonic and corrected closeness scores.
- Correct quantized cosine and inner-product routing in HNSW. Add optional rerank budgets and experimental two-bit navigation.
- Add regression tests and benchmarks for traversal, WAL reuse, concurrent joins and vector navigation.

## 1.6.45 - 2026-12-16

### Graph traversal and historical analytics

- Reduce graph traversal allocations with parent-linked path arenas, reusable circular frontiers and shared path rendering. Improve historical adjacency lookup with endpoint indexes and faster version selection.
- Add cached historical degree timelines for centrality, including bounded dense timelines for compact histories and sparse fallback for large or irregular histories.
- Apply inline endpoint properties to named and anonymous Cypher path matches, fixing incorrect shortest-path result filtering.
- Add traversal, history and centrality benchmarks and regression coverage for path parity, endpoint filters, sparse IDs, snapshot boundaries and cache invalidation.

## 1.6.44 - 2026-12-15

### Storage, recovery and platform performance

- Integrate native Windows and Linux storage improvements, including buffered ordinal writes, WAL replay and graph compaction reads, Windows file locking and I/O hints, and Linux mapped growth with a portable fallback.
- Restore validated HNSW checkpoints directly and replay subsequent WAL changes. Rebuild on invalid checkpoints, mismatched IDs or vectors, and checksum failures. Share checkpoint vector storage only when vector bits match.
- Return original stored vectors in search results and wait for shard workers before releasing collection locks.
- Reduce allocations and repeated work in HNSW recovery, vector search, graph traversal, SQL aggregate scans and joins. Add platform benchmarks and recovery, concurrency and durability regression tests.

### Unified SQL, Cypher and vector ranking

- Rank individual graph bindings after applying qualified predicates, preserving multiple paths to the same target. Support vector scores and reciprocal rank fusion in mixed SQL/Cypher queries and CTEs.
- Correct multi-key ordering, null distance placement, projected DISTINCT values and derived-table pagination. Preserve JSON values and distinct path boundaries during deduplication.
- Stream qualified Cypher ID projections and scored joins, use bounded top-K selection where ordering permits, and reuse prepared lexical signals and sort storage. Index eligible mixed equality joins and skip RRF work for LIMIT 0.
- Evaluate cross-alias equality before grouping JOIN MATCH results. Preserve qualified fields in HAVING and return snapshot errors safely when an AS OF LSN is unavailable.
- Preserve UNION branches and evaluate HAVING for ungrouped aggregates, including empty inputs.

### Graph history and temporal analytics

- Add MATCH VERSIONS, CHANGES and INTERVALS queries over retained commits, with timestamp or LSN bounds. Add the WatchGraph polling API for resumable result changes.
- Add temporal paths, causal lineage, compact parent-linked histories and causal DAG summaries. Provide exact temporal reachability, walk counts and hop counts with equal-time batching and overflow checks.
- Support COUNT(DISTINCT column) and reduce eligible temporal counts and groups while preserving path multiplicity and work budgets.
- Add temporal state statistics, impact calculations and immutable temporal vector indexes for nearest neighbors, neighborhoods and clusters.
- Improve historical reads with indexed commit and record lookups, projection-aware payload loading, reusable graph plans and conservative vector pruning. Fix timestamp bounds, null vector signals, integer delta precision and overflow handling.

### Documentation and validation

- Reorganize query, API, configuration and architecture guides. Add cross-model examples and historical causal ranking to the unified query cookbook.
- Expand SQL/Cypher parity, pgwire, snapshot, temporal algebra, ranking and platform regression coverage.

## 1.6.43 - 2026-12-14

### One-way database upgrade

**Back up the database and upgrade all applications sharing it before first open.**
Opening an older v2 file automatically replaces it with a recovered copy using
the `LIBRASOA` signature. Allow space for one temporary database copy in the
same directory. Older binaries cannot reopen the upgraded file. Rollback
requires restoring the backup. Existing scalar graph WAL records remain readable.

### Durable graph ingestion

- Cache adjacency and property page tails for constant-time appends.
- Include graph mutation counts and property bytes in group commit scheduling.
- Pack consecutive graph edge additions into columnar WAL blocks while preserving transaction order and change feed positions.
- Add durable benchmarks and regression coverage for recovery, migration, and rejection of unsupported future formats.

## 1.6.42 - 2026-12-14

### High degree graph adjacency

- Widen per-node adjacency counts to 32 bits so nodes can retain more than 65,535 edges without counter wraparound or overwriting earlier edges.
- Extend graph segment serialization and compaction to preserve wide counts while continuing to read existing segment formats.
- Add regression coverage for reused native edge buffers and edge scratch reset.

## 1.6.41 - 2026-12-14

### Cross-table SQL JOIN MATCH

- Bind a single-hop JOIN MATCH terminal alias to its named graph table schema so projections and predicates can reference target table columns.
- Resolve cross-table JOIN MATCH targets from the target collection, including epoch-visible rows, while validating graph endpoint ownership.
- Keep live target lookups point-based instead of scanning the full target table.

## 1.6.40 - 2026-12-14

### Batched graph and vector ingestion

- Added Python `SQLSession.add_graph_edges()` for ordered, mixed-table edge batches and `add_outgoing_edges()` for fanout from one source. Added packed UTF-8 C input alongside pointer-array columns.
- Added a direct SQL fast path for qualified literal edge batches, with validation and the general parser retained for parameters and other SQL forms.
- Reuse graph transaction and staging buffers across serialized SQL session epochs. Warmed, qualified, property-free native staging measures zero allocations per 128 edges on Apple M2.
- Reduced staged vector insert and upsert allocations with flat vector blocks. Reworked vector batch metadata preparation and shard partitioning.
- Trigger earlier durable WAL flush for large batches under default group-commit settings, with sync-error visibility tests.
- Added allocation, throughput, rollback, C-buffer ownership, recovery, and batch API regression coverage and benchmarks.

## 1.6.39 - 2026-12-13

### Cross-table graph edges and repeatable schema setup

- Added `IF NOT EXISTS` to `CREATE TABLE`, `CREATE GRAPH TABLE`, and `CREATE EDGE TYPE`. Repeated declarations preserve existing schemas and edge directions.
- Added `source_table` and `target_table` to `INSERT INTO GRAPH_EDGES`. Bare endpoint IDs must now be unique across graph tables. Supply both table names when IDs overlap.
- Added table-qualified single-path `MATCH` across SQL graph tables with the default configuration. Queries can project fields from both tables and the edge.
- Added pgwire JSONB type inference for bound edge properties and regression tests for Python dictionaries, JSON strings, epoch rollback, and database reopen.
- Updated tagged SDK builds to rebuild and test native libraries, derive the Python package version from the tag, and test the installed wheel.

## 1.6.38 - 2026-12-13

### SQL and native Cypher parity (Stage 5, opt-in)

- Added correlated EXISTS/COUNT and read-only CALL to SQL and native Cypher, with UNION inside graph blocks; grouped JOIN MATCH and GRAPH_TABLE reuse the native traversal operator.
- Added three-valued logic, scalar/list/map functions, optional null propagation through WITH, sorting, and aggregation, terminal CREATE/REMOVE/map SET, and cross-collection/sharded writes with rollback, conflict, and reopen checks.
- Added the SQL/Cypher parity matrix, shared-snapshot and work-budget execution, grouped plan/EXPLAIN coverage, pgwire parity fixtures, and a CI paired-lexer parity job.
- Bumped the lexer dependency to v0.1.17.

## 1.6.37 - 2026-12-12

### Grouped Cypher MATCH Stage 4 (opt-in)

- Added path-aware values (`nodes`, `relationships`, `length`), list indexing/slicing, comprehensions, maps, and `UNWIND`, including binding unwound nodes into later MATCH.
- Chained OPTIONAL MATCH null bindings survive WITH DISTINCT, filters, sorting, and aggregation.
- Grouped MERGE accepts WITH and optional prefixes and chooses ON CREATE or ON MATCH for the whole pattern. Grouped SET, DELETE, and DETACH DELETE run inside statement savepoints with write-conflict (`40001`) and durability checks.
- Grouped reads span shared graph namespaces, sharded collections, and retained snapshots. EXPLAIN reports clause/path strategies; grouped read plans without parameters are cached; buffers are budget-capped in memory.
- Fixed a copylocks vet failure in sharded temporal reads.
- Added Stage 4 fixtures/tests and benchmarks; Stage 3 compatibility remains.

## 1.6.36 - 2026-12-12

### Grouped Cypher MATCH Stage 3 (opt-in)

- Added named `GraphPath` values, per-path `shortestPath`, quantified relationships, native `OPTIONAL MATCH` null-extension, and WITH aggregation/ordering/pagination before another grouped MATCH.
- Grouped MERGE buffers and budgets its full read prefix before writes and uses a savepoint for rollback inside a caller-owned epoch.
- Added grouped `EXPLAIN`/`EXPLAIN ANALYZE`, bound/ID-first planner ordering, predicate pushdown, and width-charged work budgeting.
- Added 20 Neo4j differential fixtures and Stage 3 tests/benchmarks; Stage 2 remains regression-free.

## 1.6.35 - 2026-12-12

### Grouped Cypher MATCH clause pipeline (opt-in)

- Extended `WithCypherMultiPathMatch(maxWork)` to execute consecutive `MATCH` clauses: bindings carry forward, each clause's `WHERE` sees only aliases bound up to that point, and relationship uniqueness resets at clause boundaries.
- Added grouped `MATCH` after plain `WITH`, including renamed vertex, relationship, and scalar projections.
- The shared work budget spans clauses and returns SQLSTATE `54000` before emitting rows; grouped `MERGE` prefixes remain fail-closed and leave storage unchanged.
- Added Stage 2 fixtures (shared aliases, clause-boundary reuse, per-clause filters, scope errors, empty clauses, chained WITH/pagination), Neo4j-differential checks, and clause-pipeline benchmarks.

## 1.6.34 - 2026-12-10

### Elastic segmented off-heap graph scratch pools and WithGraphConfig

- Replaced fixed 8-slot `bitsetPool` and `frontierPool` instances in `internal/graph` with segmented off-heap `scratchPool` allocators (`internal/graph/scratch_pool.go`) using lock-free active-segment fast paths, lazy exact-divisor slabs, and on-demand off-heap segment growth on `ErrFreelistExhausted`, eliminating concurrency-induced graph read failures while preserving zero-allocation steady-state BFS and keeping HNSW vector slabs untouched.
- Added safe heap-backed fallback (`newHeapBitset` / `newHeapFrontierBuf`) if OS off-heap segment creation fails while the graph is live, while preserving `ErrGraphClosed` guarantees after `Close()` and idempotent segment-owned `PutBitset`/`PutFrontierBuf`.
- Raised default per-segment `BitsetPoolSize` and `FrontierPoolSize` from `8` to `64` (lazily slab-mapped in 8-slot slabs) and exposed `BitsetPoolSegments`, `FrontierPoolSegments`, `BitsetPoolGrows`, `FrontierPoolGrows`, `BitsetFallbacks`, and `FrontierFallbacks` in `GraphStats`.
- Added `WithGraphConfig(GraphConfig) Option` with non-negative validation and plumbed `db.config.Graph` into `defaultGraphForCollection`, `newCollectionFromStorage`, and `newShardedCollectionFromStorage`.
- Narrowed the scratch lease window in `executeGraphJoin` to skip acquisition on empty inputs and release scratch buffers immediately after traversal finishes.
- Added `internal/graph/scratch_pool_test.go` and `libravdb/graph_concurrency_test.go` covering slab sizing, multi-segment concurrent growth/reuse, injected segment-creation fallback, post-close safety, `WithGraphConfig` validation, and high-concurrency `JOIN MATCH` + reopen bursts.

## 1.6.33 - 2026-12-10

### Preserve unprojected ORDER BY columns through sorting

- Fixed `attachRecordMetadata` and `executeVectorProjection` dropping non-projected `ORDER BY` columns before `applyOrderBy`, which caused `ORDER BY` on unprojected columns to degenerate into record-ID order.
- Added symmetric `shouldCarryOrderByColumn` / `stripCarriedOrderByColumn` handling on non-`DISTINCT` explicit-projection queries so sort keys are carried through sorting and stripped from returned metadata immediately afterward, without affecting `SELECT *` or `out.Columns`.
- Updated `orderedRowsLess` via `orderColumnValue` to resolve sort columns case-insensitively and support unprojected `ORDER BY id`.
- Added regression suite `libravdb/order_by_unprojected_test.go` covering `ASC`/`DESC`, `LIMIT`/`OFFSET`, `SELECT *`, aliases, case-insensitive projections, `WHERE`, unprojected `ORDER BY id`, `DISTINCT`, and vector-projection queries.

## 1.6.32 - 2026-12-10

### Durable primary-key & column-constraint preservation across reopen and secondary DDL

- Fixed `executeDDL` (`CREATE TABLE`) snapshotting `plan.DDLPrimaryKeyColumns` before the column loop and appending column-level non-`id` primary keys to the plan slice instead of `primaryKeyColumns`, which caused `WithPrimaryKeyColumns(...)` to be skipped for column-level non-`id` primary keys.
- Enforced case-insensitive `id` detection, `ColFlagNotNull`, `VECTOR` primary-key rejection, and single-primary-key validation uniformly for column-level and table-level `PRIMARY KEY` declarations.
- Hydrated `ColumnConstraints` and `PrimaryKeyColumns` from the durable SQL catalog into `CollectionConfig` in `loadExistingCollections` on database reopen.
- Preserved existing durable catalog column flags in `registerCollectionInCatalog` when secondary DDL (`CREATE INDEX`, `ALTER TABLE ADD COLUMN`) republishes a collection whose config omits per-column constraints.
- Updated `catalog.Builder.AddTable` to replace existing table entries in-place (preserving OID) instead of appending duplicate `TableDef` entries.
- Added reopen + secondary-DDL regression tests covering column-level text PKs, table-level/composite PKs, `SERIAL` PKs, invalid PK declarations, and in-place catalog table replacement.

## 1.6.31 - 2026-12-10

### Classify non-vector SELECT with literal WHERE as relational

- Updated the optimizer (`internal/optimizer/ecqo.go`) to classify non-vector `SELECT` plans with literal `WHERE` filters (such as `WHERE 1 = 1`) as `QueryKindRelational` before projection lowering, while preserving `QueryKindVectorProjection` promotion for projected vector distance expressions.
- Added defensive metadata-only fallback in `executeKNN` and optimizer/SQL regression tests.

## 1.6.20 - 2026-10-25

### Ordered commit catalog recovery and remote commit refresh

- Fixed an issue where recovery appended older WAL commits after newer checkpoint entries, causing the catalog's latest LSN to regress.
- Kept commit catalog entries ordered and unique during live publication and WAL recovery.
- Added `normalizeCommitCatalogLocked` to repair previously misordered catalogs upon loading.
- Recorded remote commits during disk refresh (`refreshFromDiskLocked`).

## 1.6.21 - 2026-12-03

### SQL constraints and Cypher compatibility

- Added table-level composite `UNIQUE` constraints.
- Expanded Cypher parsing and execution for keyword relationship types, parameterized `GRAPH_EDGES` properties, and pipe-OR pattern predicates.
- Updated optimizer and dispatcher handling for these query shapes and added regression coverage.

## 1.6.22 - 2026-12-04

### Temporal graph paths and traversal configuration

- Added `QueryAtLSN` support for temporal graph-path execution against a historical snapshot.
- Added opt-in `GraphTraversalFilter` configuration and `SQLSession.RegisterVertexLabel` for controlling graph traversal and label registration.
- Added temporal path and Graphiti-shaped SQL regression tests.

## 1.6.23 - 2026-12-04

### Epoch transaction deadlock fix

- Fixed a collection read-lock re-entry deadlock during `EpochTx` WAL refresh and index persistence checkpoints, including multi-process writes.
- Added concurrent-write regression coverage.

## 1.6.24 - 2026-12-04

### Index recovery and graph-kind isolation

- Hardened HNSW persistence and restore configuration, and improved recovery when persisted index state is invalid.
- Isolated graph edge kinds across graph runtimes and fixed conjunction handling for SQL `id` predicates.
- Updated optimizer scalar handling and CI/lint configuration; added restore, graph isolation, and SQL regression tests.

## 1.6.25 - 2026-12-04

### Faster SQL plan-cache hits

- Added exact SQL-text cache keys and a pre-parse cache-hit path, avoiding repeated parsing for identical cached statements.
- Added plan-cache regression tests.

## 1.6.26 - 2026-12-05

### Storage, scan, and change-feed hardening

- Hardened single-file compaction replacement safety and metadata validation, including migration fencing and replacement reload checks.
- Added Windows locking, atomic replacement, and upgrade fencing for single-file storage.
- Improved change-feed cold-reopen decoding and snapshot handling, and widened slab offsets for large feeds.
- Reduced SQL scan lock time and allocations, and detached caller and hook metadata to prevent mutation after publication.
- Avoided redundant string-decoding allocations and added filtered scan and concurrent writer benchmarks.

## 1.6.27 - 2026-12-05

### WAL and query error handling fixes

- Fixed ambiguous WAL arena cleanup and corrected vector-score error handling in the optimizer.
- Audited unchecked errors and removed unused code.

## 1.6.28 - 2026-12-05

### Flat index generation compaction

- Compacted flat-index generation chains geometrically and aligned validation metadata, limiting chain growth while preserving validation behavior.

## 1.6.29 - 2026-12-06

### Incremental B-tree epoch commits

- Added a copy-on-write delta index for scalar B-tree epoch commits, reducing the work required to publish updates.
- Hardened B-tree split bounds, deep-tree collapse, cursor guards, and commit/abort locking.
- Preserved wide keys and concurrent epoch index publication; added delta-index tests and benchmarks.

## 1.6.30 - 2026-12-06

### Durable `DROP COLUMN`

- Added SQL `DROP COLUMN` with catalog and WAL persistence so schema changes survive recovery and reopen.
- Preserved catalog changes across concurrent handles and coordinated schema validation with backup locking.
- Added recovery, concurrent-handle, and catalog regression coverage.

## 1.6.19 - 2026-10-25

### Single-file database-level locking and compaction transfer

- Restored the single-file storage contract by removing `.lock` and `.users` sidecar coordination files.
- Implemented database-level locking directly on the database file, with atomic lock transfer across compaction/vacuum replacements via `replaceLocked`.
- Waiters detect inode divergence (`!os.SameFile`) under flock, safely re-opening the replacement file without orphan inode leaks.
- Reconciled live indexes (`Flat`, `HNSW`, `IVFPQ`) with replacement snapshots on remote vacuum/compaction.

## 1.6.18 - 2026-10-25

### Multi-process concurrent writers on single-file storage

- Supported multiple processes concurrently reading and writing to the same `.libravdb` file without record loss or file corruption.
- Synchronized per-collection ordinal space across processes using durable ordinal reservation frames (`recordTypeOrdinalReserve`) in the write-ahead log.
- Enforced goroutine serialization during commit lock acquisition via mutex-guarded depth tracking.
- Switched the commit lock to a dedicated sidecar (`.lock`) file with a stable inode, preventing lock decoupling when compaction replaces the database file.
- Extended the shared users lock to hold an exclusive lock across the entire file replacement and compaction cycle.
- Refreshed file header page 0, active metapage pointers, and epoch numbers when reading from disk.
- Retained uncommitted and pending transaction frames across disk refresh passes.
- Handled store compaction during live reading and returned an error on unexpected file truncation.

## 1.6.17 - 2026-10-24

### Lower-allocation JSON null encoding

- Added direct JSON encoding for the JSON-null sentinel, avoiding a copy of documents to replace sentinel values before serialization.
- Reduced allocations and encoded bytes for large pgwire JSON results, with regression and performance coverage.

## 1.6.16 - 2026-10-24

### Pooled JSON encoding buffers

- Encoded JSON values into pooled scratch buffers, avoiding a fresh result allocation and an extra string conversion for each value.
- Reduced allocations and bytes for large pgwire JSON results.

## 1.6.15 - 2026-10-23

### Epoch snapshot cleanup and conditional updates

- Released an epoch's temporal snapshot pin on commit, preventing committed epochs from blocking history compaction.
- Added `EpochTx.UpdateIfVersion` for conditional updates validated against the transaction's base snapshot.

## 1.6.14 - 2026-10-22

### Concurrent history compaction and snapshot pin safety (Issue #11)

- Fixed a race condition where `CompactHistory` could prune history out from under a
  concurrently-registered snapshot pin (`SnapshotAt` / `SnapshotAtLSN`).
- Ensured `CompactHistory` holds `activeSnapshots.mu` across reading the active pin set,
  computing the retention boundary, and executing the prune in the storage engine.
- Added atomic pin validation against the engine's `OldestRetainedLSN()` under `activeSnapshots.mu`,
  preventing stale pins from registering and permanently disabling future compaction.
- Eliminated self-deadlock in `computeRetentionBoundary` by resolving cutoff timestamps directly
  against the storage engine instead of acquiring a dummy snapshot.
- Fixed a nested `sync.RWMutex.RLock` re-entrancy deadlock in `executeGraphAtLSN` during concurrent
  graph pattern matching and compaction.
- Exported `ErrRetentionExpired` in package `libravdb` and added comprehensive concurrent stress tests
  covering raw temporal snapshots as well as SQL and Cypher queries.

## 1.6.13 - 2026-08-21

### Safe graph reattachment and shutdown

- Prevented graph reattachment from panicking when the previous graph runtime
  has already been closed or its edge indexes are unavailable.
- Added lifecycle-safe graph traversal, mutation, BFS, label snapshots, and
  scratch-buffer cleanup during concurrent shutdown and replacement.
- Added controlled `SetGraphWithError` reporting while preserving the legacy
  `SetGraph` API and live graph topology during replacement.
- Added regression and race coverage for closed, empty, reopened, persisted,
  and concurrently reattached graph runtimes.

## 1.6.12 - 2026-08-21

### WAL replay and catalog relocation recovery

- Fixed repeated legacy chunk-tail relocation when catalog metadata is updated
  more than once, preventing stale page duplication and invalid WAL checksums.
- Published catalog pages before checkpoint metapages so recovery never adopts a
  new snapshot with an older catalog page.
- Added conservative recovery for affected files that validates the authoritative
  snapshot and active WAL before skipping only the duplicated stale prefix.
- Added complete-write checks for chunk, checkpoint, vacuum, backup, and
  compaction file writes.
- Added regression coverage for repeated catalog updates and legacy-page
  clearing.

## 1.6.11 - 2026-08-21

### Resilient incremental index recovery

- If an incremental WAL delta cannot be applied to a derived vector index,
  LibraVDB now discards that index and rebuilds it from the authoritative
  records instead of failing database reopen.
- Subsequent deltas for the affected collection are skipped until the rebuild,
  preventing a partially applied or stale index from becoming visible.
- Added recovery regression coverage for index-delta replay and fallback
  behavior.

## 1.6.10 - 2026-08-20

### Native Graphiti Kuzu edge-save MERGE

- Added native parsing for disconnected Cypher `MATCH` bindings followed by
  `MERGE`, including Graphiti's Kuzu edge-save query shape.
- Resolved MERGE vertices against their owning graph-table collections so
  `Entity`, `RelatesToNode_`, `Episodic`, and other labels can participate in
  one shared graph namespace.
- Enforced endpoint existence for preceding `MATCH` clauses; missing endpoints
  now produce an empty result without creating intermediate records.
- Preserved atomic record and graph mutations, idempotent edge creation, and
  cross-table relationship updates.
- Fixed projected MERGE results such as `RETURN e.uuid` to return the single
  matched binding rather than one row per path vertex.
- Added exact-query regression coverage and verified the Python Graphiti suite
  and external pgwire/pgx, SQLAlchemy, Django, GORM, vector, temporal, and
  native Cypher e2e harness.

The lexer dependency is `github.com/xDarkicex/lexer v0.1.12`.

## 1.6.9 - 2026-08-20

### Graphiti vector MERGE catalog regression

- Fixed catalog rebuilds after multiple `CREATE GRAPH TABLE` statements to
  preserve existing column names and declared vector-column bindings.
- Restored Graphiti-shaped `MERGE ... SET n.name_embedding = $vector` routing
  through the physical vector writer after graph-table bootstrap and reopen.
- Added regression coverage for multi-table bootstrap, edge-kind registration,
  vector round trips, and post-reopen vector MERGE writes.

## 1.6.8 - 2026-08-20

### Unified SQL graph namespace

- Added one database-wide graph namespace for SQL-created `GRAPH TABLE`
  collections, allowing graph nodes and relationships to span collections
  such as `Entity`, `Episodic`, `Community`, `Saga`, and `RelatesToNode_`.
- Persisted graph namespace metadata and restored the shared graph runtime
  across database reopen while preserving explicit Go-side graph isolation.
- Fixed implicit native Cypher `MATCH`, `WITH`, `MERGE`, `DELETE`, shortest-path,
  and pattern-comprehension source resolution when multiple graph tables are
  present.
- Added regression coverage for cross-table traversal, shared graph lifetime,
  reopen behavior, and graph-table owner selection.

## 1.6.7 - 2026-08-20

### Lexer dependency release

- Updated the lexer dependency to the published `v0.1.11` release, which
  contains the parser and AST support required by LibraVDB's native Cypher
  list parameters and related Cypher clauses.
- The repository's local `replace` workflow now resolves against the same
  released lexer source during development.

## 1.6.6 - 2026-08-20

### Native Cypher list parameters

- Added native support for `IN $list_param` and `NOT IN $list_param` in
  Cypher-style `MATCH` predicates and ordinary SQL predicates.
- List-valued parameters are expanded through typed ApexJSON values without
  decoding JSON into generic map/slice trees. Empty lists and SQL NULL
  membership behavior are preserved.
- Scalar parameters used with `IN` now return an explicit
  `IN expects list parameter` error instead of silently producing no rows.
- Preserved literal `IN (...)` lists and subquery membership behavior.
- Added regression coverage for native Cypher, relational SQL, `NOT IN`, empty
  lists, and invalid scalar parameters.

## 1.6.5 - 2026-08-20

### Graphiti MERGE vector writes

- Fixed native Cypher `MERGE ... SET` assignments for declared SQL `VECTOR`
  columns. Named vector columns now use the collection's physical vector
  writer instead of being rejected as generic metadata.
- Preserved scalar and JSONB metadata assignments in mixed MERGE statements,
  including matched-record vector updates.
- Added explicit type and dimension validation for MERGE vector assignments.
- Added regression coverage for Python/Graphiti-shaped vector MERGE writes,
  updates, mixed metadata, and invalid vector values.

## 1.6.4 - 2026-08-20

### Native Cypher and Graphiti compatibility

- Fixed implicit top-level `MATCH` collection resolution when multiple graph
  collections are present. Collections with matching explicitly registered
  vertex labels now take precedence over unlabeled graph-table fallbacks.
- Preserved declared logical vector column names in graph-table catalog and
  Cypher `WITH` evaluation, including vector projections such as
  `array_cosine_similarity(n.name_embedding, [...])`.
- Fixed logical `uuid` key matching and projection for graph-table records
  whose physical record ID stores the declared primary key.
- Added support for bracketed numeric vector literals in native Cypher
  virtual expression evaluation.
- Added regression coverage for graph-table SQL inserts, implicit labeled
  `MATCH`, named-vector projections, multiple graph collections, and reopen
  behavior.
- Verified the complete external pgwire/pgx, Python, SQLAlchemy, Django,
  GORM, vector, temporal, relational, and native Cypher e2e harness.

## 1.6.3 - 2026-08-19

### Native Cypher graph queries

- Documented LibraVDB's native Cypher-style graph surface in
  `docs/cypher-supported.md`, including `MATCH ... RETURN`, graph patterns,
  labels, variable-length traversal, shortest paths, path values, pattern
  comprehensions, `WITH` pipelines, vector similarity, `MERGE`, and graph
  deletion semantics.
- Documented native graph access through the unified SQL engine and its
  PostgreSQL-compatible clients, including pgx, `database/sql`, GORM,
  psycopg, asyncpg, SQLAlchemy, and Django.
- Added reference coverage for graph semijoins, evidence projections,
  temporal `AS OF LSN` reads, and graph `EXPLAIN ANALYZE` output.
- Clarified graph label registration, directed and undirected relationship
  behavior, stable endpoint/edge projections, and the supported Cypher
  compatibility boundaries.

## 1.6.2 - 2026-08-19

### SQL parser and graph join correctness

- Updated the lexer dependency to the published `v0.1.10` release and
  restored support for `optional` as an unquoted SQL column identifier while
  retaining `OPTIONAL MATCH` syntax.
- Fixed chained `JOIN MATCH` execution so terminal vertex labels are applied
  to final-hop rows without incorrectly filtering intermediate path rows.
- Added labeled graph vertices to the chained-join regression fixture and
  retained coverage for both inner and left graph joins.

## 1.6.1 - 2026-08-19

### Native ApexJSON JSONB execution

- Switched `jsonb_set` and `jsonb_insert` mutation execution to ApexJSON's
  native path-aware, copy-on-write primitives. Mutations no longer build
  temporary `map[string]interface{}`/`[]interface{}` JSON trees.
- Reused pooled JSON decoders and retained their off-heap mutation capacity
  across calls, while preserving atomic replacement validation, stale-value
  invalidation, reset, and reopen semantics.
- Reused a traversal-scoped JSON decoder for arbitrary graph-edge property
  predicates and removed per-edge number/string conversion allocations.
- Added permanent native-vs-tree JSONB mutation benchmarks and retained the
  existing native SQL, epoch, pgwire, and JSON regression coverage.

The native JSONB mutation benchmarks on the release candidate measured roughly
`1.0 us/op, 272 B/op, 5 allocs/op` for `jsonb_set` and `1.0 us/op, 288 B/op,
5 allocs/op` for `jsonb_insert`, compared with roughly `2.2 us/op, 1.9 KB/op,
18 allocs/op` and `2.0 us/op, 1.7 KB/op, 16 allocs/op` for the former tree
baselines respectively on an Apple M2. Exact numbers depend on hardware and
Go version.

## 1.5.9 - 2026-08-18

### SQL executor performance

- Replaced duplicated qualified-field maps in internal joined SQL rows with
  immutable alias scopes and scope-aware resolution across predicates, joins,
  aggregates, windows, graph projections, and subqueries.
- Added conservative column pruning for simple relational, indexed, and
  temporal scans while preserving the existing full-row path for wildcard,
  CTE, derived, graph, and ambiguous queries.
- Preserved the public `SearchResults` row contract while reducing the JSON
  expansion benchmark from roughly 35,900 to roughly 19,500 allocations per
  query.

### Native JSON execution

- Replaced LibraVDB's JSON parsing and serialization paths with the native
  `github.com/xDarkicex/apexJSON/v2` engine. JSON/JSONB extraction,
  containment, mutation, graph-edge property parsing, persisted cost-model
  statistics, pgwire results, and CGO SDK envelopes now use the native tape
  and encoder paths.
- JSONB canonicalization still materializes owned Go values at the storage and
  mutation boundary, while extraction and edge-property predicates navigate
  lazy native values without decoding through `map[string]interface{}`.
- Added native `apexjson.Number` compatibility in apexJSON and preserved
  acceptance of existing number-like values so integer, fraction, exponent,
  and large-number semantics are not silently changed.
- Published apexJSON `v2.0.0-alpha.2`; LibraVDB now consumes that public module
  version without a local replace directive, so downstream modules and the
  external compatibility harness resolve the dependency normally.

### Graph SQL

- Added native and pgwire support for common-neighbor graph queries using chained `JOIN MATCH` clauses that converge on the same terminal node.
- The optimized execution path materializes the origin-side terminals once, intersects source-side traversals by shared terminal, applies predicates, and preserves `DISTINCT` and projection semantics.
- Added equivalent epoch-snapshot execution and regression coverage for parameterized native and pgwire queries.
- Added a graph-to-relational semijoin for common-neighbor `JOIN MATCH`
  subqueries inside `WHERE ... IN (...)`. The graph subquery executes once,
  candidate IDs are deduplicated, and the outer relation is probed by ID with
  epoch and exact `AS OF LSN` snapshot propagation.
- Added stable `JOIN MATCH` projections for `source_id`, `target_id`, `edge_type`, and `edge_weight`, including edge-variable aliases such as `r.type` and `r.weight`.
- Added deterministic pgwire type metadata and native, epoch, pgwire, and external end-to-end regression coverage for the stable graph row shape.
- Added the explicit `GRAPH_SEMIJOIN(...)` virtual relation for evidence-aware
  common-neighbor results: `candidate_id`, `evidence_id`, `edge_type`, and
  `shared_count`, with edge-type, expansion, and candidate limits. The
  candidate-only `IN` semijoin remains available for ordinary profile reads.
- Added epoch APIs for record-and-graph mutations by stable record ID,
  including edge replacement that removes stale edges of one relationship
  kind while preserving unrelated kinds in the same atomic commit.

### Durable SQL indexes

- Ordinary `CREATE INDEX` and `CREATE UNIQUE INDEX` declarations now persist
  in the existing collection configuration/WAL path and are restored after
  reopen. `DROP INDEX` removes only SQL-owned declarations and preserves
  native collection metadata indexes.
- Added reopen coverage for catalog metadata, indexed-field routing, and
  equality queries.
- Added native `pg_indexes` catalog introspection, including primary-key,
  named-constraint, and ordinary SQL index definitions. Native SQL accepts
  both `pg_indexes` and `pg_catalog.pg_indexes`; rows are derived from the
  existing durable collection configuration.

### SQL errors

- Added typed native `SQLError` classification for syntax, unsupported
  features, temporal aggregate limitations, missing tables/columns, invalid
  parameters, integrity failures, and storage failures while preserving the
  existing human-readable messages and pgwire SQLSTATE mapping.
- CGO/SDK responses now carry structured `code` and `sqlstate` details without
  breaking clients that still read the legacy error string; the Python SDK
  exposes these as `SQLError` attributes.

### JSONB DML

- Added atomic `UPDATE SET` support for `jsonb_set`/`jsonb_insert` and their
  `json_set`/`json_insert` aliases, including parameterized JSON replacements.
- JSON-aware `WHERE` predicates now use the decoded document evaluator during
  updates, and native, epoch, pgwire, and external end-to-end coverage verifies
  profile-repair mutations through reopen.

### Snapshot LSNs

- Historical relational reads now materialize the full visible snapshot before applying SQL `ORDER BY`, `OFFSET`, and `LIMIT`, preserving query semantics across storage iteration order and reopen.
- Ordinary temporal `JOIN MATCH` queries, graph projections, and temporal `EXPLAIN ANALYZE` probes now execute against the exact requested LSN.
- Exposed the existing exact durable commit LSN through the native SDK bridge,
  pgwire startup metadata, and the `LIBRAVDB_LATEST_COMMIT_LSN()` SQL
  function.
- Added the same `latestCommitLSN`/`latest_commit_lsn` convenience getter to
  every official SDK wrapper, preserving the exact decimal-string ABI for
  runtimes that cannot safely represent all `uint64` values.
- Added native SQL and pgwire regression coverage, including exact LSN
  equality after reopen. The feature reuses `LatestCommitLSN` and
  `SnapshotAtLSN`; it does not introduce a second snapshot-token model.
- The external PostgreSQL compatibility harness passes with the LSN check,
  including native SQL, pgx, GORM, psycopg, asyncpg, SQLAlchemy/Alembic, and
  Django clients.

### SQL plan reuse and metrics

- Added a bounded physical-plan cache for ordinary relational SQL. Entries are
  keyed by normalized SQL text and the immutable catalog generation, so DDL
  catalog publication invalidates plans without serving stale column bindings.
- Added concurrency-safe cumulative SQL statistics through
  `Database.SQLStats`, `Database.ResetSQLStats`, and
  `SELECT LIBRAVDB_SQL_STATS()`, including execution time, rows returned and
  examined, cache hits/misses, graph expansions, and index hits.
- Common scalar `WHERE` parameters are rebound into cached predicate slots, so
  repeated prepared reads reuse the physical plan without carrying stale values
  between executions. More complex parameterized virtual, aggregate, graph,
  and vector shapes still optimize per execution until they have equivalent
  explicit parameter slots.
- The external PostgreSQL compatibility harness verifies the cache and JSONB
  metrics function through native `QueryWithParams` and pgx-backed
  `database/sql`, alongside the existing Python, GORM, graph, and vector
  matrix.

### SQL aggregates

- Added allocation benchmarks covering scalar counts, grouped sums, JSON
  expansion, and JSON membership workloads.
- Unfiltered live `COUNT(*)` now uses the storage-maintained live count, and
  grouped live aggregates stream committed records instead of first building
  a full record slice. Epoch and transaction overlays retain their existing
  merged-record path.
- Virtual projections precompute identifier names and size result maps up
  front; a lone `*` reuses its query-local row map. Multi-column grouped
  aggregates also transfer newly built group keys without a second copy.
- Aggregate result semantics are unchanged; native, pgwire, GORM, Python,
  and Django compatibility coverage continues to pass.

### Batch profile projections

- Parameterized primary-key membership queries such as
  `WHERE id IN ($1, $2, $3)` now execute as one direct B-tree probe per
  requested ID instead of collapsing the list to its first value.
- Missing and duplicate IDs are handled without duplicate result rows, and
  SQL metrics report the individual index probes and rows examined.
- Native Go SQL, pgwire, and the external compatibility harness cover the
  batched projection path.

## [v1.4.0] / Go v1.4.0 — 2026-08-03

34 files changed, 3,731 insertions, 77 deletions. This release adds a SQL execution engine, PostgreSQL wire protocol (pgwire), full DDL grammar with constraint parsing, and catalog persistence.

### SQL Execution Engine (`libravdb/sql.go`)

- Full parse → bind (catalog OID resolution) → optimize (ECQO physical plan) → execute pipeline.
- **Aggregates**: `COUNT(*)`, `COUNT(col)`, `SUM`, `AVG`, `MIN`, `MAX` with `DISTINCT` modifier. Full cursor scan executor in `executeAggregate`.
- **GROUP BY / HAVING**: parser support for `GROUP BY col1, col2` and `HAVING COUNT(*) > N`.
- **Subqueries**: `(SELECT ...)` in expression context via `parseSubquery`.
- **Column aliases**: `SELECT expr AS alias`.
- **ORDER BY / LIMIT**: existing support wired through optimizer to executor.
- **DDL**: `CREATE TABLE`, `DROP TABLE [IF EXISTS]`, `CREATE [UNIQUE] INDEX`, `DROP INDEX [IF EXISTS]`, `ALTER TABLE ADD [COLUMN]` with executor dispatch.
- **JOIN types**: `INNER`, `LEFT`, `RIGHT`, `FULL`, `CROSS` with merge join executor supporting LEFT JOIN semantics (non-matching left rows emitted with null right side).
- **Column constraints**: `NOT NULL`, `PRIMARY KEY`, `UNIQUE`, `DEFAULT`, `CHECK`, `REFERENCES`, `CONSTRAINT name` — parsed via `parseColumnConstraints()`.
- **SQL comments**: `--` line comments and `/* */` block comments, lexed as whitespace.

### pgwire Protocol (`internal/pgwire/` — 12 files, 1,600+ lines)

PostgreSQL v3 wire protocol enabling any PostgreSQL-compatible client (psql, pgx, JDBC, psycopg2, Prisma, GORM, SQLAlchemy) to connect directly.

- **Startup**: SSL negotiation (decline with `'N'`), trust authentication, `ParameterStatus` (server_version, client_encoding, server_encoding), `BackendKeyData`, `ReadyForQuery`.
- **Simple Query**: `'Q'` message → `db.Query()` → `RowDescription` ('T') → `DataRow` ('D') → `CommandComplete` ('C') → `ReadyForQuery` ('Z').
- **Extended Query**: `Parse` ('P') → `Bind` ('B') → `Describe` ('D') → `Execute` ('E') → `Sync` ('S') with named prepared statements and portals. Error responses include SQLSTATE codes and do not close the connection.
- **System functions**: `version()` → `"libraVDB/0.1"`, `current_database()`, `current_schema()`, `pg_typeof()`, `now()`.
- **pg_catalog emulation**: `pg_class`, `pg_attribute`, `pg_type`, `pg_namespace`, `information_schema.tables` — returns correct column metadata for ORM introspection.
- **SQLSTATE error codes**: `errorToSQLState()` maps Go errors to 42601 (syntax), 42P01 (undefined table), 42703 (undefined column), 23505 (unique violation), 0A000 (not supported), 58000 (internal error).
- **Type OID registry**: `catalogTypeToOID()` — TypeInt→23, TypeFloat→701, TypeString→25, TypeVector→1000. `RowDescription` uses actual type OIDs.
- **COPY protocol**: `COPY table FROM STDIN` — `CopyInResponse` → `CopyData`* → `CopyDone` → batch insert → `CommandComplete`.
- **Off-heap arena buffers**: 64KB `xDarkicex/memory` arena per connection. `readMessageArena()` reads directly into arena memory, reset between messages for zero heap allocations in steady state.
- **Connection management**: configurable `MaxConnections` semaphore, graceful shutdown on context cancellation.

### Catalog Auto-Registration (`internal/catalog/builder.go`)

- **Binary catalog builder**: `Builder.AddTable()`, `.AddVectorIndex()`, `.AddGraphLabel()`, `.Build()` — serializes `Header` + `TableDef[]` + `ColumnDef[]` + `VectorIndexDef[]` + `GraphLabelDef[]` into wire-compatible binary. FNV-1a name hashing.
- **Auto-registration**: `CreateCollection()` now registers the collection as a SQL table in the catalog automatically. No manual mock catalog injection needed.
- **Catalog persistence**: `Engine.SetCatalogData()` / `CatalogData()`. Written to storage page 3 (`RootCatalog`) at checkpoint via `checkpointWriteAtLocked`. Read during recovery in `readCatalogPageLocked()`. Survives restarts.
- **Fresh database**: empty catalog built via `NewBuilder().Build()` instead of nil, preventing "catalog not initialized" errors on brand-new databases.

### Storage & Encoding

- **`[]byte` metadata support**: `WriteValue` and `ReadValue` now handle `valueTypeBytes`. `EstimateValueSize` includes byte slice length. Metadata maps with `[]byte` values round-trip through WAL, snapshot, and codec layers.
- **Encoder tests**: 24-value round-trip test covering all types plus 4 `[]byte` variants (empty, ASCII, binary, 4KB large).

### pgwire Bug Fix

- **ErrorResponse + ReadyForQuery**: Simple Query error responses now correctly send `ReadyForQuery` after `ErrorResponse`, preventing clients from blocking indefinitely.

### Dependency Changes

- `github.com/xDarkicex/lexer` — v0.0.0 (local replace) → v0.1.2

## [v1.3.0] / Go v1.3.0 — 2026-07-14

This release focuses on high-throughput off-heap HNSW execution, durable asynchronous indexing, and recovery hardening. The scope below is based on the `v1.2.19..v1.3.0` source diff.

### HNSW Performance and Memory

- Added cross-platform amd64 and arm64 SIMD distance paths, including Avo-generated assembly, batched distance kernels, prefetch support, and architecture-specific implementations.
- Reworked HNSW search and construction scratch around off-heap, zero-allocation hot paths with SoA candidate storage, batched admission, tighter beam behavior, and level-zero quality tuning.
- Added semantic Nomic 768-dimensional benchmark coverage with graph-ready throughput, recall, and p50/p99 search-latency measurements.
- Added shared epoch reclamation and bounded off-heap retire queues for nodes, links, and raw vectors, enabling safe concurrent delete, reinsert, and vector-slot reuse without retaining stale pointers.
- Hardened provider-backed vector ownership, rollback cleanup, and the off-heap ordinal/ID registry.

### Durable Async Indexing and WAL

- Added bounded asynchronous HNSW indexing with a lock-free off-heap MPMC queue, durable/apply LSN tracking, lag metrics, bounded admission, and batched graph application.
- Moved WAL completion/request descriptors off heap and reduced per-entry and batch descriptor allocations.
- Added precise persisted index-applied frontiers and incremental index-delta replay from the persisted recovery frontier.
- Hardened durable file publication, checkpoint recovery from live complete copies, and storage migration/replay error paths.

### Quantization and Indexing

- Added and documented scalar/FSQ quantization modes and their compatibility/error handling.
- Improved Flat, HNSW, and IVF-PQ integration, filtering, persistence, and quantized search support.

### API, Testing, and CI

- Added bounded database iteration and expanded durable collection/range APIs used by asynchronous indexing.
- Added coverage for HNSW quality and throughput, WAL durability, recovery, reclamation, SIMD parity, vector ownership, and concurrent operations.
- Updated cross-platform CI and lint coverage for the new SIMD paths.
- Removed obsolete competitive-features planning artifacts.

### Reference Benchmarks

On the 50k-vector, 768-dimensional Nomic semantic fixture, the documented reference runs reached 2,946–3,408 graph-ready inserts/s with M=16 and four workers, while M=36 reached 1,000 recall serially at 628 inserts/s. Durable async indexing sustained approximately 4,000–4,400 durable acknowledgements/s and 3,330–3,610 graph-ready inserts/s; large 256-entry WAL batches reached approximately 49k vectors/s. These figures are workload- and hardware-specific and are included as regression baselines, not universal guarantees.

## [v2.1.3] / Go v1.2.13 — 2026-06-30

### Collection API

- **`EnsureCollection` made non-destructive** — Dimension mismatch now returns `CollectionDimensionMismatchError` instead of silently dropping and recreating the collection. Use `EnsureCollectionRecreateOnDimensionMismatch` for the explicit opt-in destructive path. Thanks [@jason-allen-oneal](https://github.com/jason-allen-oneal).

### Bug Fixes

- **WAL replay: deleted collection re-creation** — `applyCreateCollection` now allows re-creating a previously deleted collection on replay by checking `!collection.Deleted`.

## [v2.1.2] / Go v1.2.12 — 2026-06-17

### Graph API & Hooks

- **Expanded `InsertHook` signature** — The `InsertHook` callback now receives a `metadata map[string]interface{}` parameter alongside the vector, enabling hooks to dynamically access node attributes (like `parent_id`) during graph edge construction.

### Documentation

- **Insert Hook Example** — Added a practical code snippet to the `README.md` Graph Layer section demonstrating how to use `RegisterInsertHook` to automatically map metadata properties into graph edges on vector insertion.


## [v2.1.1] / Go v1.2.1 — 2026-06-13

11 files changed, 251 insertions, 74 deletions across 3 commits.

### Graph API

- **Complete `Graph` interface** — `BeginTxn`, `AddEdge`, `RemoveEdge`, `DropNodeEdges`, `Neighbors`, `Degree`, `InboundNeighbors`, `InboundDegree`, `NeighborsAny`, `ForEachEdge`, `BFS`, `GetBitset`/`PutBitset`, `GetFrontierBuf`/`PutFrontierBuf`, `Stats`, `Close` all exposed publicly.
- **Public type aliases** — `Edge`, `KindSet`, `Bitset`, `FrontierBuf`, `VisitAction`, `GraphStats`, `Txn` re-exported from `internal/graph` so consumers don't import internal packages.
- **`GraphConfig`** — direct struct (not pointer alias) for configuring memory budget at construction.
- **`WithGraph` Option** — Added `WithGraph(g Graph) CollectionOption` to attach a graph during collection creation.
- **`SetGraph` Method** — Added `SetGraph(g Graph)` to `*Collection` to attach a graph to an existing collection on startup.

### Documentation

- **v2.1.0 changelog** — comprehensive entry covering all 8 phases of the graph layer.
- **README refresh** — repositioned as hybrid vector-graph database with updated architecture diagram, graph layer feature section, API usage example, and project structure.

### Housekeeping

- **Removed `release.yml`** — Deleted the unnecessary GitHub Actions release workflow for binary generation, relying solely on Go native module tagging.
- **README Badges** — Updated the `README.md` to remove the redundant `Build Status` badge, hardcoded a `Coverage` badge, and added a passing `Security Scan` (`govulncheck`) badge.
- **gofmt pass** — whitespace and import ordering cleanup across `internal/storage`, `internal/util`, `internal/storage/wal`.

## [v2.1.0] / Go v1.2.0 — 2026-06-13

71 files changed, 5,135 insertions, 231 deletions across 8 commits.

### Graph Layer (`internal/graph/`)

New subsystem providing directed, typed edge relationships between vectors with zero heap allocations on the hot path.

- **Edge primitive** — 16-byte fixed struct (`Target uint64`, `Weight float32`, `Stamp uint32`/`Kind uint8` packed). Allocated from `ShardedFreeList` (SlotSize=80, 3 edges per slot, 64 shards). Kind encoded in Stamp[31:24], 24-bit timestamp in Stamp[23:0] for MVCC.
- **EdgeTable pages** — 4KB pages with inline-first-8 layout. First 8 edges stored directly in the header; overflow chaining activates for hub nodes (>8 edges). Per-page MVCC generation counter with per-page mutex for writes.
- **KindSet** — 256-bit bitset (`[4]uint64`) providing branch-free edge kind filtering in ~1 CPU cycle.
- **Operations** — `AddEdge`, `RemoveEdge`, `DropNodeEdges`, `Neighbors`, `NeighborsAny` (kind-filtered), `Degree` — all O(1). Lock-free reads via Hyaline SMR, writes via per-page mutex with 64-way sharding.
- **BFS traversal** — `BFS(start, maxDepth, visit, bitset, frontier)` with caller-managed off-heap buffers. Visited-node dedup via Bitset, bounded depth enforcement, early termination on callback return. Target: ~30 CPU cycles per edge.
- **Reverse index** — symmetric edge storage (forward A→B, reverse B→A) enabling O(degree) node deletion without full graph scan.
- **Forward/reverse atomicity** — compensating rollback guarantees index symmetry on partial failures.

### Durability

- **WAL integration** — 4 new operation codes: `OpEdgeAdd` (0x40), `OpEdgeRemove` (0x41), `OpNodeEdgeDrop` (0x42), `OpTxnCommit` (0x4F). Fixed-width binary records with CRC32 checksums, exact-width deserialization, and atomic transaction commit/abort semantics.
- **Transaction atomicity** — corrupted transactions marked and skipped entirely during replay. `lastFlushedGen` guarded against regression.
- **Checkpoint coordinator** — background goroutine polling vector and edge subsystem generation counters every 100ms. Advances checkpoint when both confirm flush.
- **Segment persistence** — `FlushToSegment`/`LoadFromSegment` with zero-copy mmap I/O via `memory.MmapFileReadOnly`. 32-byte binary header (version, node/edge count, CRC32) with embedded manifest pointers. Directory fsync after atomic rename for crash durability. SGMT 4-byte magic footer.
- **Segment compaction** — `CompactSegment` performs CRC re-validation, opportunistic V1→V2 layout migration, defragmentation, and recomputes counts from consumed data. Self-verifying: asserts full payload consumption.
- **KindManifest** — `DBManifest` with `MinReaderVersion` enforcement and `KindManifest` map (uint8→string). Embedded in segment between header and edge records — no sidecar files, no split-brain hazard.

### Public API (`libravdb/`)

- **Graph interface** — `AddEdge`, `RemoveEdge`, `DropNodeEdges`, `Neighbors`, `NeighborsAny`, `Degree`, `InboundNeighbors`, `InboundDegree`, `ForEachEdge`, `BFS`, `GetBitset`/`PutBitset`, `GetFrontierBuf`/`PutFrontierBuf`, `Stats`.
- **GraphConfig** — configurable memory budget (Edge slots, page slots, Bitset/Frontier pool sizes, Arena pages).
- **Insert hooks** — `InsertHook`/`DeleteHook` callbacks (max 4 each) fired before WAL append. Receive `GraphTx` interface exposing `AddEdge`/`RemoveEdge`. Nil hook rejection, error propagation aborts transaction.
- **Graph-filtered search** — `QueryBuilder.WithGraphFilter(GraphFilter)` propagates bitset to all index types. `GraphFilter` interface with single `Test(uint64) bool` method.
- **Edge, KindSet, Bitset** types exported alongside Graph interface.

### Index Integration

- All three index types (Flat, HNSW, IVF-PQ) accept `GraphFilter` in their `Search` signatures.
- **Flat**: filter check on loop index `i` — no struct change, no serialization impact.
- **HNSW**: filter check via `candidate.Ordinal` during traversal — filtered nodes traversed but excluded from results.
- **IVF-PQ**: filter check via `entry.Ordinal` — early skip before distance computation.

### Concurrency & Resilience

- **Exponential backoff with jitter** — write-path retry on per-page mutex contention, randomized jitter prevents thundering-herd wakeups.
- **Memory exhaustion** — `runtime.GC()` + retry before giving up on pool allocation failures.
- **WAL replay resilience** — corrupted records skipped with warnings, not panics.
- **Checkpoint coordinator idempotency** — `sync.Once`-guarded Start/Stop.
- **BFS depth enforcement** — depth guard before visit callback, no enqueue at maxDepth.
- **ForEachEdge global early-stop** — returning false from callback terminates full iteration.
- **FrontierBuf overflow detection** — `Push` returns bool, BFS checks result, never silently drops reachable nodes.
- **DropNodeEdges error propagation** — cleanup loop errors returned, not discarded.

### Testing

- **18 gopter property tests** (100 iterations each) covering all correctness properties: KindSet filtering, inline-first-8 layout, overflow activation, generation monotonicity, Neighbors completeness, Degree consistency, NeighborsAny filtering, BFS reachability, BFS early termination, forward/reverse symmetry, DropNodeEdges completeness, WAL CRC32 integrity, transaction atomicity, replay state reconstruction, replay reverse index reconstruction, metric counter correctness.
- **Stress tests**: hub nodes with 100K+ edges, concurrent readers/writers on shared pages, memory exhaustion.
- **Fuzz tests**: WAL record deserialization with random byte inputs, CRC32 corruption detection.
- **Benchmarks**: EdgeTable page reads, BFS inner loop, AddEdge, Neighbors, Filter bitset check.
- **CI**: GitHub Actions workflow targeting linux/amd64 + darwin/arm64 on PRs to main.

### Dependency Changes

- `github.com/xDarkicex/memory` — v1.0.2 → v1.0.3 (adds `MmapFileReadOnly`, `Munmap` for zero-copy segment I/O)

## [v2.0.0] / Go v1.1.0 — 2026-06-12

151 files changed, 7,763 insertions, 3,897 deletions across 59 commits.

### Breaking Changes

- **`libravdb.New` renamed to `libravdb.Open`** — all callers must update. The new name reflects that `Open` may create or open an existing database file.
- **Context propagation** — `Stats(ctx)`, `GetMemoryUsage(ctx)`, and `TriggerGC(ctx)` now require `context.Context`.
- **Binary format v2** — all index magic numbers changed (HNSW `0x484E5357` → `"LIBRAHNS"`, Flat → `"LIBRAFLT"`, IVFPQ → `"LIBRAIVF"`), WAL encoding switched from JSON to binary, codec version bumped to 2, Creator field embedded in file header (`"libravdb/2.0.0 xDarkicex"`). v1 `.libravdb` files are not directly readable by v2.

### Migration (v1 → v2)

- **Auto-migration on `Open()`** — v1 files are detected by `formatVersion == 1`, transparently migrated to v2 format, and the original is backed up as `.v1.bak`. No daemon code changes needed beyond the `New`→`Open` rename.
- **`Migrate(ctx, path)` API** — standalone migration for preflight or batch scripting. Crash-safe three-step atomic rename (migrating → staged → backup → path) with startup recovery for interrupted migrations.
- **`ErrV1FormatMigrationRequired`** sentinel for programmatic detection.

### New APIs

- **`Vacuum(ctx)`** — reclaim disk space without blocking concurrent operations. Three-phase WAL fast-forward design holds locks for ~1ms (snapshot) + ~5ms (catch-up + rename).
- **`Backup(ctx, destPath)`** — point-in-time snapshot to a new path under brief lock.
- **`Drop(ctx)`** — completely destroy the database file and close the engine.
- **SystemHealthMonitor** — wired into the Database lifecycle with circuit breaker, health checks, and Prometheus metrics.

### Performance

- **Off-heap vector storage** via `github.com/xDarkicex/memory` ShardedFreeList: Flat index vectors, HNSW node links, arena-backed search/insert/deserialization scratch buffers. Eliminates GC pressure on the hot path.
- **HNSW**: precomputed D×D distance matrices, bulk-read vectors (single `io.ReadFull` vs `binary.Read` per float32), arena-backed `readNodes` deserialization.
- **IVFPQ**: matmul-style cluster assignment with centroid norm precomputation, bounded max-heap for probe cluster selection (replaces full sort), `PrepareQuery` for concurrent query caching, arena-backed search path.
- **Flat**: scratchPool arena for search path, cached metadata size on insert to avoid O(N) `MemoryUsage` scans.
- **Algorithmic fixes**: k-means++ running-min, dot-product argmin in cluster assignment, O(N²) → O(N) delete fallback, bubble sort → `sort.Slice` in multiple hot paths.

### Concurrency

- **Shard mutation locks** — `updateSharded`, `upsertSharded`, and sharded `Delete` now use `Lock()` instead of `RLock()` to prevent concurrent mutation races.
- **Write admission gate** — bounded per-collection write concurrency with context-aware queueing.
- **Lock contention** — `sync.RWMutex` with lock mutation IDs for parallel shard inserts, mutex released before CPU-bound search computation in IVFPQ.
- **Goroutine lifecycle** — `goleak` integration, `errgroup` supervision, buffered error channels, context cancellation through flush and streaming paths.

### Bug Fixes

- Arena-backed string cloning in HNSW persistence (dangling pointer into recycled arena).
- Off-heap SFL for node link arrays in readNodes.
- `arena.Reset()` per-node to prevent exhaustion on large files.
- Vector deallocation on Flat delete, insertLocked, and BatchInsert.
- Nil guard for IVFPQ `CompressedVectors` with lazy initialization.
- `MaxVectorSize` cap before `make()` in binary decoder.
- `clear()` on arena-backed slices after reset in IVFPQ BatchInsert.
- `WriteByte` returns `error` for `io.ByteWriter` compliance.
- HNSW size==1 delete SFL link slot leak.
- Flat search result cloning to prevent caller mutation of internal state.
- Deep clone metadata maps to prevent nested reference corruption.
- Bounds and nil guards on `h.nodes[neighbor.ID]` in HNSW connection functions.
- `NaN` returned from `CosineDistance` for zero vectors.
- Path traversal rejection in `MemoryMapManager.CreateMapping`.
- `atomic.Bool` for closed/adaptiveMode flags.
- ArenaSlice error propagation in IVFPQ merge and batch chunk processing.

### Binary Format Details

| Component | v1 (old) | v2 (new) |
|---|---|---|
| File header | 72 bytes, checksum at 72:76 | 96 bytes with 24-byte Creator, checksum at 96:100 |
| HNSW magic | `0x484E5357` (uint32) | `"LIBRAHNS"` (8 bytes) |
| Flat encoding | JSON | `"LIBRAFLT"` binary with `FlatFormatVersion=1` |
| IVFPQ encoding | JSON | `"LIBRAIVF"` binary with `ivfpqFormatVersion=2` |
| WAL frames | JSON | Binary tagged-value encoding (codec v2) |
| Snapshot | JSON | Binary tagged-value encoding (codec v2) |
| `SFLMetadataOverhead` | implicit 48 (magic number) | `SFLMetadataOverhead` constant in `hnsw/format.go` |

### Removed

- `internal/storage/lsm/` — removed in favor of singlefile engine.
- `internal/storage/segments/` — removed alongside LSM.

### Dependency Changes

- `github.com/xDarkicex/memory` — v1.0.0 → v1.0.2
- `go.uber.org/goleak` v1.3.0 — promoted from indirect to direct
- `github.com/xDarkicex/slabby` — removed from direct dependencies
