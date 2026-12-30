# Streaming SDK cursors and cancellation

Use a cursor to process one SELECT in batches of 1 to 65,536 rows. Python
and TypeScript default to 256. The first fetch starts execution. Each
batch has the usual SQL result shape and its own row count in `total`.
A fetch can report a binding or execution error even after open succeeds.

## Go

```go
cur, err := db.QueryCursor(ctx, "SELECT id,title FROM articles WHERE kind=$k",
    libravdb.QueryParams{"k": "doc"}, 256)
if err != nil { return err }
defer cur.Close()
for {
    page, err := cur.Next()
    if errors.Is(err, io.EOF) { break }
    if err != nil { return err }
    for _, row := range page.Results {
        fmt.Println(row.ID)
    }
}
```

Cancel the parent context, set a deadline or call `cur.Cancel()` from
another goroutine. An interrupted fetch discards the partial batch.
After completion, error or close, subsequent calls return `io.EOF`.

## Python

```python
with db.cursor("SELECT id,title FROM articles WHERE kind=$k",
               {"k": "doc"}, batch_size=256) as pages:
    for page in pages:
        for row in page["results"]:
            print(row["id"])
```

Use the context manager to close on early exit. Another thread can call
`pages.cancel()`. Cancellation raises `SQLError` on an active or subsequent fetch.

## TypeScript

```ts
const pages = db.cursor('SELECT id,title FROM articles WHERE kind=$k',
                        { k: 'doc' }, 256, AbortSignal.timeout(5000));
for await (const page of pages) {
    for (const row of page.results ?? []) console.log(row.id);
}
```

Fetches run off the JavaScript thread. Breaking the loop closes the cursor.
For manual consumption, await `pages.fetch()` until it returns `null` and
call `pages.close()` in a finally block. Use `pages.cancel()` or abort the
signal to interrupt work. Only one outstanding fetch is supported.

## Execution and memory

Simple unordered live scans with ordinary column projections and supported
scalar filters on an unsharded single-file collection advance by storage
ordinal. They keep one batch of matching rows, skip OFFSET once and stop at
LIMIT. They release read locks between calls. The first fetch fixes the upper
ordinal bound. Updates and deletes before a later fetch can be visible.
Use an explicit historical query when a stable view is required.

Queries such as ORDER BY, DISTINCT, aggregations, joins and historical reads
can materialize the full result in Go. The cursor executes them once and
transfers only the requested batch across the native boundary. Cancellation
is cooperative and can wait for the current operation to check its context.
Choose a smaller batch for large rows. The bound counts rows, not bytes.
Use a single SELECT without CTEs, nested SELECTs or set operations.

## C ABI

`DatabaseOpenCursor(dbID, sql, paramsJSON, batchSize)` returns JSON with
`cursor_id`. Fetch with `DatabaseCursorNext(id)` until `total` is zero.
Check the SQL error envelope on open and fetch and release each returned
string with `FreeString`. Call `DatabaseCancelCursor(id)` to interrupt a read.
Always call `DatabaseCloseCursor(id)`, including after errors. Closing the
database releases its remaining handles.
