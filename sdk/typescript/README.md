# LibraVDB TypeScript SDK

The Node.js SDK uses Koffi to call the LibraVDB C ABI. Cursor fetches are asynchronous. Other calls are synchronous. It covers the database, collection, SQL session and batch operations exported by `sdk/cgo`. The native library and TypeScript bindings must come from the same release.

## Build and test from source

From `sdk/typescript`, use Node.js 22 or later, Go from the repository's `go.mod` and a C compiler.

```sh
npm ci
npm test
npm run bench
```

`npm test` builds the host library in `ext/`, compiles TypeScript and runs the native integration tests against temporary databases. To build without testing, run `npm run build:native` followed by `npm run build`. A local `npm pack` includes the binaries currently in `ext/`.

Use [SQL cursors](../../docs/queries/cursors.md#typescript) to read batches with `for await` and cancel with `AbortSignal`.

## SQL and transactions

```ts
import { LibraVDB, SQLError } from 'libravdb-ts';

const db = new LibraVDB('./docs.libravdb');
try {
    db.query('CREATE TABLE IF NOT EXISTS docs (id TEXT PRIMARY KEY, name TEXT)');
    const count = db.transaction(tx => {
        tx.upsertRows('docs', [
            { id: 'a', name: 'Parser' },
            { id: 'b', name: 'Binder' },
        ]);
        return tx.query('UPDATE docs SET name=$name WHERE id=$id',
            { id: 'a', name: 'SQL parser' }).total;
    });
    console.log(count, db.latestCommitLSN());
    console.log(db.queryWithParams('SELECT * FROM docs WHERE id=$id', { id: 'a' }).results);
} catch (err) {
    if (err instanceof SQLError) console.error(err.code, err.sqlState, err.message);
    throw err;
} finally {
    db.close();
}
```

`transaction` opens a dedicated session and begins an epoch. Use the supplied session for every operation in the callback. A successful synchronous return commits and passes the value back. Throwing or returning a promise closes the session and rolls back the active epoch. Let native errors propagate. Calls on `db` run separately.

For manual control, open `const session = db.openSQLSession()`. Call `session.begin()`, then `session.query(sql, params)` or a batch writer. Finish with `commit()` or `rollback()` and always call `close()` in a finally block. Closing a session discards any open epoch. Closing the database invalidates its sessions.

`total` reports affected rows for ordinary DML. `latestCommitLSN()` returns a bigint. Query parameters use JSON, so numeric inputs must fit JavaScript's precision. Conditional vector updates and deletes accept a bigint for the full uint64 version range.

## Prepared statements

Call `prepare` once and send fresh named parameters on each execution.
`db.prepare` creates a database handle. Inside a transaction, use `session.prepare`.

```ts
const lookup = db.prepare('SELECT id FROM docs WHERE id = $id');
try {
    for (const id of ['a', 'b']) {
        console.log(lookup.execute({ id }).results);
    }
} finally {
    lookup.finalize();
}
```

The first execution plans the query. Eligible reads keep a private plan
across shared cache evictions. Writes and complex queries still use normal
execution. Finalize each handle to release native memory. Closing the
database also releases outstanding handles.

```ts
db.transaction(session => {
    const put = session.prepare('INSERT INTO docs (id,title) VALUES ($id,$title)');
    try {
        for (const id of ['a', 'b']) put.execute({ id, title: 'Document ' + id });
    } finally {
        put.finalize();
    }
});
```

Session handles see staged changes and expire at commit, full rollback or
session close. Simple parameterized VALUES inserts can reuse a private plan.
Keep the callback synchronous.

## Batch writers

All three writers require an active epoch. `upsertRows` accepts uniform objects for metadata tables with an explicit string `id` primary key. Use `null` for SQL NULL. On conflict only supplied fields change.

```ts
// The graph tables, edge type and endpoint rows must already exist.
db.transaction(tx => {
    tx.addOutgoingEdges('authors', 'alice', 'WROTE', 'docs', ['a', 'b']);
    tx.addGraphEdges(
        ['authors', 'authors'], ['bob', 'carol'], ['WROTE', 'WROTE'],
        ['docs', 'docs'], ['a', 'b'], [{ line: 17 }, null],
    );
});
```

`addGraphEdges` accepts equal-length columns of source tables, source IDs, edge kinds, target tables and target IDs. The optional properties column accepts objects, JSON object strings or null. The SDK packs each column into a UTF-8 buffer for a single native call. Identifiers cannot contain NUL.

## Vector collections and filters

```ts
import { Filter } from 'libravdb-ts';

const docs = db.createCollection('vectors', 3);
docs.insertBatch(['a', 'b'], [[1, 0, 0], [0, 1, 0]], [
    { active: true, tags: ['sql'], rank: 1 },
    { active: false, tags: ['graph'], rank: 3 },
]);
const filter = Filter.and(Filter.eq('active', true), Filter.between('rank', 1, 2));
console.log(docs.search([1, 0, 0], 10, filter));
```

Use `containsAny`, `containsAll` or `exactMatch` for array fields. `contains` checks for one array element. `in` matches a scalar against several possible values. Logical filters compose with `and`, `or` and `not`.

## Benchmark

`npm run bench` reports medians for 11 samples of 256 items after two warmups. It compares database and session lookups, ordinary and prepared reads across 193 and 512 SQL strings, then individual SQL upserts and one batch upsert with the same commit boundary. Graph measurements include staging and rollback so repeated samples start with no edges. They exclude durable commit time.
