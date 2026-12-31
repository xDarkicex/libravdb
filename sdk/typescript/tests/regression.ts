import { sqlResponse, SQLResult } from '../src/session';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, readdirSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test, TestContext } from 'node:test';
import { Filter, LibraVDB, SQLError } from '../src';
import { _lib } from '../src/core';

function fixture(t: TestContext) {
    const dir = mkdtempSync(join(tmpdir(), 'libravdb-ts-'));
    const file = join(dir, 'test.db');
    const db = new LibraVDB(file);
    t.after(() => {
        db.close();
        rmSync(dir, { force: true, recursive: true });
    });
    return { db, file };
}

test('every cgo export is present in the header and native binding', () => {
    const dir = join(__dirname, '../../cgo');
    const names = readdirSync(dir).filter(f => f.endsWith('.go')).flatMap(f =>
        [...readFileSync(join(dir, f), 'utf8').matchAll(/^\/\/export (\w+)/gm)].map(m => m[1]));
    const header = readFileSync(join(__dirname, '../ext/libravdb.h'), 'utf8');
    const declared = [...header.matchAll(/^extern (?:char\*|int|void|long long(?: int)?) (\w+)\(/gm)].map(m => m[1]);
    assert.deepEqual(Object.keys(_lib).sort(), names.sort());
    assert.deepEqual(declared.sort(), names);
});

test('sessions isolate staged rows, report DML totals and close safely', t => {
    const { db, file } = fixture(t);
    db.query('CREATE TABLE docs (id TEXT PRIMARY KEY, name TEXT)');
    const s = db.openSQLSession();
    assert.throws(() => s.upsertRows('docs', [{ id: 'a' }]), /active epoch/);
    s.begin();
    s.upsertRows('docs', [{ id: 'a', name: 'λ' }, { id: 'b', name: null }]);
    assert.equal(s.queryWithParams('SELECT * FROM docs WHERE id=$id', { id: 'a' }).results?.[0].metadata?.name, 'λ');
    assert.equal(db.query('SELECT * FROM docs').total, 0);
    s.commit();
    const before = db.latestCommitLSN();
    assert.equal(typeof before, 'bigint');
    assert.equal(s.query("UPDATE docs SET name='new' WHERE id=$id", { id: 'a' }).total, 1);
    assert.equal(s.query("DELETE FROM docs WHERE id='missing'").total, 0);
    assert.ok(db.latestCommitLSN() > before);
    s.begin();
    s.query("DELETE FROM docs WHERE id='b'");
    s.rollback();
    s.begin();
    s.upsertRows('docs', [{ id: 'tmp', name: 'discard' }]);
    s.close();
    s.close();
    assert.throws(() => s.query('SELECT * FROM docs'), /closed/);
    const pending = db.openSQLSession();
    pending.begin();
    pending.upsertRows('docs', [{ id: 'tmp', name: 'discard' }]);
    db.close();
    pending.close();
    assert.throws(() => pending.commit(), /closed/);
    const reopened = new LibraVDB(file);
    try {
        assert.equal(reopened.query('SELECT * FROM docs').total, 2);
    } finally { reopened.close(); }
});

test('transaction callback commits only on synchronous success and preserves structured errors', t => {
    const { db } = fixture(t);
    db.query('CREATE TABLE docs (id TEXT PRIMARY KEY, name TEXT)');
    assert.throws(() => db.transaction(s => s.upsertRows('docs', [{ id: 'bad', name: NaN }])), /finite/);
    assert.throws(() => db.transaction(s => s.upsertRows('docs', [{ id: 'bad', name: undefined }])), /NULL/);
    assert.equal(db.transaction(s => {
        s.upsertRows('docs', [{ id: 'a', name: 'ok' }]);
        return 42;
    }), 42);
    assert.throws(() => db.transaction(s => {
        s.upsertRows('docs', [{ id: 'b', name: 'discard' }]);
        throw new Error('callback failure');
    }), /callback failure/);
    assert.throws(() => db.transaction(async s => {
        s.upsertRows('docs', [{ id: 'c', name: 'discard' }]);
    }), /synchronous/);
    assert.throws(() => db.transaction(s => {
        s.upsertRows('docs', [{ id: 'd', name: 'discard' }]);
        s.query("DELETE FROM docs WHERE id='a' AND unsupported_scalar(name)=$needle", { needle: 'missing' });
    }), (e: unknown) => e instanceof SQLError && e.code === 'sql.unsupported_feature' && e.sqlState === '0A000');
    assert.throws(() => db.query('SELECT * FROM docs\0 ignored'), /NUL/);
    assert.equal(db.queryWithParams("SELECT upper(name) AS label FROM docs WHERE lower(name)=lower($name)", {name:'OK'}).results?.[0].metadata?.label, 'OK');
    assert.equal(db.query('SELECT * FROM docs').total, 1);
});

test('columnar and outgoing graph batches preserve UTF-8, properties and rollback', t => {
    const { db } = fixture(t);
    db.query('CREATE GRAPH TABLE people (id TEXT PRIMARY KEY)');
    db.query('CREATE GRAPH TABLE items (id TEXT PRIMARY KEY)');
    db.query('CREATE EDGE TYPE OWNS');
    db.query("INSERT INTO people (id) VALUES ('α'),('β')");
    db.query("INSERT INTO items (id) VALUES ('a'),('b'),('c'),('d')");
    const read = 'MATCH (x:people)-[e:OWNS]->(y:items) RETURN y.id AS dst, e.note AS note';
    assert.throws(() => db.transaction(s => {
        s.addOutgoingEdges('people', 'α', 'OWNS', 'items', ['a']);
        s.addGraphEdges(['people'], ['α'], ['OWNS'], ['items'], ['absent']);
    }), SQLError);
    assert.equal(db.query(read).total, 0);
    db.transaction(s => {
        assert.throws(() => s.addGraphEdges(['people'], ['α'], [], ['items'], ['a']), /length/);
        assert.throws(() => s.addGraphEdges(['people'], ['a\0b'], ['OWNS'], ['items'], ['a']), /NUL/);
        s.addGraphEdges(['people','people','people'], ['α','β','β'], ['OWNS','OWNS','OWNS'],
            ['items','items','items'], ['a','b','c'], [{note:'🚀'}, null, '{"note":"third"}']);
        s.addOutgoingEdges('people', 'α', 'OWNS', 'items', ['d']);
    });
    const rows = db.query(read);
    assert.equal(rows.total, 4);
    assert.deepEqual(Object.fromEntries(rows.results!.map(r => [r.metadata!.dst, r.metadata!.note])),
        { a:'🚀', b:null, c:'third', d:null });
});

test('native vector filters use nested AST and collection operators', t => {
    const { db } = fixture(t);
    const c = db.createCollection('docs', 2);
    c.insertBatch(['a','b','c'], [[1,0],[0,1],[1,1]], [
        {tags:['x','y'], n:1}, {tags:['x'], n:2}, {tags:['y'], n:3},
    ]);
    const ids = (f: Filter) => c.search([1,0], 3, f).map(r => r.id).sort();
    assert.deepEqual(ids(Filter.gte('n',2).and(Filter.lte('n',2))), ['b']);
    assert.deepEqual(ids(Filter.in('n',[1,3]).and(Filter.neq('n',3))), ['a']);
    assert.deepEqual(ids(Filter.between('n',1,2)), ['a','b']);
    assert.deepEqual(ids(Filter.contains('tags','x')), ['a','b']);
    assert.deepEqual(ids(Filter.containsAll('tags',['x','y'])), ['a']);
    assert.deepEqual(ids(Filter.exactMatch('tags',['y'])), ['c']);
    assert.deepEqual(ids(Filter.containsAny('tags',['absent'])), []);
});

test('collection handles, conditional writes, memory and maintenance bindings', t => {
    const { db, file } = fixture(t);
    db.ping();
    db.setMemoryLimit(256n * 1024n * 1024n);
    const c = db.createCollection('docs', 2);
    assert.deepEqual(db.listCollections(), ['docs']);
    c.setMemoryLimit(128n * 1024n * 1024n);
    c.insert('a', [1,0]);
    const reader = db.getCollection('docs', 2);
    assert.equal(reader.count(), 1);
    assert.throws(() => c.delete('a\0wrong'), /NUL/);
    assert.throws(() => c.deleteIfVersion('a', -1n), RangeError);
    assert.throws(() => c.deleteIfVersion('a', Number.MAX_SAFE_INTEGER + 1), RangeError);
    c.updateIfVersion('a', [0,1], 1n, { changed: true });
    assert.throws(() => c.deleteIfVersion('a', 1n), /failed/);
    assert.equal(reader.get('a').metadata.changed, true);
    c.deleteIfVersion('a', 2n);
    c.upsert('b', [0,1]);
    c.saveIndex(file + '.idx');
    c.loadIndex(file + '.idx');
    try {
        c.enableMemoryMapping(file + '.map');
    } catch (e) {
        assert.match(String(e), /does not support memory mapping/);
    }
    c.disableMemoryMapping();
    assert.ok(c.stats());
    assert.ok(c.memoryUsage());
    c.triggerGC();
    assert.ok(db.stats());
    assert.ok(db.memoryUsage());
    db.triggerGC();
    db.optimizeCollection('docs');
    db.backup(file + '.backup');
    c.delete('b');
    assert.equal(reader.count(), 0);
    db.deleteCollection('docs');
    assert.deepEqual(db.listCollections(), []);
});

test('weighted BM25 ranks identifier matches through bound SQL', t => {
    const { db } = fixture(t);
    db.query('CREATE TABLE symbols (id TEXT PRIMARY KEY, name TEXT, doc TEXT)');
    db.query("CREATE INDEX names ON symbols USING BM25 (name, doc) WITH (tokenizer='identifier', weights='[20,1]')");
    db.transaction(s => s.upsertRows('symbols', [
        { id: 'a', name: 'Other', doc: 'auth' },
        { id: 'b', name: 'HTTPAuthService', doc: 'other' },
    ]));
    const rows = db.queryWithParams(
        "SELECT id, bm25('names', $q) AS rank FROM symbols ORDER BY rank DESC",
        { q: '"auth"*' },
    ).results;
    assert.deepEqual(rows?.map(row => row.id), ['b', 'a']);
    assert.ok(Number(rows?.[0].metadata?.rank) > Number(rows?.[1].metadata?.rank));
});

test('prepared statements rebind, recover from errors and release native handles', t => {
    const { db } = fixture(t);
    db.query('CREATE TABLE docs (id TEXT PRIMARY KEY, name TEXT)');
    assert.throws(() => db.prepare('SELECT * FROM ('), SQLError);
    assert.throws(() => db.prepare('SELECT id FROM docs\0'), TypeError);
    const insert = db.prepare('INSERT INTO docs (id,name) VALUES ($id,$name)');
    for (const id of ['a','b']) insert.execute({ id, name: 'λ' + id });
    insert.finalize();
    insert.finalize();
    assert.throws(() => insert.execute(), /closed/);
    const lookup = db.prepare('SELECT id,name FROM docs WHERE id=$id');
    assert.equal(lookup.execute({ id: 'a' }).results?.[0].metadata?.name, 'λa');
    assert.throws(() => lookup.execute(), SQLError);
    assert.equal(lookup.execute({ id: 'b' }).results?.[0].metadata?.name, 'λb');
    db.close();
    assert.throws(() => lookup.execute({ id: 'a' }), /closed/);
    lookup.finalize();
});

test('C ABI rejects stale statement IDs after finalize and database close', t => {
    const { db } = fixture(t);
    db.query('CREATE TABLE docs (id TEXT PRIMARY KEY)');
    const sql = 'SELECT id FROM docs';
    const first = db.prepare(sql);
    const second = db.prepare(sql);
    const id = (s: typeof first) => (s as unknown as { id: number }).id;
    const execute = (s: typeof first, json = '{}') =>
        sqlResponse<SQLResult>(_lib.DatabaseExecutePrepared(id(s), json), 'native execute');
    assert.throws(() => execute(first, '{'), SQLError);
    first.finalize();
    assert.throws(() => execute(first), SQLError);
    assert.equal(execute(second).total, 0);
    db.close();
    assert.throws(() => execute(second), SQLError);
});

test('prepared random samples return the requested number of distinct files', t => {
    const { db } = fixture(t);
    db.query('CREATE TABLE file_edge_stats (id TEXT PRIMARY KEY, file_path TEXT, infile_count INT)');
    db.query("INSERT INTO file_edge_stats (id,file_path,infile_count) VALUES ('a','a.ts',1),('b','b.ts',2),('c','c.ts',3)");
    const sample = db.prepare('SELECT file_path, infile_count FROM file_edge_stats ORDER BY RANDOM() LIMIT $k');
    try {
        for (const k of [2, 0, 1, 10]) {
            const rows = sample.execute({ k });
            assert.equal(rows.total, Math.min(k, 3));
            const files = rows.results?.map(row => row.metadata?.file_path) ?? [];
            assert.equal(new Set(files).size, rows.total);
            for (const file of files) assert.ok(['a.ts','b.ts','c.ts'].includes(String(file)));
        }
    } finally {
        sample.finalize();
    }
});

test('prepared compound ordering survives rebinding a zero limit', t => {
    const { db } = fixture(t);
    db.query('CREATE TABLE sym (id TEXT PRIMARY KEY, kind TEXT, name TEXT)');
    db.query("INSERT INTO sym (id,kind,name) VALUES ('a','func','Z'),('b','func','A'),('c','var','B')");
    const page = db.prepare('SELECT id FROM sym ORDER BY kind, name LIMIT $n');
    try {
        for (const n of [1, 0, 2]) {
            const rows = page.execute({ n });
            assert.equal(rows.total, n);
            assert.deepEqual(rows.results?.map(row => row.id) ?? [], ['b', 'a'].slice(0, n));
        }
    } finally {
        page.finalize();
    }
});

test('EXPLAIN ANALYZE returns a structured plan across prepared executions', t => {
    const { db } = fixture(t);
    db.query('CREATE TABLE sym (id TEXT PRIMARY KEY, name TEXT)');
    db.query("INSERT INTO sym (id,name) VALUES ('a','One'),('b','Two')");
    const stmt = db.prepare('EXPLAIN ANALYZE SELECT id FROM sym WHERE id=$id');
    try {
        for (const id of ['a', 'missing']) {
            const result = stmt.execute({ id });
            assert.equal(result.total, 1);
            const plan = result.results?.[0].metadata?.libravdb_explain as Record<string, unknown>;
            assert.equal(plan.strategy, 'primary_key_lookup');
            assert.equal(plan.rows_returned, id === 'a' ? 1 : 0);
            assert.equal(plan.plan_reused, id === 'missing');
            assert.equal(plan.index_hits, 1);
        }
    } finally {
        stmt.finalize();
    }
});

test('secondary indexes follow prepared bindings and live DDL', t => {
    const { db } = fixture(t);
    db.query('CREATE TABLE sym (id TEXT PRIMARY KEY, name TEXT)');
    db.query("INSERT INTO sym (id,name) VALUES ('a','One'),('b','Two')");
    const stmt = db.prepare('EXPLAIN ANALYZE SELECT id FROM sym WHERE name=$name');
    try {
        const plan = (name: string) =>
            stmt.execute({ name }).results?.[0].metadata?.libravdb_explain as Record<string, unknown>;
        assert.equal(plan('One').strategy, 'table_scan');
        db.query('CREATE INDEX names ON sym(name)');
        const lookup = plan('Two');
        assert.equal(lookup.strategy, 'secondary_index_lookup');
        assert.equal(lookup.index, 'names');
        assert.equal(lookup.rows_examined, 1);
        assert.equal(lookup.index_hits, 1);
        assert.equal(plan('missing').rows_returned, 0);
        db.query('DROP INDEX names');
        assert.equal(plan('One').strategy, 'table_scan');
    } finally {
        stmt.finalize();
    }
});

test('partial covering index follows prepared parameters', t => {
    const { db } = fixture(t);
    db.query('CREATE TABLE sym (id TEXT PRIMARY KEY, name TEXT, kind TEXT, line INT)');
    db.query("INSERT INTO sym (id,name,kind,line) VALUES ('a','One','x',1),('b','Two','y',1)");
    db.query("CREATE INDEX active_names ON sym(line,name) INCLUDE (kind) WHERE kind='x'");
    const stmt = db.prepare('EXPLAIN ANALYZE SELECT id,kind FROM sym WHERE line=1 AND name=$name AND kind=$kind');
    try {
        const plan = (name: string, kind: string) =>
            stmt.execute({ name, kind }).results?.[0].metadata?.libravdb_explain as Record<string, unknown>;
        const indexed = plan('One','x');
        assert.equal(indexed.index_key_columns, 2);
        assert.equal(indexed.partial_index, true);
        assert.equal(indexed.covering_index, true);
        const other = plan('Two','y');
        assert.equal(other.strategy, 'table_scan');
        assert.equal(other.rows_returned, 1);
    } finally {
        stmt.finalize();
    }
});

test('BM25 binds phrases and proximity without crossing fields', t => {
    const { db } = fixture(t);
    db.query('CREATE TABLE docs (id TEXT PRIMARY KEY, title TEXT, body TEXT)');
    db.query("INSERT INTO docs (id,title,body) VALUES ('a','red fox',NULL),('b','fox quick red',NULL),('c','red','fox')");
    db.query('CREATE INDEX words ON docs USING BM25 (title,body)');
    const stmt = db.prepare("SELECT id,BM25('words',$q) AS score FROM docs ORDER BY score DESC");
    try {
        const ids = (q: string) => stmt.execute({ q }).results?.map(r => r.id);
        assert.deepEqual(ids('"red fox"'), ['a']);
        assert.deepEqual(ids('"fox red"~1'), ['b']);
        assert.deepEqual(ids('red NEAR/1 fox'), ['a', 'b']);
        assert.throws(() => stmt.execute({ q: '"red fox"~-1' }), SQLError);
    } finally {
        stmt.finalize();
    }
});

test('cursor batches, early return, cancellation and owner close', async t => {
    const { db } = fixture(t);
    db.query('CREATE TABLE docs (id TEXT PRIMARY KEY, name TEXT)');
    db.query("INSERT INTO docs (id,name) VALUES ('a','λ'),('b','λ'),('c','λ')");
    const sql = 'SELECT id,name FROM docs WHERE name=$q';
    const params = { q: 'λ' };
    const sizes: number[] = [];
    for await (const page of db.cursor(sql, params, 2)) sizes.push(page.total);
    assert.deepEqual(sizes, [2, 1]);
    const early = db.cursor(sql, params, 1);
    for await (const page of early) {
        assert.equal(page.total, 1);
        break;
    }
    assert.equal(await early.fetch(), null);
    const canceled = db.cursor(sql, params);
    canceled.cancel();
    await assert.rejects(canceled.fetch(), SQLError);
    const control = new AbortController();
    const reader = db.cursor(sql, params, 1, control.signal);
    const pending = reader.fetch();
    control.abort();
    await assert.rejects(pending, { name: 'AbortError' });
    assert.throws(() => db.cursor(sql, params, 0), RangeError);
    assert.throws(() => db.cursor('DELETE FROM docs'), SQLError);
    const orphan = db.cursor(sql, params);
    db.close();
    await assert.rejects(orphan.fetch(), SQLError);
    orphan.close();
});

test('native passage projections return Unicode offsets and bound markers', t => {
    const { db } = fixture(t);
    db.query('CREATE TABLE docs (id TEXT PRIMARY KEY, body TEXT)');
    db.query("INSERT INTO docs (id,body) VALUES ('a','😀 café noir')");
    db.query('CREATE INDEX words ON docs USING BM25 (body)');
    const result = db.query("SELECT HIGHLIGHT(body,$q,$l,$r) AS hit, SNIPPET(body,$q,4) AS excerpt, MATCH_OFFSETS(body,$q) AS spans, BM25('words',$q) AS score FROM docs",
        { q: 'CAFÉ', l: '[', r: ']' });
    const row = result.results?.[0].metadata;
    assert.equal(row?.hit, '😀 [café] noir');
    assert.equal(row?.excerpt, '…<mark>café</mark>…');
    assert.deepEqual(row?.spans, [[2, 6]]);
});

test('prepared samples rebind the seed and page a stable order', t => {
    const { db } = fixture(t);
    db.query('CREATE TABLE docs (id TEXT PRIMARY KEY, title TEXT)');
    db.query("INSERT INTO docs (id,title) VALUES ('d','D'),('a','A'),('b','B'),('c','C')");
    const sample = db.prepare('SELECT id FROM docs ORDER BY RANDOM($seed) LIMIT 2 OFFSET $off');
    try {
        const ids = (seed: number, off = 0) => sample.execute({ seed, off }).results?.map(r => r.id);
        assert.deepEqual(ids(42), ['b','d']);
        assert.deepEqual(ids(0), ['b','c']);
        assert.deepEqual(ids(42, 2), ['a','c']);
        assert.throws(() => ids(1.5), SQLError);
        assert.deepEqual(ids(42), ['b','d']);
    } finally {
        sample.finalize();
    }
});

test('session prepared handles stay in one transaction and one session', t => {
    const { db } = fixture(t);
    db.query('CREATE TABLE docs (id TEXT PRIMARY KEY, title TEXT)');
    const session = db.openSQLSession();
    const other = db.openSQLSession();
    assert.throws(() => session.prepare('SELECT id FROM docs'), SQLError);
    session.begin();
    other.begin();
    const put = session.prepare('INSERT INTO docs (id,title) VALUES ($id,$title)');
    const get = session.prepare('SELECT title FROM docs WHERE id=$id');
    const statementID = (get as unknown as { id: number }).id;
    const otherID = (other as unknown as { id: number }).id;
    assert.throws(() => sqlResponse(_lib.DatabaseSessionExecutePrepared(
        otherID, statementID, '{"id":"a"}'), 'Cross-session execute'), SQLError);
    assert.throws(() => put.execute({ id: 'missing' }), SQLError);
    for (const id of ['a', 'b']) {
        put.execute({ id, title: 'λ' + id });
        assert.equal(get.execute({ id }).results?.[0].metadata?.title, 'λ' + id);
    }
    assert.equal(other.query('SELECT id FROM docs').total, 0);
    other.close();
    put.finalize();
    put.finalize();
    session.commit();
    session.begin();
    assert.throws(() => get.execute({ id: 'a' }), SQLError);
    get.finalize();
    const del = session.prepare('DELETE FROM docs WHERE id=$id');
    del.execute({ id: 'a' });
    session.rollback();
    assert.throws(() => del.execute({ id: 'b' }), SQLError);
    assert.equal(db.query('SELECT id FROM docs').total, 2);
    session.begin();
    const stale = session.prepare('SELECT id FROM docs');
    session.close();
    assert.throws(() => stale.execute(), /closed/);
    const escaped = db.transaction(s => s.prepare('SELECT id FROM docs'));
    assert.throws(() => escaped.execute(), /closed/);
});
