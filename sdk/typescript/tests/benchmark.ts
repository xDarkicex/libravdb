import assert from 'node:assert/strict';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { performance } from 'node:perf_hooks';
import { LibraVDB } from '../src';

const size = 256;
const rounds = 11;
const dir = mkdtempSync(join(tmpdir(), 'libravdb-bench-'));
const db = new LibraVDB(join(dir, 'bench.db'));

function measure(label: string, fn: () => void) {
    const ms: number[] = [];
    for (let i = 0; i < rounds + 2; i++) {
        const start = performance.now();
        fn();
        const duration = performance.now() - start;
        if (i >= 2) ms.push(duration);
    }
    ms.sort((a,b) => a-b);
    const median = ms[Math.floor(rounds / 2)];
    console.log(label.padEnd(26), median.toFixed(3), 'ms/batch', Math.round(1000 * size / median), 'items/s');
}

try {
    db.query('CREATE GRAPH TABLE docs (id TEXT PRIMARY KEY, name TEXT)');
    db.query('CREATE GRAPH TABLE authors (id TEXT PRIMARY KEY)');
    db.query("INSERT INTO authors (id) VALUES ('author')");
    db.query('CREATE EDGE TYPE WROTE');
    const rows = Array.from({length: size}, (_, i) => ({id: 'd' + i, name: 'Document ' + i}));
    const ids = rows.map(row => row.id);
    const authors = ids.map(() => 'authors');
    const sources = ids.map(() => 'author');
    const kinds = ids.map(() => 'WROTE');
    const docs = ids.map(() => 'docs');
    db.transaction(s => s.upsertRows('docs', rows));
    console.log(size, 'items per sample, median of', rounds, 'after 2 warmups');
    const session = db.openSQLSession();
    try {
        const lookup = 'SELECT * FROM docs WHERE id=$id';
        for (const [label, reader] of [['Database',db], ['Session',session]] as const) {
            measure(label + ' lookups', () => {
                let hits = 0;
                for (const id of ids) hits += reader.queryWithParams(lookup, {id}).total;
                assert.equal(hits, size);
            });
        }
        for (const count of [193, 512]) {
            const queries = Array.from({length: count}, (_, i) =>
                `SELECT id, name AS field${i} FROM docs WHERE id=$id`);
            const statements = queries.map(sql => db.prepare(sql));
            try {
                for (const prepared of [false, true]) {
                    let offset = 0;
                    const batch = () => {
                        let hits = 0;
                        for (const id of ids) {
                            const i = offset++ % count;
                            hits += (prepared ? statements[i].execute({id}) :
                                db.queryWithParams(queries[i], {id})).total;
                        }
                        assert.equal(hits, size);
                    };
                    batch();
                    batch();
                    measure((prepared ? 'Prepared ' : 'Query ') + count + ' statements', batch);
                }
            } finally {
                for (const stmt of statements) stmt.finalize();
            }
        }
        // Compare the same upsert and commit semantics on existing rows.
        const sql = 'INSERT INTO docs (id,name) VALUES ($id,$name) ON CONFLICT (id) DO UPDATE SET name=EXCLUDED.name';
        measure('SQL upsert + commit', () => db.transaction(s => {
            for (const row of rows) s.query(sql, row);
        }));
        measure('Batch upsert + commit', () => db.transaction(s => s.upsertRows('docs', rows)));
        assert.equal(db.query('SELECT id FROM docs').total, size);

        // Roll back each edge sample so every call stages a fresh set.
        for (const [label, write] of [
            ['Outgoing edges', () => session.addOutgoingEdges('authors','author','WROTE','docs',ids)],
            ['Columnar edges', () => session.addGraphEdges(authors,sources,kinds,docs,ids)],
        ] as const) {
            const match = 'MATCH (a:authors)-[:WROTE]->(d:docs) RETURN d.id';
            session.begin();
            write();
            assert.equal(session.query(match).total, size);
            session.rollback();
            measure(label + ' + rollback', () => {
                session.begin();
                write();
                session.rollback();
            });
            assert.equal(db.query(match).total, 0);
        }
    } finally { session.close(); }
} finally {
    db.close();
    rmSync(dir, {recursive:true, force:true});
}
