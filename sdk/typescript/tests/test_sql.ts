import * as fs from 'fs';
import { tmpdir } from 'node:os';
import assert from 'node:assert/strict';
import * as path from 'path';
import { LibraVDB } from '../src';

function main() {
    const dir = fs.mkdtempSync(path.join(tmpdir(), 'libravdb-sql-'));
    const dbPath = path.join(dir, 'sql.db');
    process.on('exit', () => fs.rmSync(dir, { recursive: true, force: true }));

    console.log(`Initializing LibraVDB at ${dbPath}...`);
    const db = new LibraVDB(dbPath);

    // Create tables
    db.query("CREATE GRAPH TABLE users (id STRING PRIMARY KEY, name STRING, embedding VECTOR(3))");
    db.query("CREATE EDGE TYPE FOLLOWS");

    // 1. Relational
    console.log("\n--- Relational SQL ---");
    db.queryWithParams("INSERT INTO users (id, name, embedding) VALUES ($1, $2, $3)", {"1": "u1", "2": "Alice", "3": [1.0, 0.0, 0.0]});
    db.queryWithParams("INSERT INTO users (id, name, embedding) VALUES ($1, $2, $3)", {"1": "u2", "2": "Bob", "3": [0.0, 1.0, 0.0]});
    db.queryWithParams("INSERT INTO users (id, name, embedding) VALUES ($1, $2, $3)", {"1": "u3", "2": "Charlie", "3": [0.0, 0.0, 1.0]});

    let res = db.query("SELECT id, name FROM users ORDER BY name ASC");
    assert.equal(res.total, 3);

    // 2. Vector
    console.log("\n--- Vector SQL ---");
    res = db.queryWithParams("SELECT id, name FROM users ORDER BY VECTOR_DISTANCE(embedding, $vec) ASC LIMIT 2", {"vec": [1.0, 0.0, 0.0]});
    assert.equal(res.total, 2);

    // 3. Graph
    console.log("\n--- Graph SQL ---");
    db.queryWithParams("INSERT INTO GRAPH_EDGES VALUES ($1, $2, $3)", {"1": "u1", "2": "FOLLOWS", "3": "u2"});
    db.queryWithParams("INSERT INTO GRAPH_EDGES VALUES ($1, $2, $3)", {"1": "u2", "2": "FOLLOWS", "3": "u3"});
    res = db.queryWithParams("SELECT tgt.id FROM users src JOIN MATCH (src)-[:FOLLOWS]->(tgt) WHERE src.id = $1", {"1": "u1"});
    assert.equal(res.total, 1);

    // 4. Temporal SQL
    console.log("\n--- Temporal SQL ---");
    const cutoff = new Date(Date.now() + 2000).toISOString();
    res = db.query(`SELECT id FROM users AS OF TIMESTAMP '${cutoff}' ORDER BY id ASC`);
    assert.equal(res.total, 3);

    db.close();
    console.log("\nAll unified SQL tests passed successfully.");
}

main();
