# LibraVDB Python SDK

The LibraVDB Python SDK provides a native, high-performance interface to the LibraVDB engine. It offers 100% API parity with the Go library, allowing you to build blazingly fast local agentic workflows, RAG pipelines, and vector applications entirely in Python.

Use [SQL cursors](../../docs/queries/cursors.md#python) to read batches with `with db.cursor(...) as pages` and interrupt reads with `pages.cancel()`.

## Transaction-bound prepared statements

```python
with db.begin_epoch() as session:
    with session.prepare("INSERT INTO docs (id,title) VALUES ($id,$title)") as put:
        for key in ("a", "b"):
            put.execute({"id": key, "title": "Document " + key})
```

A handle sees staged changes and expires at commit, full rollback or
session close. The outer context commits on success and rolls back on
exceptions. Rebuild the native library when upgrading from source.

## Unified SQL Engine

This SDK natively integrates with the LibraVDB Unified SQL Engine. You can execute expressive queries seamlessly across multiple paradigms:
- **Relational SQL**: Standard ANSI SQL data manipulation.
- **Vector SQL**: Order by `VECTOR_DISTANCE` and perform similarity matching.
- **Graph SQL**: Perform Cypher-like graph traversals using `JOIN MATCH (src)-[:EDGE]->(tgt)`.
- **Temporal SQL**: Query historical database snapshots using `AS OF TIMESTAMP`.

## Installation

```sh
python -m pip install libravdb==1.6.84
```

From the repository root, rebuild the native library and test the Python wrapper together.

```sh
./sdk/python/build-native.sh
python3 sdk/python/test_graph_schema.py
```

Add `sdk/python` to your `PYTHONPATH` for local development. Rebuild after
switching tags so the loaded library matches the checkout. Release builds
use the tag for the package version and test each native library before
assembling the wheel.

## Upsert metadata rows in an epoch

Rebuild the native library before using `SQLSession.upsert_rows`. Each
batch uses one table with a physical string `id` primary key, no vector
column, and the same field names in every row. Pass JSON columns as Python
values. A top-level `None` writes SQL NULL. On conflict, supplied fields
replace their previous values and omitted columns retain theirs.

```python
db.query("CREATE GRAPH TABLE IF NOT EXISTS pages (id TEXT PRIMARY KEY, title TEXT, attrs JSONB)")
with db.begin_epoch() as ep:
    ep.upsert_rows("pages", [
        {"id": "p1", "title": "Introduction", "attrs": {"page": 1}},
        {"id": "p2", "title": "Methods", "attrs": {"page": 2}},
    ])
```

Keep related batches and graph writes inside the same epoch. Let errors
propagate out of the context manager so it rolls back all staged rows.

## Cross-table edges

Once both graph tables, their rows and the edge type exist, bind the properties
as a Python dictionary. The two records can share the same ID.

```python
db.query_with_params(
    "INSERT INTO GRAPH_EDGES (source_table, source, type, target_table, target, properties) "
    "VALUES ('pcf_runs', $run, 'PCF_CONTAINS', 'pcf_documents', $doc, $props)",
    {"run": "1", "doc": "1", "props": {"page": 3}},
)
rows = db.query(
    "MATCH (r:pcf_runs)-[e:PCF_CONTAINS]->(d:pcf_documents) "
    "RETURN r.id AS run_id, d.id AS doc_id, e.page AS page"
)
```

## Columnar graph inserts

Use one call for mixed source tables, targets, types and properties.
Create the tables, rows and edge types before running the example.

```python
with db.begin_epoch() as ep:
    ep.add_graph_edges(
        source_tables=["runs", "docs"],
        sources=["r1", "a"],
        kinds=["CONTAINS", "CITES"],
        target_tables=["docs", "docs"],
        targets=["a", "b"],
        properties=[{"page": 2}, None],
    )
```

Each column must have the same number of entries. Omit `properties` or
pass dictionaries, JSON object strings or `None` per edge. Embedded NUL
characters in IDs and table or type names are rejected. Validation errors
leave the current batch unstaged. An exception escaping the epoch context
rolls back the whole epoch. Rebuild the native library before using this
method. Older libraries raise `NotImplementedError`.

For a single source with many targets, prefer `ep.add_outgoing_edges()`.
For mixed sources, tables, types, or per-edge properties, use
`ep.add_graph_edges()`. For vector records, use `Collection.insert_batch()`
when records can be written as a durable batch. `SQLSession` has no batch
upsert method; use `Collection.upsert()` per record or SQL `INSERT ... ON
CONFLICT` when its semantics fit. See [the Gemini batch operations guide](../../docs/gemini-batch-operations.md)
for the API choice, input shape, transaction behavior, and examples.

## Quick Start

```python
from libravdb import LibraVDB
from libravdb.filters import Filter

# Open or create a local single-file database
db = LibraVDB("./my_database")

# Create a collection with vector dimension 3
col = db.create_collection("docs", 3)

# Insert a vector
col.insert("doc1", [1.0, 2.0, 3.0], metadata={"category": "ai", "active": True})

# Query with Graph Filters
filter = Filter.eq("category", "ai") & Filter.eq("active", True)
results = col.search([1.0, 2.0, 3.0], k=10, filter=filter)

print(results)
# [{'id': 'doc1', 'metadata': {'category': 'ai', 'active': True}}]

db.close()
```

## Advanced Features & Explanations

The Python SDK is designed for maximum performance, overcoming traditional FFI (Foreign Function Interface) bottlenecks via flattening and JSON Serialization. 

### High-Performance Batching
When inserting thousands of vectors, Python handles the flattening of matrices under the hood. This ensures `insert_batch` executes with almost zero memory overhead and crosses the C-bridge exactly once.

```python
ids = ["vec_1", "vec_2"]
vectors = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
metadata = [{"type": "text"}, {"type": "image"}]

col.insert_batch(ids, vectors, metadata)
```

### Optimistic Concurrency Control (OCC)
In multi-threaded or distributed systems, prevent race conditions by specifying an `expected_version`. If another thread has modified the vector since you last retrieved it, LibraVDB will reject the update.

```python
try:
    col.update_if_version("vec_1", [0.9, 0.9, 0.9], expected_version=1)
except RuntimeError as e:
    print("Version conflict! Vector was modified by someone else.")
```

### Memory Management & Memory Mapping
LibraVDB runs completely off-heap. You can strictly constrain how much RAM the database or specific collections are allowed to consume.

```python
# Limit the global database to 1GB of RAM
db.set_memory_limit(1024 * 1024 * 1024)

# Or map a collection directly to disk for zero-copy reads (useful for datasets larger than RAM)
col.enable_memory_mapping("./my_database/docs_mmap.bin")
```

### Database Lifecycle
You can safely manage the database files via the SDK:
- `db.backup("/path/to/clone")` - Safely clones the graph and LSM tree.
- `db.vacuum()` - Reclaims unused disk space from deleted vectors.
- `db.drop()` - Completely destroys the database and cleans up files.
