# Gemini batch operations

Use this guide when loading many LibraVDB records or graph relationships. The current Python package version is **1.6.40**. The C shared library bundled in the package must come from the same release.

## Choose the operation

| Workload | Preferred API | Behavior |
| --- | --- | --- |
| Vector records, unique new IDs | `Collection.insert_batch()` | One native batch call and durable vector batch. |
| Directed edges from one known source | `SQLSession.add_outgoing_edges()` | One source and type shared across a target list. |
| Mixed graph edge rows | `SQLSession.add_graph_edges()` | Parallel columns, optional per-row JSON properties. |
| Graph edges already expressed as SQL literals | Multi-row `INSERT INTO GRAPH_EDGES` | SQL path with direct batch staging for supported qualified literals. |
| One-off record writes | `Collection.insert()` or `Collection.upsert()` | Individual durable writes. |
| Vector upserts in SQL | Multi-row `INSERT ... ON CONFLICT ... DO UPDATE` | Use when SQL conflict semantics match the application. |

`insert_batch()` is insert-only and expects fresh IDs. There is no Python
`upsert_batch()` in version 1.6.40. `add_graph_edges()` and
`add_outgoing_edges()` require an active epoch, so graph changes can commit or
roll back together with related SQL statements.

## Vector batch insert

Create equal-length inputs. Each vector must match the collection dimension.
Metadata can be omitted or supplied once per ID.

```python
from libravdb import LibraVDB

db = LibraVDB("./gemini.db")
vectors = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
metadata = [{"kind": "paragraph"}, {"kind": "image"}]
db.get_collection("documents").insert_batch(
    ["doc-1", "doc-2"], vectors, metadata
)
```

The convenience API is `Collection.insert_batch(ids, vectors, metadata=None)`.
It does not take an epoch/session argument. Use `db.open_session()` for SQL
transactions and graph APIs. A duplicate ID causes the batch insert to fail.

## Mixed graph edges

Every column has one value per edge and preserves input order. Use explicit
table names when records in different tables can share an ID. Properties may
be dictionaries, JSON object strings, or `None`.

```python
with db.begin_epoch() as ep:
    ep.add_graph_edges(
        source_tables=["runs", "documents"],
        sources=["run-1", "doc-1"],
        kinds=["CONTAINS", "CITES"],
        target_tables=["documents", "documents"],
        targets=["doc-1", "doc-2"],
        properties=[{"page": 3}, None],
    )
```

The signature is `add_graph_edges(source_tables, sources, kinds,
target_tables, targets, properties=None)`. All five required columns have
equal lengths. An empty batch is accepted. Empty endpoint/table/type strings,
embedded NUL bytes, invalid JSON objects, unknown edge types, missing or
ambiguous endpoints, and mixed graph namespaces fail validation. Failed
batches leave prior staged work unchanged.

## One source, many targets

Use the fanout API to avoid repeating the source, source table, and edge type
in Python lists.

```python
with db.begin_epoch() as ep:
    ep.add_outgoing_edges(
        source_table="runs",
        source="run-1",
        kind="CONTAINS",
        target_table="documents",
        targets=["doc-1", "doc-2", "doc-3"],
    )
```

This call does not accept per-edge properties. Use `add_graph_edges()` if
rows have different source nodes, relationship types, tables, or properties.

## SQL edge batch

Use a multi-row statement if SQL is already the input representation. A
qualified literal insert in the common column order is recognized by the
session fast path.

```python
with db.begin_epoch() as ep:
    ep.query("""
        INSERT INTO GRAPH_EDGES
            (source_table, source, type, target_table, target, properties)
        VALUES
            ('runs', 'run-1', 'CONTAINS', 'documents', 'doc-1', '{"page":3}'),
            ('documents', 'doc-1', 'CITES', 'documents', 'doc-2', '{}')
    """)
```

Parameters and other SQL forms use the regular SQL parser and execution path.
Prefer the Python native batch APIs when the inputs are already columnar.

## Epoch behavior

`db.begin_epoch()` returns a session context manager. Successful exit commits;
an exception escaping the block rolls back. Records created within the epoch
can be referenced by its staged graph edges. For explicit control, use
`db.open_session()`, then issue `BEGIN EPOCH TRANSACTION`, stage operations,
and `COMMIT` or `ROLLBACK`.

```python
with db.begin_epoch() as ep:
    ep.query("INSERT INTO runs (id) VALUES ('run-1')")
    ep.query("INSERT INTO documents (id) VALUES ('doc-1')")
    ep.add_outgoing_edges("runs", "run-1", "CONTAINS", "documents", ["doc-1"])
```

## Operational notes

- Create graph tables, endpoint rows and edge types before staging edges, or stage endpoint rows in the same epoch.
- Use dictionaries for edge properties when values originate as Python objects. The native library validates and owns the encoded property data before returning.
- Keep input sequences unchanged while a call runs. The native C layer borrows packed input for the duration of the call and retains owned staged values afterward.
- Batch timings measure staging separately from durable commits. `insert_batch()` includes durable storage work.
- Rebuild the local native library with `bash sdk/python/build-native.sh` after changing versions or checking out a different release.
- See [graph edge API and benchmarks](benchmarks/graph-edge-batches.md) for Go/C contracts and benchmark conditions.
