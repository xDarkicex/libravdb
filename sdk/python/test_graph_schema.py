"""Smoke test the locally built or packaged native library."""
import tempfile
from pathlib import Path

from libravdb import LibraVDB


def test_graph_schema():
    with tempfile.TemporaryDirectory() as directory:
        db = LibraVDB(str(Path(directory) / "schema.db"))
        try:
            for _ in range(2):
                db.query("CREATE TABLE IF NOT EXISTS settings (id TEXT PRIMARY KEY)")
                db.query("CREATE GRAPH TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, name TEXT)")
                db.query("CREATE GRAPH TABLE IF NOT EXISTS documents (id TEXT PRIMARY KEY, title TEXT)")
                db.query("CREATE EDGE TYPE IF NOT EXISTS CONTAINS_DOC")
            db.query("INSERT INTO runs (id, name) VALUES ('1', 'first')")
            db.query("INSERT INTO documents (id, title) VALUES ('1', 'hello')")
            db.query("INSERT INTO runs (id, name) VALUES ('2', 'second')")
            db.query("INSERT INTO runs (id, name) VALUES ('3', 'third')")
            db.query_with_params(
                "INSERT INTO GRAPH_EDGES (source, type, target, properties) "
                "VALUES ('2', 'CONTAINS_DOC', '3', $props)",
                {"props": '{"note":"same table"}'},
            )
            db.query_with_params(
                "INSERT INTO GRAPH_EDGES (source_table, source, type, target_table, target, properties) "
                "VALUES ($st, $src, 'CONTAINS_DOC', $tt, $dst, $props)",
                {"st": "runs", "src": "1", "tt": "documents", "dst": "1", "props": {"note": "O'Brien"}},
            )
            rows = db.query(
                "MATCH (r:runs)-[e:CONTAINS_DOC]->(d:documents) "
                "RETURN r.name AS run_name, d.title AS title, e.note AS note"
            )["results"]
            assert len(rows) == 1, rows
            row = rows[0]["metadata"]
            assert (row["run_name"], row["title"], row["note"]) == ("first", "hello", "O'Brien"), row
        finally:
            db.close()


if __name__ == "__main__":
    test_graph_schema()
