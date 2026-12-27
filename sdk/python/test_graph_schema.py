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


def test_native_fanout():
    from libravdb import SQLError

    with tempfile.TemporaryDirectory() as directory:
        path = str(Path(directory) / "edges.db")
        db = LibraVDB(path)
        match = "MATCH (r:runs)-[:OWNS_DOC]->(d:docs) RETURN d.id AS dst"
        try:
            db.query("CREATE GRAPH TABLE runs (id TEXT PRIMARY KEY)")
            db.query("CREATE GRAPH TABLE docs (id TEXT PRIMARY KEY, title TEXT)")
            db.query("CREATE EDGE TYPE IF NOT EXISTS OWNS_DOC")
            db.query("INSERT INTO runs (id) VALUES ('r')")
            db.query("INSERT INTO docs (id, title) VALUES ('α','zulu'),('β','alpha')")
            with db.begin_epoch() as ep:
                try:
                    ep.add_outgoing_edges("runs", "r", "OWNS_DOC", "docs", ["α", "missing"])
                except SQLError:
                    pass
                else:
                    raise AssertionError("invalid target accepted")
                assert not ep.query(match).get("results")
                ep.add_outgoing_edges("runs", "r", "OWNS_DOC", "docs", ["α", "β"])
        finally:
            db.close()
        db = LibraVDB(path)
        try:
            rows = db.query(match)["results"]
            assert sorted(row["metadata"]["dst"] for row in rows) == ["α", "β"]
            for direction, expected in [("ASC", "β"), ("DESC", "α")]:
                result = db.query(f"{match} ORDER BY d.title {direction} LIMIT 1")
                assert [row["metadata"] for row in result["results"]] == [{"dst": expected}]
        finally:
            db.close()


def test_columnar_graph_edges():
    import pytest
    from libravdb import SQLError

    with tempfile.TemporaryDirectory() as directory:
        path = str(Path(directory) / "columns.db")
        db = LibraVDB(path)
        forward = "MATCH (a:senders)-[e:SENDS]->(b:receivers) RETURN e.note AS note"
        back = "MATCH (a:receivers)-[:REPLIES]->(b:senders) RETURN b.id AS dst"
        try:
            for table in ("senders", "receivers"):
                db.query(f"CREATE GRAPH TABLE {table} (id TEXT PRIMARY KEY)")
                db.query(f"INSERT INTO {table} (id) VALUES ('α'),('β')")
            for kind in ("SENDS", "REPLIES"):
                db.query(f"CREATE EDGE TYPE IF NOT EXISTS {kind}")
            columns = (["senders", "receivers"], ["α", "α"], ["SENDS", "REPLIES"],
                       ["receivers", "senders"], ["α", "β"])
            with db.begin_epoch() as ep:
                with pytest.raises(SQLError):
                    ep.add_graph_edges(*columns, properties=[{}, "[]"])
                with pytest.raises(SQLError):
                    ep.add_graph_edges(*columns, properties=[{}])
                with pytest.raises(SQLError):
                    ep.add_graph_edges(*columns[:-1], ["α"])
                with pytest.raises(ValueError):
                    ep.add_graph_edges(*columns[:-1], ["α", "β\0x"])
                assert not ep.query(forward).get("results")
                ep.add_graph_edges(*columns, properties=[{"note": "O'Brien,λ"}, None])
                assert len(ep.query(back)["results"]) == 1
                ep.add_graph_edges([], [], [], [], [])
        finally:
            db.close()
        db = LibraVDB(path)
        try:
            assert [r["metadata"]["note"] for r in db.query(forward)["results"]] == ["O'Brien,λ"]
            assert [r["metadata"]["dst"] for r in db.query(back)["results"]] == ["β"]
        finally:
            db.close()


def test_native_edge_array_abi(tmp_path):
    import ctypes
    import pytest
    from libravdb import SQLError
    from libravdb.core import _EdgeColumn, _lib, _from_c_string

    def array(*cells):
        values = (ctypes.c_char_p * len(cells))(*cells)
        return _EdgeColumn(values, len(cells))

    db = LibraVDB(str(tmp_path / "abi.db"))
    try:
        db.query("CREATE GRAPH TABLE points (id TEXT PRIMARY KEY)")
        db.query("INSERT INTO points (id) VALUES ('a'), ('b'), ('c')")
        db.query("CREATE EDGE TYPE IF NOT EXISTS ABI_EDGE")
        cols = [array(b"points", b"points"), array(b"a", b"b"),
                array(b"ABI_EDGE", b"ABI_EDGE"), array(b"points", b"points")]
        with db.begin_epoch() as ep:
            def call(targets, props):
                result = _lib.DatabaseSessionAddGraphEdges(ep._session_id, *cols, targets, props)
                return _from_c_string(result) if result else None

            assert call(array(b"b", None), _EdgeColumn())
            assert call(_EdgeColumn(None, 2, b"b\0c", 3), _EdgeColumn())
            assert call(_EdgeColumn(None, 2, b"b\0c\0d\0", 6), _EdgeColumn())
            with pytest.raises(SQLError):
                ep.add_graph_edges(["points"], ["a"], ["ABI_EDGE"], ["points"], ["b"], [])
            assert not ep.query("MATCH (a:points)-[:ABI_EDGE]->(b:points) RETURN b.id AS dst").get("results")
            assert call(array(b"b", b"c"), array(None, b'{"x":1}')) is None
        rows = db.query("MATCH (a:points)-[:ABI_EDGE]->(b:points) RETURN b.id AS dst")["results"]
        assert sorted(row["metadata"]["dst"] for row in rows) == ["b", "c"]
    finally:
        db.close()


def test_packed_edge_ownership(tmp_path):
    """C column memory can be overwritten as soon as staging returns."""
    import ctypes
    from libravdb.core import _EdgeColumn, _lib, _from_c_string

    db = LibraVDB(str(tmp_path / "borrowed.db"))
    try:
        db.query("CREATE GRAPH TABLE points (id TEXT PRIMARY KEY)")
        db.query("INSERT INTO points (id) VALUES ('a'), ('b')")
        db.query("CREATE EDGE TYPE IF NOT EXISTS PACKED_EDGE")
        db.query("CREATE EDGE TYPE IF NOT EXISTS PACKED_NEXT")
        buffers = [ctypes.create_string_buffer(64) for _ in range(6)]

        def stage(ep, src, kind, dst, props):
            cells = [b"points", src, kind, b"points", dst, props]
            for buf, cell in zip(buffers, cells):
                buf.value = cell
            columns = [
                _EdgeColumn(None, 1, ctypes.cast(buf, ctypes.c_char_p), len(cell) + 1)
                for buf, cell in zip(buffers, cells)
            ]
            result = _lib.DatabaseSessionAddGraphEdges(ep._session_id, *columns)
            for buf in buffers:
                ctypes.memset(buf, 0x58, len(buf))
            return _from_c_string(result) if result else None

        with db.begin_epoch() as ep:
            assert stage(ep, b"a", b"PACKED_EDGE", b"b", b'{"note":"owned"}') is None
            assert stage(ep, b"b", b"PACKED_NEXT", b"a", b"[]")
            assert stage(ep, b"b", b"PACKED_NEXT", b"a", b'{"note":"second"}') is None
        rows = db.query(
            "MATCH (a:points)-[e:PACKED_EDGE]->(b:points) RETURN b.id AS dst, e.note AS note"
        )["results"]
        assert [(r["metadata"]["dst"], r["metadata"]["note"]) for r in rows] == [("b", "owned")]
        rows = db.query(
            "MATCH (a:points)-[e:PACKED_NEXT]->(b:points) RETURN b.id AS dst, e.note AS note"
        )["results"]
        assert [(r["metadata"]["dst"], r["metadata"]["note"]) for r in rows] == [("a", "second")]
    finally:
        db.close()


def test_native_upsert_rows(tmp_path):
    db = LibraVDB(str(tmp_path / "rows.db"))
    try:
        db.query("CREATE GRAPH TABLE pages (id TEXT PRIMARY KEY, title TEXT, attrs JSONB)")
        with db.begin_epoch() as ep:
            ep.upsert_rows("pages", [
                {"id": "1", "title": "first", "attrs": {"nested": [1, True, None]}},
                {"title": "second", "id": "2", "attrs": {"text": "λ"}},
            ])
        with db.begin_epoch() as ep:
            ep.upsert_rows("pages", [{"id": "1", "title": "revised"}])
        try:
            with db.begin_epoch() as ep:
                ep.upsert_rows("pages", [{"id": "1", "title": "rolled back"}])
                ep.upsert_rows("pages", [{"id": "3", "unknown": "bad"}])
        except RuntimeError as exc:
            assert "unsupported column" in str(exc)
        else:
            raise AssertionError("unknown column accepted")
        rows = db.query("SELECT * FROM pages")["results"]
        by_id = {r["id"]: r["metadata"] for r in rows}
        assert by_id["1"]["title"] == "revised"
        assert by_id["1"]["attrs"] == {"nested": [1, True, None]}
        assert by_id["2"]["attrs"] == {"text": "λ"}
    finally:
        db.close()
