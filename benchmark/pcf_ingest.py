"""Run with PCF's Python environment. See pcf_ingest.md."""

import argparse
import json
import os
import tempfile
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from pcf.cli.commands import load_registry
from pcf.store import materialize
from pcf.store.libravdb import LibraVDBStore, _encode
from pcf.store.materialize import materialize_run


class Libra(LibraVDBStore):
    def write_graph_rows(self, table, rows, *, session=None):
        self.upsert_many(table, rows, session=session, chunk_size=self.batch)


class Native(Libra):
    def write_graph_rows(self, table, rows, *, session=None):
        for i in range(0, len(rows), self.batch):
            session.upsert_rows(table, rows[i : i + self.batch])


def measure(store, run, entries, batch, phase):
    store.batch = batch
    times = Counter()

    def timed(name, original):
        def call(*args, **kwargs):
            start = perf_counter()
            result = original(*args, **kwargs)
            times[name] += perf_counter() - start
            return result

        return call

    original_epoch = store.db.begin_epoch

    @contextmanager
    def epoch():
        with original_epoch() as ep:
            yield ep
            start_exit = perf_counter()
        times["commit_close"] += perf_counter() - start_exit

    with ExitStack() as stack:
        for obj, names in [
            (store, ["write_graph_rows", "add_outgoing_edges", "ensure_schema"]),
            (materialize, ["load_graph", "verify_run_integrity", "_existing_edges"]),
        ]:
            for name in names:
                stack.enter_context(
                    patch.object(obj, name, timed(name, getattr(obj, name)))
                )
        stack.enter_context(patch.object(store.db, "begin_epoch", epoch))
        start = perf_counter()
        counts = materialize_run(store, run, entries)
        times["total"] = perf_counter() - start
    if (
        counts["entities"] != 37372
        or counts["relationships"] != 528
        or counts["measurements"] != 10
    ):
        raise ValueError("unexpected PCF fixture")
    print(
        json.dumps(
            {
                "engine": type(store).__name__,
                "batch": batch,
                "phase": phase,
                "counts": counts,
                "seconds": times,
            }
        ),
        flush=True,
    )


def check_libra(store):
    for pattern, expected in [
        ("(d:pcf_documents)-[:PCF_HAS_ENTITY]->(e:pcf_entities)", 37372),
        ("(r:pcf_runs)-[:PCF_CONTAINS]->(d:pcf_documents)", 1),
    ]:
        result = store.query(f"MATCH {pattern} RETURN count(*) AS n")
        if int(result["results"][0]["metadata"]["n"]) != expected:
            raise ValueError(pattern)
    for table, expected in EXPECTED.items():
        result = store.query(f"SELECT count(*) AS n FROM {table}")
        if int(result["results"][0]["metadata"]["n"]) != expected:
            raise ValueError(table)


def libra(run, entries, batch, engine, replays=1):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "test.db"
        start = perf_counter()
        store = engine(path)
        try:
            for iteration in range(replays + 1):
                phase = "replay" if iteration else "fresh"
                measure(store, run, entries, batch, phase)
                check_libra(store)
        finally:
            closing = perf_counter()
            store.close()
        opening = perf_counter()
        reopened = engine(path)
        try:
            check_libra(reopened)
        finally:
            reopened.close()
        if replays > 1:
            end = perf_counter()
            timing = {
                "sequence_s": end - start,
                "close_s": opening - closing,
                "reopen_verify_s": end - opening,
            }
            print(json.dumps(timing))


EXPECTED = {
    "pcf_entities": 37372,
    "pcf_relationships": 528,
    "pcf_documents": 1,
    "pcf_runs": 1,
    "pcf_measurements": 10,
}


class Neo(Libra):
    tables = (
        "pcf_runs",
        "pcf_documents",
        "pcf_entities",
        "pcf_relationships",
        "pcf_measurements",
    )

    def __init__(self, connection):
        self.connection = connection
        self.db = self

    def begin_epoch(self):
        return self.connection.begin_transaction()

    def ensure_schema(self):
        for table in self.tables:
            self.connection.run(
                f"CREATE CONSTRAINT IF NOT EXISTS FOR (n:{table}) REQUIRE n.id IS UNIQUE"
            ).consume()

    def query(self, sql, params):
        rows = self.connection.run(sql, params)
        return {"results": [{"metadata": dict(r)} for r in rows]}

    def upsert(self, table, row, *, session=None):
        self.upsert_many(table, [row], session=session)

    def upsert_many(self, table, rows, *, session=None, chunk_size=128):
        assert table in self.tables
        for i in range(0, len(rows), chunk_size):
            data = [
                {k: _encode(k, v) for k, v in r.items()}
                for r in rows[i : i + chunk_size]
            ]
            (session or self.connection).run(
                f"UNWIND $rows AS row MERGE (n:{table} {{id:row.id}}) SET n = row",
                rows=data,
            ).consume()

    def add_outgoing_edges(
        self, source_table, source, kind, target_table, targets, *, session
    ):
        assert source_table in self.tables and target_table in self.tables
        assert kind in ("PCF_CONTAINS", "PCF_HAS_ENTITY")
        result = session.run(
            f"MATCH (a:{source_table} {{id:$src}}) UNWIND $ids AS tid "
            f"MATCH (b:{target_table} {{id:tid}}) MERGE (a)-[:{kind}]->(b)",
            src=source,
            ids=targets,
        )
        result.consume()

    def add_graph_edges(self, st, src, kinds, tt, dst, *, session):
        for a, b, k, c, d in zip(st, src, kinds, tt, dst, strict=True):
            self.add_outgoing_edges(a, b, k, c, [d], session=session)


def neo(run, entries, batches, replays=1):
    from neo4j import GraphDatabase

    with (
        GraphDatabase.driver(
            "bolt://127.0.0.1:17687", auth=("neo4j", os.environ["NEO_PASSWORD"])
        ) as driver,
        driver.session(database="neo4j") as s,
    ):
        if s.run("MATCH (n) RETURN count(n)").single()[0]:
            raise ValueError("Use an empty disposable database")
        store = Neo(s)
        for batch in batches:
            start = perf_counter()
            for iteration in range(replays + 1):
                phase = "replay" if iteration else "fresh"
                measure(store, run, entries, batch, phase)
                if {
                    labels[0]: n
                    for labels, n in s.run("MATCH (n) RETURN labels(n),count(n)")
                } != EXPECTED:
                    raise ValueError("Neo4j node count mismatch")
                if dict(s.run("MATCH ()-[r]->() RETURN type(r),count(r)").values()) != {
                    "PCF_CONTAINS": 1,
                    "PCF_HAS_ENTITY": 37372,
                }:
                    raise ValueError("Neo4j edge count mismatch")
            if replays > 1:
                print(json.dumps({"sequence_s": perf_counter() - start}))
            for label in store.tables:
                s.run(f"MATCH (n:{label}) DETACH DELETE n").consume()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("engine", choices=["libra", "native", "neo"])
    parser.add_argument("batches", type=int, nargs="+")
    parser.add_argument("--replays", type=int, default=1)
    args = parser.parse_args()
    if args.replays < 1:
        parser.error("Use a positive replay count")
    if min(args.batches) < 1 or args.run.name != "RUN-20261215T005626Z-27ada9ae":
        parser.error("Use the specified PCF fixture and positive batch sizes")
    entries = {e["document_id"]: e for e in load_registry()["entries"]}
    if args.engine == "neo":
        neo(args.run, entries, args.batches, args.replays)
    else:
        for batch in args.batches:
            libra(
                args.run,
                entries,
                batch,
                Native if args.engine == "native" else Libra,
                args.replays,
            )
