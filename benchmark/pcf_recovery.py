"""Compare SQL and native PCF data after abrupt writer exit. See pcf_ingest.md."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from pcf_ingest import EXPECTED, Libra, Native, check_libra, load_registry, measure


def write(run, path, name):
    entries = {e["document_id"]: e for e in load_registry()["entries"]}
    engine, size = (Native, 1024) if name == "native" else (Libra, 128)
    store = engine(path)
    for phase in ("fresh", "replay"):
        measure(store, run, entries, size, phase)
    # A normal close checkpoints the in-memory state and can hide a WAL defect.
    os._exit(0)


def digest(store):
    check_libra(store)
    hashes = {}
    for table, count in EXPECTED.items():
        rows = store.query(f"SELECT * FROM {table} LIMIT 50000")["results"]
        if len(rows) != count or len({r["id"] for r in rows}) != count:
            raise ValueError(f"missing or duplicate rows in {table}")
        h = hashlib.sha256()
        for row in sorted(rows, key=lambda r: r["id"]):
            h.update(json.dumps(row, sort_keys=True).encode())
        hashes[table] = h.hexdigest()
        del rows
    for kind, source, target, count in [
        ("PCF_HAS_ENTITY", "pcf_documents", "pcf_entities", 37372),
        ("PCF_CONTAINS", "pcf_runs", "pcf_documents", 1),
    ]:
        rows = store.query(
            f"MATCH (d:{source})-[:{kind}]->(e:{target}) "
            "RETURN d.id AS src, e.id AS dst LIMIT 50000"
        )["results"]
        pairs = sorted((r["metadata"]["src"], r["metadata"]["dst"]) for r in rows)
        if len(pairs) != count or len(set(pairs)) != count:
            raise ValueError(f"missing or duplicate endpoints for {kind}")
        hashes[kind] = hashlib.sha256(json.dumps(pairs).encode()).hexdigest()
    return hashes


def compare(run):
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        for engine in ("libra", "native"):
            path = Path(tmp) / f"{engine}.db"
            subprocess.run([sys.executable, __file__, run, path, engine], check=True)
            store = Libra(path)
            try:
                results[engine] = digest(store)
            finally:
                store.close()
    if results["libra"] != results["native"]:
        raise ValueError(results)
    print(json.dumps(results["native"], indent=2))


if __name__ == "__main__":
    if len(sys.argv) == 2:
        compare(Path(sys.argv[1]))
    elif (
        len(sys.argv) == 4
        and not Path(sys.argv[2]).exists()
        and sys.argv[3] in ("libra", "native")
    ):
        write(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
    else:
        raise SystemExit("Usage: python pcf_recovery.py RUN_DIRECTORY")
