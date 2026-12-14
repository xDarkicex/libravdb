"""Compare the Python staging paths against the same 128 mixed edges."""
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from libravdb import LibraVDB


def inputs():
    columns = ([], [], [], [], [], [])
    prefix = "INSERT INTO GRAPH_EDGES (source_table,source,type,target_table,target,properties) VALUES "
    rows = []
    for i in range(128):
        if i % 2:
            row = ("docs", str(i), "BACK", "runs", "0")
        else:
            row = ("runs", "0", "LINKS", "docs", str(i))
        row += ('{"page":%d}' % i,)
        rows.append("('" + "','".join(row) + "')")
        for col, value in zip(columns, row):
            col.append(value)
    return [prefix + row for row in rows], prefix + ",".join(rows), columns


def measure(session):
    single, multi, columns = inputs()

    def per_row():
        for statement in single:
            session.query(statement)

    def multi_row():
        session.query(multi)

    def native():
        session.add_graph_edges(*columns)

    samples = {fn: [] for fn in (per_row, multi_row, native)}
    for i in range(52):
        for fn in (samples if i % 2 else reversed(samples)):
            session.query("BEGIN EPOCH TRANSACTION")
            try:
                start = perf_counter_ns()
                fn()
                samples[fn].append((perf_counter_ns() - start) / 1000)
            finally:
                session.query("ROLLBACK")
    for fn, times in samples.items():
        print(f"{fn.__name__} median {median(times[2:]):.1f} us / 128 edges")


def run(directory):
    db = LibraVDB(str(Path(directory) / "edges.db"))
    try:
        for table in ("runs", "docs"):
            db.query(f"CREATE GRAPH TABLE {table} (id TEXT PRIMARY KEY)")
            values = ",".join(f"('{i}')" for i in range(129))
            db.query(f"INSERT INTO {table} (id) VALUES {values}")
        for kind in ("LINKS", "BACK"):
            db.query(f"CREATE EDGE TYPE IF NOT EXISTS {kind}")
        session = db.open_session()
        try:
            measure(session)
        finally:
            session.close()
    finally:
        db.close()


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        run(directory)
