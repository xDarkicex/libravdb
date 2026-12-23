"""Time a fresh Python process for each database creation and reopen.

Run with the target interpreter. By default use the adjacent SDK build.
Use --installed for the interpreter's installed package. The first trial
is reported separately because a newly installed library can be slow to load.
OS file caches are left alone. All database files are temporary.
"""

import json
import sys
import time


def measure(path):
    import ctypes

    load_ns = 0
    original = ctypes.CDLL

    def timed_load(*args, **kwargs):
        nonlocal load_ns
        start = time.perf_counter_ns()
        lib = original(*args, **kwargs)
        load_ns += time.perf_counter_ns() - start
        return lib

    ctypes.CDLL = timed_load
    try:
        start = time.perf_counter_ns()
        from libravdb import LibraVDB
        from libravdb.core import lib_path
    finally:
        ctypes.CDLL = original
    imported = time.perf_counter_ns()
    db = LibraVDB(path)
    opened = time.perf_counter_ns()
    try:
        db.ping()
    finally:
        db.close()
    closed = time.perf_counter_ns()
    return {
        "library": lib_path,
        "load_ms": load_ns / 1e6,
        "import_including_load_ms": (imported - start) / 1e6,
        "open_ms": (opened - imported) / 1e6,
        "import_through_open_ms": (opened - start) / 1e6,
        "ping_and_close_ms": (closed - opened) / 1e6,
    }


def main():
    import argparse
    from pathlib import Path
    from statistics import median
    import subprocess
    import tempfile

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--installed", action="store_true")
    parser.add_argument("--runs", type=int, default=10, help="trials after the first pair")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    script = Path(__file__).resolve()
    samples = {"create": [], "reopen": []}
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(args.runs + 1):
            path = Path(tmp) / f"open-{i}.libravdb"
            for phase in samples:
                # Isolated mode excludes the checkout and PYTHONPATH when
                # testing the installed package in the target virtualenv.
                flags = ["-I"] if args.installed else []
                command = [sys.executable, *flags, "-B", str(script), "--child", str(path)]
                start = time.perf_counter_ns()
                raw = subprocess.check_output(command, cwd=tmp)
                elapsed = time.perf_counter_ns() - start
                row = json.loads(raw)
                row["process_ms"] = elapsed / 1e6
                samples[phase].append(row)
                print(json.dumps(dict(row, phase=phase, trial=i)), flush=True)
    for phase, rows in samples.items():
        values = {key: median(row[key] for row in rows[1:])
                  for key in rows[0] if key.endswith("_ms")}
        print(json.dumps(dict(values, phase=phase, statistic="median_after_first")))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        print(json.dumps(measure(sys.argv[2])))
    else:
        main()
