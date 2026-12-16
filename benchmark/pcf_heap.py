"""Measure Go allocation counters for PCF materialization or individual commits on macOS."""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

# Only the temporary benchmark build exports these counters.
PROBE = """package main

import "C"
import (
    "fmt"
    "runtime"
)

var baseline runtime.MemStats

//export StartHeapProbe
func StartHeapProbe() { runtime.ReadMemStats(&baseline) }

//export StopHeapProbe
func StopHeapProbe() {
    var end runtime.MemStats
    runtime.ReadMemStats(&end)
    fmt.Println("bytes", end.TotalAlloc-baseline.TotalAlloc,
        "objects", end.Mallocs-baseline.Mallocs,
        "collections", end.NumGC-baseline.NumGC,
        "pause_ns", end.PauseTotalNs-baseline.PauseTotalNs)
}
"""


def run_probe(tmp, run, commit_only, replays=1):
    repo = Path(__file__).resolve().parents[1]
    sdk = tmp / "libravdb"
    shutil.copytree(repo / "sdk/python/libravdb", sdk)
    probe = tmp / "probe.go"
    probe.write_text(PROBE)
    overlay = tmp / "overlay.json"
    source = repo / "sdk/cgo/pcf_probe.go"
    overlay.write_text(json.dumps({"Replace": {str(source): str(probe)}}))
    library = sdk / "ext/libravdb.dylib"
    library.parent.mkdir(exist_ok=True)
    subprocess.run(
        ["go", "build", f"-overlay={overlay}", "-buildmode=c-shared",
         "-o", library, "./sdk/cgo"],
        cwd=repo, check=True,
    )
    sys.path.insert(0, str(tmp))
    from pcf_ingest import Native, load_registry, measure
    from libravdb.client import _lib

    entries = {e["document_id"]: e for e in load_registry()["entries"]}
    store = Native(tmp / "probe.db")
    try:
        _lib.StartHeapProbe.restype = _lib.StopHeapProbe.restype = None
        if commit_only:
            begin = store.db.begin_epoch

            @contextmanager
            def instrumented_epoch():
                with begin() as epoch:
                    yield epoch
                    _lib.StartHeapProbe()
                _lib.StopHeapProbe()

            store.db.begin_epoch = instrumented_epoch
            measure(store, run, entries, 1024, "fresh")
            for _ in range(replays):
                measure(store, run, entries, 1024, "replay")
            return

        measure(store, run, entries, 1024, "fresh")
        _lib.StartHeapProbe()
        for _ in range(3):
            measure(store, run, entries, 1024, "replay")
        _lib.StopHeapProbe()
    finally:
        store.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--commit-only", action="store_true",
                        help="measure each epoch exit separately")
    parser.add_argument("--replays", type=int, default=1,
                        help="number of consecutive replays with --commit-only")
    args = parser.parse_args()
    if args.replays < 1 or (args.replays != 1 and not args.commit_only):
        parser.error("--replays needs a positive count and --commit-only")
    if sys.platform != "darwin":
        parser.error("This probe builds a macOS shared library")
    with tempfile.TemporaryDirectory() as folder:
        run_probe(Path(folder), args.run, args.commit_only, args.replays)
