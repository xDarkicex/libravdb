"""Measure Go allocation counters for three PCF replays on macOS."""

import json
import shutil
import subprocess
import sys
import tempfile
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


def run_probe(tmp, run):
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
        measure(store, run, entries, 1024, "fresh")
        _lib.StartHeapProbe.restype = _lib.StopHeapProbe.restype = None
        _lib.StartHeapProbe()
        for _ in range(3):
            measure(store, run, entries, 1024, "replay")
        _lib.StopHeapProbe()
    finally:
        store.close()


if __name__ == "__main__":
    if sys.platform != "darwin" or len(sys.argv) != 2:
        raise SystemExit("Usage on macOS: python pcf_heap.py RUN_DIRECTORY")
    with tempfile.TemporaryDirectory() as folder:
        run_probe(Path(folder), Path(sys.argv[1]))
