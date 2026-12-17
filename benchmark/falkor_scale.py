"""Run in an isolated venv with falkordblite==0.14.0 and falkordb==1.8.2."""
import json
import os
import time
from pathlib import Path
from redislite import FalkorDB


def expected(n, seed, hops, filtered, walks=False, added=()):
    result = set()

    def visit(v, depth, used):
        if depth == hops:
            if not filtered or v % 36 >= 18:
                result.add(f"u{v}")
            return
        for j in range(1, 8 if v in added else 7):
            w = (7*v+j) % n
            if walks or (v, w) not in used:
                visit(w, depth+1, used | {(v, w)})

    visit(seed, 0, set())
    return result


def mixed(db, graph, n):
    db.execute_command("CONFIG", "SET", "appendfsync", "always")
    db.execute_command("CONFIG", "SET", "appendonly", "yes")
    deadline = time.monotonic() + 120
    while db.execute_command("INFO", "persistence")["aof_rewrite_in_progress"]:
        if time.monotonic() > deadline:
            raise RuntimeError("AOF rewrite timeout")
        time.sleep(.1)
    state = db.execute_command("INFO", "persistence")
    if not state["aof_enabled"] or state["aof_last_bgrewrite_status"] != "ok":
        raise RuntimeError("AOF unavailable")
    print(db.execute_command("CONFIG", "GET", "appendonly", "appendfsync"), flush=True)
    sql = "MATCH (s:User {id: $id})-->()-->()-->()-->(n:User) WHERE n.age >= 18 RETURN DISTINCT n.id LIMIT 100"
    insert = "MATCH (a:User {id:$src}),(b:User {id:$dst}) CREATE (a)-[:Friend]->(b)"
    for i in range(16):
        graph.query(sql, {"id": f"u{i}"})
    samples = [[], [], []]
    calls = [0, 0]
    results = []
    counter = os.getenv("FALKOR_ALLOC_COUNTER")
    for i in range(1000):
        k, seed = divmod(i, 16)
        src = 343*seed + 49*(k//36+1) + 7*(k//6%6+1) + k%6+1
        for op, (query, params) in enumerate(((insert, {"src": f"u{src}", "dst": f"u{(7*src+7)%n}"}),
                                               (sql, {"id": f"u{seed}"}))):
            if counter:
                before = int.from_bytes(Path(counter).read_bytes(), "little")
            start = time.perf_counter_ns()
            result = graph.query(query, params)
            samples[op].append(time.perf_counter_ns()-start)
            if counter:
                calls[op] += int.from_bytes(Path(counter).read_bytes(), "little") - before
            if op == 0 and result.relationships_created != 1:
                raise ValueError(("insert", i))
        samples[2].append(samples[0][-1]+samples[1][-1])
        results.append((seed, src, result.result_set))
    added = set()
    walks = 0
    for seed, src, rows in results:
        added.add(src)
        ids = {r[0] for r in rows}
        want = expected(n, seed, 4, True, added=added)
        if len(ids) != len(rows) or len(ids) != min(100, len(want)):
            raise ValueError(("cardinality", seed))
        if not ids <= want:
            if not ids <= expected(n, seed, 4, True, walks=True, added=added):
                raise ValueError(("endpoint", seed))
            walks += 1
    print("Walk discrepancies", walks)
    for name, s, count in zip(("insert", "read", "pair"), samples, calls+[sum(calls)]):
        s.sort()
        print("MIX", name, *(s[j]/1000 for j in (499,949,989,998)), count/1000, flush=True)


def benchmark(db, n, iterations):
    graph = db.select_graph(f"social{n}")
    for start in range(0, n, 1000):
        users = [{"id": f"u{i}", "age": i % 36} for i in range(start, min(start+1000, n))]
        graph.query("UNWIND $users AS u CREATE (:User {id:u.id,age:u.age})", {"users": users})
    graph.query("CREATE INDEX FOR (u:User) ON (u.id)")
    deadline = time.monotonic()+60
    while not any('OPERATIONAL' in str(row) for row in graph.query("CALL db.indexes()").result_set):
        if time.monotonic() > deadline:
            raise RuntimeError("User index unavailable")
        time.sleep(.05)
    for start in range(0, n, 500):
        pairs = [[f"u{i}", f"u{(7*i+j)%n}"] for i in range(start, min(start+500, n)) for j in range(1, 7)]
        graph.query("UNWIND $pairs AS p MATCH (a:User {id:p[0]}), (b:User {id:p[1]}) CREATE (a)-[:Friend]->(b)", {"pairs": pairs})
    if graph.query("MATCH (:User)-[e:Friend]->(:User) RETURN count(e)").result_set != [[6*n]]:
        raise ValueError("wrong edge count")
    if os.getenv("LIBRA_MIXED") == "1":
        return mixed(db, graph, n)
    for hops in range(5):
        if os.getenv("FOUR_HOP_ONLY") and hops != 4:
            continue
        for filtered in ([False, True] if hops else [False]):
            sql = "MATCH (n:User {id: $id}) RETURN n"
            if hops:
                sql = "MATCH (s:User {id: $id})" + "-->()"*(hops-1) + "-->(n:User)"
                if filtered:
                    sql += " WHERE n.age >= 18"
                sql += " RETURN " + ("DISTINCT " if hops > 1 else "") + "n.id LIMIT 100"
            for seed in (0, 19, n-1):
                rows = graph.query(sql, {"id": f"u{seed}"}).result_set
                ids = {row[0] if hops else row[0].properties["id"] for row in rows}
                want = expected(n, seed, hops, filtered)
                if len(ids) != len(rows) or len(ids) != min(100,len(want)) or not ids <= want:
                    if seed != n-1 or hops < 2 or ids-want != {f"u{seed}"} or len(ids) != len(want)+1:
                        raise ValueError((sql, seed, len(ids), len(want), ids-want))
                    print("self-loop mismatch", seed, hops, filtered, flush=True)
            times = []
            results = []
            counter = os.getenv("FALKOR_ALLOC_COUNTER")
            if counter:
                before = int.from_bytes(Path(counter).read_bytes(), "little")
            for i in range(iterations):
                params = {"id": f"u{i*7919%n}"}
                start = time.perf_counter_ns()
                rows = graph.query(sql, params).result_set
                times.append(time.perf_counter_ns()-start)
                results.append(rows)
            if counter:
                calls = int.from_bytes(Path(counter).read_bytes(), "little") - before
                if calls <= 0:
                    raise RuntimeError("server counter inactive")
                print("Native allocator calls/query", filtered, calls / iterations, flush=True)
            mismatches = []
            for i, rows in enumerate(results):
                seed = i*7919%n
                ids = {row[0] if hops else row[0].properties["id"] for row in rows}
                want = expected(n, seed, hops, filtered)
                if len(ids) != len(rows) or len(ids) != min(100,len(want)) or not ids <= want:
                    walks = expected(n, seed, hops, filtered, walks=True)
                    if (not os.getenv("FOUR_HOP_ONLY") or len(ids) != len(rows)
                            or len(ids) != min(100, len(walks)) or not ids <= walks):
                        raise ValueError((sql, seed, len(ids), len(want), ids-want))
                    mismatches.append((seed, sorted(ids-want)))
            if mismatches:
                print("Walk-only endpoints", filtered, mismatches, flush=True)
            times.sort()
            ranks = (500, 950, 990, 999) if iterations >= 1000 else (500, 950, 990)
            print(json.dumps([n, hops, filtered, iterations, round(sum(times)/iterations),
                              *[times[(p*iterations-1)//1000]/1000 for p in ranks]]), flush=True)


if __name__ == "__main__":
    if os.getenv("FALKOR_ALLOC_COUNTER"):
        os.environ["LD_PRELOAD"] = os.environ["FALKOR_ALLOC_LIB"]
    db = FalkorDB()
    try:
        print(db.execute_command("MODULE", "LIST"), flush=True)
        if os.getenv("FOUR_HOP_ONLY") or os.getenv("LIBRA_MIXED") == "1":
            benchmark(db, 100000, 10000 if os.getenv("LIBRA_SCALE_LONG") == "1" else 1000)
        else:
            benchmark(db, 10000, 100)
            benchmark(db, 100000, 30)
    finally:
        db.close()
