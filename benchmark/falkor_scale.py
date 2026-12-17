"""Run in an isolated venv with falkordblite==0.14.0 and falkordb==1.8.2."""
import json
import math
import time
from redislite import FalkorDB


def expected(n, seed, hops, filtered):
    result = set()

    def visit(v, depth, used):
        if depth == hops:
            if not filtered or v % 36 >= 18:
                result.add(f"u{v}")
            return
        for j in range(1, 7):
            w = (7*v+j) % n
            if (v, w) not in used:
                visit(w, depth+1, used | {(v, w)})

    visit(seed, 0, set())
    return result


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
    for hops in range(5):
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
            for i in range(iterations):
                params = {"id": f"u{i*7919%n}"}
                start = time.perf_counter_ns()
                rows = graph.query(sql, params).result_set
                times.append(time.perf_counter_ns()-start)
                results.append(rows)
            for i, rows in enumerate(results):
                seed = i*7919%n
                ids = {row[0] if hops else row[0].properties["id"] for row in rows}
                want = expected(n, seed, hops, filtered)
                if len(ids) != len(rows) or len(ids) != min(100,len(want)) or not ids <= want:
                    raise ValueError((sql, seed, len(ids), len(want), ids-want))
            times.sort()
            print(json.dumps([n, hops, filtered, iterations, round(sum(times)/iterations),
                              *[times[math.ceil(p*iterations/100)-1]/1000 for p in (50,95,99)]]), flush=True)


if __name__ == "__main__":
    db = FalkorDB()
    try:
        print(db.execute_command("MODULE", "LIST"), flush=True)
        benchmark(db, 10000, 100)
        benchmark(db, 100000, 30)
    finally:
        db.close()
