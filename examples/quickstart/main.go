package main

import (
	"context"
	"fmt"
	"os"
	"path/filepath"

	"github.com/xDarkicex/libravdb/libravdb"
)

func check(err error) {
	if err != nil {
		panic(err)
	}
}

func main() {
	ctx := context.Background()
	dir, err := os.MkdirTemp("", "libra-demo")
	check(err)
	defer os.RemoveAll(dir)
	db, err := libravdb.Open(libravdb.WithStoragePath(filepath.Join(dir, "demo.libravdb")))
	check(err)
	defer db.Close()

	exec := func(sql string) {
		_, err := db.Query(ctx, sql)
		check(err)
	}
	exec("CREATE GRAPH TABLE resources (id TEXT PRIMARY KEY, name TEXT, status TEXT, embedding VECTOR(2))")
	exec("CREATE EDGE TYPE USES")
	exec(`INSERT INTO resources (id, name, status, embedding) VALUES
    ('checkout', 'checkout', 'active', '[1,0]'),
    ('general-triage', 'General triage', 'approved', '[1,0]'),
    ('experimental-fix', 'Experimental fix', 'draft', '[0,1]'),
    ('payment-timeouts', 'Payment timeouts', 'approved', '[1,1]')`)
	exec(`INSERT INTO GRAPH_EDGES VALUES
    ('checkout','USES','general-triage'),
    ('checkout','USES','experimental-fix')`)

	// Record the database state at the start of the incident.
	before, err := db.LatestCommitLSN(ctx)
	check(err)
	exec("INSERT INTO GRAPH_EDGES VALUES ('checkout','USES','payment-timeouts')")

	const query = `SELECT r.id AS runbook, r.embedding <-> $symptoms AS distance
FROM resources s JOIN MATCH (s)-[:USES]->(r)
WHERE s.name = 'checkout' AND r.status = 'approved'
ORDER BY distance, runbook
LIMIT 1`
	// Toy vectors stand in for embeddings produced by the application.
	params := libravdb.QueryParams{"symptoms": []float32{0, 1}}
	past, err := db.QueryAtLSN(ctx, before, query, params, nil)
	check(err)
	now, err := db.QueryWithParams(ctx, query, params)
	check(err)
	printResult("At incident start", past)
	printResult("Now", now)
}

func printResult(label string, rows *libravdb.SearchResults) {
	if len(rows.Results) == 0 {
		fmt.Println(label, "no approved runbook")
		return
	}
	row := rows.Results[0].Metadata
	fmt.Printf("%s: %s (distance %v)\n", label, row["runbook"], row["distance"])
}
