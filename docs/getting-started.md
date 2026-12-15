# Run your first query

Use Go 1.25.7 or later. To try this checkout, save the program below
as `/tmp/libra-demo.go` and run `go run /tmp/libra-demo.go` from the
repository root. In a separate Go module, first install the package with
`go get github.com/xDarkicex/libravdb/libravdb`. Use a revision that
includes the features you are testing.

The example creates a disposable database, inserts two vectors and ranks
them by squared L2 distance. The temporary directory is removed on exit.

```go
package main

import (
    "context"
    "fmt"
    "os"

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
    db, err := libravdb.Open(libravdb.WithStoragePath(dir + "/demo.libravdb"))
    check(err)
    defer db.Close()

    _, err = db.Query(ctx, "CREATE TABLE items (id TEXT PRIMARY KEY, vec VECTOR(2))")
    check(err)
    _, err = db.Query(ctx, "INSERT INTO items (id, vec) VALUES ('a', '[1,0]'), ('b', '[0,1]')")
    check(err)
    rows, err := db.QueryWithParams(ctx,
        "SELECT id AS item, vec <-> $q AS distance FROM items ORDER BY distance, id LIMIT 1",
        libravdb.QueryParams{"q": []float32{0, 1}})
    check(err)
    for _, row := range rows.Results {
        fmt.Println(row.ID, row.Metadata["distance"])
    }
}
```

Expected output is `b 0`. Change the query vector to `[]float32{1, 0}`
to select `a` instead. For persistent data, use a stable file path outside
the temporary directory and run the setup statements only once.

Continue with the [Go API](api/go.md) for collection operations or
start the [unified query cookbook](unified-query-cookbook.md) in a fresh
database with grouped traversal enabled.
