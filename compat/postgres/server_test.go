package pgwire

import (
	"context"
	"testing"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgconn"
	"github.com/xDarkicex/libravdb/libravdb"
	"github.com/xDarkicex/libravdb/pgwire"
)

func startTestServer(t *testing.T, db *libravdb.Database) *pgwire.Server {
	t.Helper()
	srv := pgwire.NewServer(db, pgwire.ServerConfig{Addr: "127.0.0.1:0"})
	errCh := make(chan error, 1)
	ctx := t.Context()
	go func() { errCh <- srv.Serve(ctx) }()
	timeout := time.NewTimer(5 * time.Second)
	defer timeout.Stop()
	for srv.Addr() == "" {
		select {
		case err := <-errCh:
			t.Fatalf("server exited during startup: %v", err)
		case <-timeout.C:
			t.Fatal("server startup timed out")
		case <-time.After(10 * time.Millisecond):
		}
	}
	return srv
}

func describeQuery(t *testing.T, srv *pgwire.Server, query string) *pgconn.StatementDescription {
	t.Helper()
	ctx := t.Context()
	conn, err := pgx.Connect(ctx, "postgres://test:test@"+srv.Addr()+"/test?sslmode=disable")
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close(context.Background())
	desc, err := conn.Prepare(ctx, "describe", query)
	if err != nil {
		t.Fatal(err)
	}
	return desc
}
