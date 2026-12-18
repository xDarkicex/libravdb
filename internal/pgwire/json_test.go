package pgwire

import (
	"context"
	"testing"

	"github.com/xDarkicex/libravdb/libravdb"
)

func seedJSONSQLDB(t *testing.T) *libravdb.Database {
	t.Helper()
	ctx := context.Background()
	db, err := libravdb.Open(libravdb.WithStoragePath(t.TempDir()+"/json_pgwire"), libravdb.WithMetrics(false))
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	if _, err := db.Query(ctx, "CREATE TABLE json_docs (id TEXT PRIMARY KEY, payload JSONB)"); err != nil {
		db.Close()
		t.Fatalf("CREATE TABLE: %v", err)
	}
	if _, err := db.Query(ctx, `INSERT INTO json_docs (id, payload) VALUES
		('d1', '{"name":"Ada","roles":["admin","editor"],"profile":{"active":true}}'),
		('d2', '{"name":"Grace","roles":["viewer"],"profile":{"active":false}}')`); err != nil {
		db.Close()
		t.Fatalf("INSERT: %v", err)
	}
	return db
}

func TestPostgreSQLJSON_SimpleQuery(t *testing.T) {
	db := seedJSONSQLDB(t)
	defer db.Close()

	srv := startTestServer(t, db)
	defer srv.Close()
	conn := dialTestServer(t, srv)
	defer conn.Close()
	doTestStartup(t, conn)

	sendSimpleQuery(t, conn, `SELECT payload->>'name' AS name, payload->'profile' AS profile
		FROM json_docs WHERE id = 'd1'`)
	msgType, payload, err := ReadMessage(conn)
	if err != nil {
		t.Fatalf("RowDescription: %v", err)
	}
	if msgType != msgRowDescription {
		t.Fatalf("first response: got %q, want RowDescription", msgType)
	}
	cols := decodeRowDescription(t, payload)
	if len(cols) != 2 || cols[0].Name != "name" || cols[0].TypeOID != OIDText || cols[1].Name != "profile" || cols[1].TypeOID != OIDJSONB {
		t.Fatalf("JSON RowDescription: %#v", cols)
	}
	rows := readDataRowsUntilComplete(t, conn)
	if len(rows) != 1 || rows[0][0] != "Ada" || rows[0][1] != `{"active":true}` {
		t.Fatalf("JSON DataRows: %#v", rows)
	}
	consumeReadyForQuery(t, conn)
}

func TestDescribeStatement_JSONTypes(t *testing.T) {
	db := seedJSONSQLDB(t)
	defer db.Close()

	params, cols, err := describeStatement(db, `SELECT payload->'profile' AS profile, payload->>'name' AS name
		FROM json_docs WHERE payload @> $1`, 1)
	if err != nil {
		t.Fatalf("describe JSON statement: %v", err)
	}
	if len(params) != 1 || params[0] != OIDJSONB {
		t.Fatalf("JSON parameter OIDs: got %v, want [%d]", params, OIDJSONB)
	}
	assertColumns(t, cols, []ColumnMeta{
		{Name: "profile", TypeOID: OIDJSONB},
		{Name: "name", TypeOID: OIDText},
	})
}

func TestJSONBResultBinaryEncoding(t *testing.T) {
	encoded, err := encodeResultValue(map[string]interface{}{"ok": true}, OIDJSONB, 1)
	if err != nil {
		t.Fatal(err)
	}
	if len(encoded) < 2 || encoded[0] != 1 || string(encoded[1:]) != `{"ok":true}` {
		t.Fatalf("JSONB binary value=%v", encoded)
	}
}
