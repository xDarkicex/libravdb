package pgwire

import (
	"context"
	"testing"

	"github.com/xDarkicex/libravdb/libravdb"
)

func TestPGWireScalarCaseDescribeTypes(t *testing.T) {
	db, err := libravdb.Open(libravdb.WithStoragePath(t.TempDir()+"/scalar_describe"), libravdb.WithMetrics(false))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	if _, err := db.Query(context.Background(), "CREATE TABLE scalar_describe (id TEXT PRIMARY KEY, amount BIGINT)"); err != nil {
		t.Fatal(err)
	}
	_, cols, err := describeStatement(db, `SELECT CASE WHEN amount > 0 THEN 'yes' ELSE 'no' END AS state, amount::float AS score, '550e8400-e29b-41d4-a716-446655440000'::uuid AS uid, NOW() AS observed_at, NULLIF(amount, 0) AS nullable_score FROM scalar_describe`, 0)
	if err != nil {
		t.Fatal(err)
	}
	want := []ColumnMeta{{Name: "state", TypeOID: OIDText}, {Name: "score", TypeOID: OIDFloat8}, {Name: "uid", TypeOID: OIDUUID}, {Name: "observed_at", TypeOID: OIDTimestamptz}, {Name: "nullable_score", TypeOID: OIDInt8}}
	assertColumns(t, cols, want)
}

func TestPGWireRelationalScalarDescribe(t *testing.T) {
	db, err := libravdb.Open(libravdb.WithStoragePath(t.TempDir()+"/scalar"), libravdb.WithMetrics(false))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	if _, err = db.Query(t.Context(), "CREATE TABLE docs (id TEXT PRIMARY KEY,name TEXT,n BIGINT)"); err != nil {
		t.Fatal(err)
	}
	_, cols, err := describeStatement(db, "SELECT upper(name) AS label, length(trim(name)) AS size, round(n) AS rounded, coalesce(abs(n),0) AS num FROM docs", 0)
	if err != nil {
		t.Fatal(err)
	}
	assertColumns(t, cols, []ColumnMeta{{Name: "label", TypeOID: OIDText}, {Name: "size", TypeOID: OIDInt8}, {Name: "rounded", TypeOID: OIDFloat8}, {Name: "num", TypeOID: OIDInt8}})
}
