package pgwire

import (
	"testing"

	"github.com/xDarkicex/libravdb/libravdb"
)

func TestHistoryParameterOrdinals(t *testing.T) {
	db, err := libravdb.Open(libravdb.WithStoragePath(t.TempDir() + "/params.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	oids, _, err := describeStatement(db, "MATCH (a) VERSIONS BETWEEN LSN $1 AND $2 RETURN vector_distance(a.vec,@q) AS distance", 3)
	if err != nil || len(oids) != 3 || oids[0] != OIDInt8 || oids[1] != OIDInt8 || oids[2] != OIDFloat4Array {
		t.Fatalf("got %v, %v", oids, err)
	}
}
