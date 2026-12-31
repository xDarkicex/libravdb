package libravdb

import (
	"context"
	"strconv"
	"strings"
	"testing"

	"github.com/xDarkicex/libravdb/internal/graph"
)

func propertyRows(n int) GraphEdgeBatch {
	var b GraphEdgeBatch
	for i := range n {
		b.Sources = append(b.Sources, "x")
		b.Targets = append(b.Targets, "y")
		b.Kinds = append(b.Kinds, "BATCH_REL")
		b.Properties = append(b.Properties, []byte(`{"note":"`+strconv.Itoa(i)+`"}`))
	}
	return b
}

func TestGraphEdgeParallelAtomic(t *testing.T) {
	s := edgeSession(t)
	edgeSQL(t, s, "BEGIN EPOCH TRANSACTION")
	checkPropertyFailures(t, s)
	edgeSQL(t, s, "SAVEPOINT empty")
	stagePropertyBatch(t, s)
	edgeSQL(t, s, "ROLLBACK TO SAVEPOINT empty")
	tx, err := s.epoch.GraphTxn("batch_a")
	if err != nil {
		t.Fatal(err)
	}
	if tx.StagedLen() != 0 {
		t.Fatal("retained batch after rollback")
	}
	edgeSQL(t, s, "ROLLBACK")
}

func checkPropertyFailures(t *testing.T, s *SQLSession) {
	b := propertyRows(2049)
	b.Properties[1030] = []byte("[]")
	b.Properties[1500] = []byte("[]")
	b.Targets[1400] = "absent"
	for _, want := range []string{"row 1031: edge properties", "row 1031: resolving target", "row 11: resolving target"} {
		if err := s.AddGraphEdges(b); err == nil || !strings.Contains(err.Error(), want) {
			t.Fatalf("expected %q got %v", want, err)
		}
		if b.Targets[1030] == "absent" {
			b.Targets[10] = "absent"
		}
		b.Targets[1030] = "absent"
	}
	tx, err := s.epoch.GraphTxn("batch_a")
	if err != nil || tx.StagedLen() != 0 {
		t.Fatal("partial publication", err)
	}
}

func stagePropertyBatch(t *testing.T, s *SQLSession) {
	tx, err := s.epoch.GraphTxn("batch_a")
	if err != nil {
		t.Fatal(err)
	}
	b := propertyRows(2049)
	b.Properties[1] = nil
	b.Properties[2] = []byte("null")
	b.Properties[3] = []byte(`{"note":"` + strings.Repeat("x", 40000) + `"}`)
	if err := s.AddGraphEdges(b); err != nil {
		t.Fatal(err)
	}
	clear(b.Properties[0])
	ops := tx.OrderedStagedOps()
	if len(ops) != 2049 || len(ops[1].Properties) != 0 || len(ops[2].Properties) != 0 {
		t.Fatal("unexpected staging")
	}
	checkPropertyOrder(t, ops)
}

func checkPropertyOrder(t *testing.T, ops []graph.StagedGraphOp) {
	for i, op := range ops {
		if i >= 1 && i <= 3 {
			continue
		}
		if string(op.Properties[1:]) != `{"note":"`+strconv.Itoa(i)+`"}` {
			t.Fatalf("row %d: %q", i, op.Properties)
		}
	}

}

func TestGraphEdgeParallelReopen(t *testing.T) {
	path := t.TempDir() + "/batch.libravdb"
	db, err := Open(WithStoragePath(path), WithMetrics(false))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	s, err := db.NewSQLSession(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	edgeSQL(t, s, "CREATE GRAPH TABLE batch_nodes (id TEXT PRIMARY KEY)")
	edgeSQL(t, s, "CREATE EDGE TYPE IF NOT EXISTS BATCH_REL")
	edgeSQL(t, s, "BEGIN EPOCH TRANSACTION")
	b := propertyRows(1025)
	for i := range b.Targets {
		b.Targets[i] = "y" + strconv.Itoa(i)
	}
	edgeSQL(t, s, "INSERT INTO batch_nodes (id) VALUES ('x')")
	for i := 0; i < len(b.Targets); i += 128 {
		edgeSQL(t, s, "INSERT INTO batch_nodes (id) VALUES ('"+strings.Join(b.Targets[i:min(i+128, len(b.Targets))], "'),('")+"')")
	}
	if err := s.AddGraphEdges(b); err != nil {
		t.Fatal(err)
	}
	edgeSQL(t, s, "COMMIT")
	s.Close()
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	verifyPropertyReopen(t, path)
}

func verifyPropertyReopen(t *testing.T, path string) {
	db, err := Open(WithStoragePath(path), WithMetrics(false))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	for _, pattern := range []string{"(a:batch_nodes)-[e:BATCH_REL]->(b:batch_nodes)", "(b:batch_nodes)<-[e:BATCH_REL]-(a:batch_nodes)"} {
		r, err := db.Query(context.Background(), "MATCH "+pattern+" RETURN b.id AS dst, e.note AS note")
		if err != nil {
			t.Fatal(err)
		}
		seen := make(map[string]bool)
		for _, row := range r.Results {
			note, ok := row.Metadata["note"].(string)
			if !ok || row.Metadata["dst"] != "y"+note {
				t.Fatalf("mismatch %v", row.Metadata)
			}
			seen[note] = true
		}
		if len(seen) != 1025 {
			t.Fatalf("%s returned %d distinct edges", pattern, len(seen))
		}
	}
}

func TestGraphEdgeParallelCancellation(t *testing.T) {
	s := edgeSession(t)
	edgeSQL(t, s, "BEGIN EPOCH TRANSACTION")
	ctx, cancel := context.WithCancel(s.epoch.Context(context.Background()))
	cancel()
	b := edgeInput{GraphEdgeBatch: propertyRows(2048)}
	exec := Executor{db: s.db}
	if err := exec.insertEdges(ctx, b); err != context.Canceled {
		t.Fatalf("expected cancellation, got %v", err)
	}
	if len(s.epoch.edgeScratch.rows) != 0 || len(s.epoch.edgeScratch.nodes) != 0 {
		t.Fatal("cancellation retained scratch")
	}
	if err := s.AddGraphEdges(b.GraphEdgeBatch); err != nil {
		t.Fatal(err)
	}
	tx, err := s.epoch.GraphTxn("batch_a")
	if err != nil || tx.StagedLen() != 2048 {
		t.Fatal("unexpected retry result", err)
	}
	edgeSQL(t, s, "ROLLBACK")
}
