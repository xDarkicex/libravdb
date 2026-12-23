package singlefile

import (
	"bytes"
	"errors"
	"reflect"
	"testing"
	"time"

	"github.com/xDarkicex/libravdb/internal/storage"
)

func TestReclaimWatermark(t *testing.T) {
	e := &Engine{pagedBaseEnd: 123, walAppliedOffset: 123 + reclaimThreshold, walSync: true}
	if e.reclaimDueLocked() {
		t.Fatal("reader triggered reclamation")
	}
	e.walTransactions = 1
	if !e.reclaimDueLocked() {
		t.Fatal("missed threshold")
	}
	e.walAppliedOffset--
	if e.reclaimDueLocked() {
		t.Fatal("counted base image")
	}
}

func TestReclaimRetention(t *testing.T) {
	for _, tc := range []struct {
		name     string
		duration time.Duration
		pin      bool
	}{
		{"unlimited", 0, false}, {"unexpired", time.Hour, false}, {"expired", time.Nanosecond, false}, {"pinned", time.Nanosecond, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			e := feedEngine(t)
			cursor := feedCheckpoint(t, e)
			feedWrite(t, e, 1)
			old := e.lastLSN.Load()
			feedWrite(t, e, 2)
			last := e.lastLSN.Load()
			want := feedRead(t, e, cursor, 10)
			var pin uint64
			if tc.pin {
				pin = old
			}
			e.mu.Lock()
			err := e.reclaimLocked(tc.duration, pin)
			e.mu.Unlock()
			if err != nil {
				t.Fatal(err)
			}
			if err = e.Close(); err != nil {
				t.Fatal(err)
			}
			reopened := coordinationEngine(t, e.path)
			if got := feedRead(t, reopened, cursor, 10); !reflect.DeepEqual(got, want) {
				t.Fatal("lost change feed")
			}
			if _, err = reopened.ResolveLSN(last); err != nil {
				t.Fatal(err)
			}
			_, err = reopened.ResolveLSN(old)
			if tc.name == "expired" {
				if !errors.Is(err, ErrRetentionExpired) {
					t.Fatalf("expected expired version: %v", err)
				}
			} else if err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestReclaimGraphIntervals(t *testing.T) {
	for _, incoming := range []bool{false, true} {
		e := feedEngine(t)
		if incoming {
			imageEdge(t, e, 9)
		}
		add, err := e.AppendGraphEdges(t.Context(), []storage.GraphEdgeOp{{Collection: "rows", Src: 9, Tgt: 2, Kind: 1}}, nil, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		drop, err := e.AppendGraphEdges(t.Context(), nil, nil, []storage.GraphNodeDropOp{{Collection: "rows", NodeID: 9}}, nil)
		if err != nil {
			t.Fatal(err)
		}
		raw, err := e.collectCommittedGraphWALLocked()
		if err != nil {
			t.Fatal(err)
		}
		for _, floor := range []uint64{0, add, drop, drop + 1} {
			got, err := pruneClosedGraph(bytes.Clone(raw), floor)
			if err != nil {
				t.Fatal(err)
			}
			if !incoming && floor > drop {
				if len(got) != 0 {
					t.Fatal("expired pair retained")
				}
			} else if !bytes.Equal(raw, got) {
				t.Fatal("lost required graph transaction")
			}
		}
		if _, err = pruneClosedGraph(raw[:len(raw)-1], drop+1); err == nil {
			t.Fatal("accepted torn graph transaction")
		}
	}
}
