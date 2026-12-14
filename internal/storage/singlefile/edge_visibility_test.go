package singlefile

import (
	"errors"
	"testing"
)

func TestEndpointVisibilityIntervals(t *testing.T) {
	col := &persistedCollection{
		HistoricalVersions: map[string][]recordVersion{"id": {{BeginLSN: 5, EndLSN: 9}, {BeginLSN: 9, EndLSN: 12}}},
		Records:            map[string]*recordValue{"id": {CreatedLSN: 15, Version: 3}},
	}
	e := &Engine{oldestRetainedLSN: 3, state: &persistedState{Collections: map[string]*persistedCollection{"docs": col}}}
	if _, err := e.RecordVisibleAtLSN("docs", "id", 2); !errors.Is(err, ErrRetentionExpired) {
		t.Fatal(err)
	}
	for lsn, want := range map[uint64]uint64{3: 0, 4: 0, 5: 1, 8: 1, 9: 2, 11: 2, 12: 0, 14: 0, 15: 3, 16: 3} {
		visible, err := e.RecordVisibleAtLSN("docs", "id", lsn)
		if err != nil || visible != (want != 0) {
			t.Fatalf("snapshot %d visibility %t: %v", lsn, visible, err)
		}
		record, err := e.GetRecordAtLSN("docs", "id", lsn)
		if err != nil || (record != nil) != visible {
			t.Fatalf("snapshot %d disagrees with read: %v", lsn, err)
		}
		if visible && record.Version != want {
			t.Fatalf("version %d want %d", record.Version, want)
		}
	}
}
