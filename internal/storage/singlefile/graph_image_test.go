package singlefile

import (
	"context"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/xDarkicex/libravdb/internal/storage"
)

func imageEdge(t *testing.T, e *Engine, id uint64) uint64 {
	t.Helper()
	rows := []storage.GraphEdgeOp{{Collection: "rows", Src: 1, Tgt: id, Weight: 2, Kind: 1}}
	lsn, err := e.AppendGraphEdges(context.Background(), rows, nil, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	return lsn
}

func checkpointGraph(t *testing.T) (*Engine, string, uint64) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "test.db")
	e := coordinationEngine(t, path)
	if err := e.createCollection("rows", storage.CollectionConfig{Dimension: 1}); err != nil {
		t.Fatal(err)
	}
	lsn := imageEdge(t, e, 2)
	if err := e.Compact(); err != nil {
		t.Fatal(err)
	}
	return e, path, lsn
}

func TestGraphImageWALSuffix(t *testing.T) {
	e, path, base := checkpointGraph(t)
	tail := imageEdge(t, e, 3)
	reopened := coordinationEngine(t, path)
	if reopened.graphImage.start == 0 || len(reopened.deferredGraphFrames) != 1 {
		t.Fatalf("boundary %d deferred %d", reopened.graphImage.start, len(reopened.deferredGraphFrames))
	}
	log := new(edgeReplayLog)
	reopened.SetGraphRecoveryTarget("rows", log)
	reopened.SetGraphRecoveryTarget("rows", log)
	if !reflect.DeepEqual(log.commits, []uint64{base, tail}) {
		t.Fatalf("commits %+v", log.commits)
	}
	if log.rows[0].Tgt != 2 || log.rows[1].Tgt != 3 {
		t.Fatalf("targets %+v", log.rows)
	}
}

func TestGraphImageCorruptFallback(t *testing.T) {
	e, path, base := checkpointGraph(t)
	meta, err := e.readMetaPage(e.activeMetaPage)
	if err != nil {
		t.Fatal(err)
	}
	if err := e.Close(); err != nil {
		t.Fatal(err)
	}
	f, err := os.OpenFile(path, os.O_RDWR, 0)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = f.WriteAt([]byte{99}, int64(meta.IndexOffset+16)); err != nil {
		t.Fatal(err)
	}
	f.Close()
	reopened := coordinationEngine(t, path)
	log := new(edgeReplayLog)
	reopened.SetGraphRecoveryTarget("rows", log)
	if reopened.graphImage.start != 0 || !reflect.DeepEqual(log.commits, []uint64{base}) {
		t.Fatalf("fallback %+v", log.commits)
	}
}

func TestGraphImageIncompleteSuffix(t *testing.T) {
	e, path, base := checkpointGraph(t)
	imageEdge(t, e, 3)
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	copyPath := filepath.Join(t.TempDir(), "torn.db")
	if err := os.WriteFile(copyPath, data[:len(data)-1], 0600); err != nil {
		t.Fatal(err)
	}
	reopened := coordinationEngine(t, copyPath)
	log := new(edgeReplayLog)
	reopened.SetGraphRecoveryTarget("rows", log)
	if reopened.graphImage.start == 0 || !reflect.DeepEqual(log.commits, []uint64{base}) {
		t.Fatalf("torn suffix %+v", log.commits)
	}
}

func TestGraphImagePreSnapshotSuffix(t *testing.T) {
	e, path, base := checkpointGraph(t)
	prefix := e.checkpointPointLocked()
	data, err := encodeStateSized(e.state, estimateStateSize(e.state))
	if err != nil {
		t.Fatal(err)
	}
	tail := imageEdge(t, e, 3)
	if err := e.publishCheckpointLocked(memorySnapshot(data), &prefix); err != nil {
		t.Fatal(err)
	}
	r := coordinationEngine(t, path)
	if r.graphImage.start != prefix.offset {
		t.Fatalf("resume %d, want %d", r.graphImage.start, prefix.offset)
	}
	log := new(edgeReplayLog)
	r.SetGraphRecoveryTarget("rows", log)
	if !reflect.DeepEqual(log.commits, []uint64{base, tail}) {
		t.Fatal(log.commits)
	}
}

func TestGraphImageDenseDirectory(t *testing.T) {
	dir, err := newReverseDirectory(1 << 20)
	if err != nil {
		t.Fatal(err)
	}
	defer dir.close()
	c := &persistedCollection{Records: make(map[string]*recordValue)}
	for i := 0; i < 4096; i++ {
		c.Records[string(rune(i))] = nil
	}
	e := Engine{reverseDir: dir, state: &persistedState{NextGraphNodeID: 20000, Collections: map[string]*persistedCollection{"c": c}}}
	e.prepareDenseDirectory()
	if dir.dense != nil {
		t.Fatal("sparse directory allocated")
	}
	e.state.NextGraphNodeID = 4097
	e.prepareDenseDirectory()
	if len(dir.dense) != 4096 {
		t.Fatal(len(dir.dense))
	}
	for _, id := range []uint64{1, 4096, 4097, 20000} {
		if _, ok := dir.get(id); ok {
			t.Fatal("phantom entry")
		}
		want := reverseEntry{collectionID: id}
		if err := dir.put(id, want); err != nil {
			t.Fatal(err)
		}
		if got, _ := dir.get(id); got != want {
			t.Fatal(got)
		}
	}
}
