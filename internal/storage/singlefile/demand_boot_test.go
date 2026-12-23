package singlefile

import (
	"bytes"
	"errors"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/xDarkicex/libravdb/internal/storage"
)

func TestDemandBootBinding(t *testing.T) {
	f, err := os.CreateTemp(t.TempDir(), "boot")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	d := &demandView{meta: metaPage{IndexOffset: 4096, IndexChecksum: 99, LastAppliedLSN: 42}, demandRoot: demandRoot{LSN: 42, GraphBytes: 256, Payload: make([]extent, 1024)}}
	for i := range d.Payload {
		d.Payload[i] = extent{Off: uint32(2 * i), Size: 2, CRC: uint32(i)}
	}
	data := d.bootChunk()
	if len(data) == 0 {
		t.Fatal("missing boot directory")
	}
	if _, err = f.WriteAt(data, d.end()); err != nil {
		t.Fatal(err)
	}
	seal := baseSeal{Base: 42, Offset: d.end() + int64(len(data))}
	hint := d.hint(seal.Offset)
	fresh := func() *demandView { return &demandView{meta: d.meta, seal: seal} }
	v := fresh()
	if !v.readBoot(f, hint) || !slices.Equal(v.Payload, d.Payload) || v.end() != d.end() {
		t.Fatal("boot round trip failed")
	}
	v = fresh()
	v.meta.IndexChecksum++
	if v.readBoot(f, hint) {
		t.Fatal("accepted a different index")
	}
	if fresh().readBoot(f, [40]byte{}) {
		t.Fatal("accepted lost hint")
	}
	data[len(data)-1] ^= 1
	if _, err = f.WriteAt(data, d.end()); err != nil {
		t.Fatal(err)
	}
	if fresh().readBoot(f, hint) {
		t.Fatal("accepted damaged directory")
	}
}

func TestPackWALStagedIntervals(t *testing.T) {
	e := feedEngine(t)
	start := e.walAppliedOffset
	for i := range 3 {
		_, err := e.CommitTxDurable(t.Context(), []storage.TxOperation{{Type: storage.TxOperationPut, Collection: "rows", ID: "a", Vector: []float32{float32(i + 1)}, Metadata: map[string]any{"body": strings.Repeat("abcdef", 16384)}}})
		if err != nil {
			t.Fatal(err)
		}
	}
	end := e.walAppliedOffset
	raw := make([]byte, end-start)
	if _, err := e.file.ReadAt(raw, start); err != nil {
		t.Fatal(err)
	}
	stage, err := stageInterval(e.file, start, end)
	if err != nil || len(stage) == 0 {
		t.Fatal("stage", err)
	}
	want, _, err := packWAL(raw)
	if err != nil {
		t.Fatal(err)
	}
	// Compare a combination of prepared intervals and an unstaged suffix
	// against an ordinary full pack. A bad staged copy must be disposable.
	for _, damage := range []bool{false, true} {
		copyStage := bytes.Clone(stage)
		if damage {
			copyStage[len(copyStage)-1] ^= 1
		}
		stream := bytes.Join([][]byte{raw, stage, raw, copyStage, raw}, nil)
		got, changed, err := collectIntervals(stream)
		if err != nil || !changed || !bytes.Equal(got, bytes.Repeat(want, 3)) {
			t.Fatal("different packed frames", err)
		}
		stream[len(raw)-1] ^= 1
		if _, _, err = collectIntervals(stream); !errors.Is(err, ErrPageCorrupt) {
			t.Fatal("masked corrupt source", err)
		}
	}
}
