package singlefile

import (
	"bytes"
	"errors"
	"math"
	"strings"
	"testing"

	"github.com/xDarkicex/libravdb/internal/storage"
)

func TestDeltaRetentionAnchor(t *testing.T) {
	e := feedEngine(t)
	start := e.walAppliedOffset
	base := e.lastLSN.Load()
	var commits []uint64
	for i := range 4 {
		_, err := e.CommitTxDurable(t.Context(), []storage.TxOperation{{Type: storage.TxOperationPut, Collection: "rows", ID: "a", Vector: []float32{float32(i + 1)}, Metadata: map[string]any{"v": strings.Repeat("data", 4096)}}})
		if err != nil {
			t.Fatal(err)
		}
		commits = append(commits, e.lastLSN.Load())
	}
	raw := make([]byte, e.walAppliedOffset-start)
	if _, err := e.file.ReadAt(raw, start); err != nil {
		t.Fatal(err)
	}
	compressed, changed, err := packWAL(raw)
	if err != nil || !changed {
		t.Fatalf("packing failed %v", err)
	}
	for _, src := range [][]byte{raw, compressed} {
		folded, floor, err := foldDelta(src, base, commits[3], commits[1], math.MaxInt64)
		if err != nil || floor != commits[1] || len(folded) >= len(src) {
			t.Fatalf("bad delta %d -> %d at %d: %v", len(src), len(folded), floor, err)
		}
		i := 0
		for len(folded) > 0 {
			record, rest, err := nextGraphFrame(folded)
			if err != nil {
				t.Fatal(err)
			}
			folded = rest
			if record.Header.RecordType != recordTypeRecordPut {
				continue
			}
			p, err := decodeRecordPutPayloadBinary(record.Payload)
			if err != nil || p.ID != "a" || p.Collection != "rows" {
				t.Fatal("lost identity", err)
			}
			if i == 0 {
				if len(p.Vector) != 0 || len(p.Metadata) != 0 {
					t.Fatal("expired payload retained")
				}
			} else if len(p.Vector) != 1 || p.Vector[0] != float32(i+1) || p.Metadata["v"] != strings.Repeat("data", 4096) {
				t.Fatal("lost retained history", i)
			}
			i++
		}
		if i != 4 {
			t.Fatal("lost version transitions")
		}
		if _, floor, err := foldDelta(src, base, commits[3], 0, 0); err != nil || floor != 0 {
			t.Fatal("pruned unexpired history")
		}
		for _, bad := range [][]byte{src[:len(src)-1], bytes.Clone(src)} {
			if len(bad) == len(src) {
				bad[len(src)/2] ^= 128
			}
			if _, _, err := foldDelta(bad, base, commits[3], 0, math.MaxInt64); !errors.Is(err, ErrPageCorrupt) {
				t.Fatal("accepted damaged delta", err)
			}
		}
	}
}

func TestDeltaHeaderAndAllocator(t *testing.T) {
	e := feedEngine(t)
	h, err := e.readHeader()
	if err != nil {
		t.Fatal(err)
	}
	h.FormatVersion = sealedVersion
	h.Seal = baseSeal{Base: 1, Floor: 4, Offset: 300, End: 500}
	data := encodeHeader(h, make([]byte, pageSize))
	if _, err = e.file.WriteAt(data, 0); err != nil {
		t.Fatal(err)
	}
	got, err := e.readHeader()
	if err != nil || got.Seal != h.Seal {
		t.Fatal("invalid seal", err)
	}
	data[108] ^= 1
	if _, err = e.file.WriteAt(data, 0); err != nil {
		t.Fatal(err)
	}
	if _, err = e.readHeader(); !errors.Is(err, ErrPageCorrupt) {
		t.Fatal("accepted damaged floor")
	}
	var a runAllocator
	a.sealedEnd = h.Seal.End
	a.retire(h.Seal.Offset, 350, extent{Size: 100})
	if len(a.retired) > 0 {
		t.Fatal("base was retired")
	}
	a.retire(h.Seal.End, 560, extent{Size: 100})
	if len(a.retired) != 1 {
		t.Fatal("suffix was not retired")
	}
}

func TestDeltaRepeatFallsBack(t *testing.T) {
	if k, id, err := deltaIdentity([]byte{repeatPutVersion}); err != nil || k != (deltaKey{}) || id != nil {
		t.Fatal("accepted repeat anchor")
	}
}

func TestHistorySealFloor(t *testing.T) {
	for _, floor := range []uint64{0, 2, 9, 11} {
		seal := baseSeal{Base: 9, Floor: floor, Offset: 512, End: 1024}
		var data [136]byte
		seal.encode(data[:])
		var got baseSeal
		if !got.decode(data[:], true) || got != seal {
			t.Fatal("lost floor", floor)
		}
		if got.decode(data[:], false) != (floor > seal.Base) {
			t.Fatal("changed v4 rules", floor)
		}
		data[116] ^= 1
		if got.decode(data[:], true) {
			t.Fatal("accepted damaged seal")
		}
	}
}
