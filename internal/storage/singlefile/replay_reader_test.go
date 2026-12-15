package singlefile

import (
	"bytes"
	"errors"
	"io"
	"os"
	"testing"
)

func TestReplayReaderWindows(t *testing.T) {
	f, err := os.CreateTemp(t.TempDir(), "frames")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	data := make([]byte, 6*replayWindow+37)
	for i := range data {
		data[i] = byte(i*17 + i/251)
	}
	if _, err := f.Write(data); err != nil {
		t.Fatal(err)
	}
	r := replayReader{file: f, end: int64(len(data))}
	for _, tc := range []struct {
		offset, size int
		payload      bool
	}{
		{0, 16, false},
		{16, 40, true},
		{56, 16, false},
		{replayWindow + 8, 16, false},
		{replayWindow + 24, replayWindow + 13, true},
		{6 * replayWindow, 16, false},
		{6*replayWindow + 16, 21, true},
	} {
		got := make([]byte, tc.size)
		if err := r.read(got, int64(tc.offset), tc.payload); err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(got, data[tc.offset:tc.offset+tc.size]) {
			t.Fatalf("incorrect bytes at %d", tc.offset)
		}
		if tc.offset == 0 && r.buf != nil {
			t.Fatal("buffer allocated before WAL payload")
		}
	}
	if err := r.read(make([]byte, 16), r.end-8, false); !errors.Is(err, io.EOF) {
		t.Fatalf("read past captured file end: %v", err)
	}
	r = replayReader{file: f, end: int64(len(data))}
	if err := f.Truncate(32); err != nil {
		t.Fatal(err)
	}
	if err := r.read(make([]byte, 40), 16, true); !errors.Is(err, io.EOF) {
		t.Fatalf("short read: %v", err)
	}
}

func BenchmarkReplaySmallFrames(b *testing.B) {
	f, err := os.CreateTemp(b.TempDir(), "wal")
	if err != nil {
		b.Fatal(err)
	}
	defer f.Close()
	e := &Engine{file: f}
	defer func() {
		if e.walWriteArena != nil {
			if err := e.walWriteArena.Free(); err != nil {
				b.Error(err)
			}
		}
	}()
	const n = 4096
	frames := make([]walRecord, 0, n*2)
	for i := uint64(1); i <= n; i++ {
		frames = append(frames, newFrame(recordTypeTxBegin, 2*i-1, i, 0, encodedPayload{}), newFrame(recordTypeTxAbort, 2*i, i, 2*i-1, encodedPayload{}))
	}
	if _, err := e.appendTransactionLocked(frames); err != nil {
		b.Fatal(err)
	}
	for b.Loop() {
		reader := &Engine{file: f}
		if err := reader.replayWALFrom(0, 0); err != nil {
			b.Fatal(err)
		}
		if reader.discardedTxs != n {
			b.Fatal(reader.discardedTxs)
		}
	}
}
