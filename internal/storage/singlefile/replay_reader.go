package singlefile

import "os"

// replayReader batches adjacent frame reads without moving the shared file
// offset. Start buffering only after finding a WAL chunk so skipping large
// snapshots doesn't populate a buffer for each skipped header.
type replayReader struct {
	file  *os.File
	end   int64
	start int64
	buf   []byte
}

const replayWindow = 64 << 10

func (r *replayReader) read(p []byte, off int64, payload bool) error {
	if off >= r.start && off-r.start <= int64(len(r.buf)-len(p)) {
		copy(p, r.buf[off-r.start:])
		return nil
	}
	if len(p) >= replayWindow || (r.buf == nil && (!payload || r.end-off < replayWindow)) {
		_, err := r.file.ReadAt(p, off)
		return err
	}
	if r.buf == nil {
		r.buf = make([]byte, replayWindow)
	}
	r.start = off
	r.buf = r.buf[:min(r.end-off, replayWindow)]
	n, err := r.file.ReadAt(r.buf, off)
	r.buf = r.buf[:n]
	if n < len(p) {
		return err
	}
	copy(p, r.buf)
	return nil
}
