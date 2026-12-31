package singlefile

import (
	"encoding/binary"
	"fmt"
	"hash/crc32"
	"io"
	"math"
	"os"
	"path/filepath"

	"github.com/xDarkicex/libravdb/internal/util"
)

// Version 6 adds a snapshot-only envelope. The distinct magic implies kind
// and version, leaving room for CRC32C and a uint64 length in the same 16
// bytes. Payload and catalog offsets are unchanged. Small snapshots still
// use the old framing, including when a version 6 database shrinks.
const (
	streamVersion          = 6
	streamMagic     uint32 = 0x3653564c // LVS6
	streamThreshold        = 3 << 30
	streamBuffer           = 4 << 20
)

func snapshotHeader(size uint64, checksum uint32) (h [16]byte) {
	le := binary.LittleEndian
	if size > math.MaxUint32 {
		le.PutUint32(h[:], streamMagic)
		le.PutUint32(h[4:], checksum)
		le.PutUint64(h[8:], size)
	} else {
		le.PutUint32(h[:], chunkMagic)
		le.PutUint16(h[4:], chunkTypeSnapshot)
		le.PutUint16(h[6:], formatVersion)
		le.PutUint32(h[8:], uint32(size))
		le.PutUint32(h[12:], checksum)
	}
	return
}

// Large images are spooled before publication so a failed encode cannot
// leave a partial chunk in front of later WAL. A fresh section reader lets
// compaction reuse the same image without a second encode.
type snapshotImage struct {
	buffers  checkpointBuffers
	layout   snapshotLayout // populated only for synchronous auto-compaction
	data     []byte
	spool    *os.File
	size     uint64
	checksum uint32
}

func memorySnapshot(data []byte) *snapshotImage {
	return &snapshotImage{data: data, size: uint64(len(data)), checksum: crc32.Checksum(data, castagnoli)}
}

func (s *snapshotImage) close() {
	s.buffers.release()
	if s.spool != nil {
		s.spool.Close()
		os.Remove(s.spool.Name())
	}
}

func (s *snapshotImage) flush(enc *util.BinaryEncoder) error {
	if s == nil || len(enc.Buf) < streamBuffer {
		return nil
	}
	if err := s.push(enc.Buf); err != nil {
		return err
	}
	enc.Buf = enc.Buf[:0]
	return nil
}

func (s *snapshotImage) push(buf []byte) error {
	if uint64(len(buf)) > maxSnapshotSize-s.size {
		return fmt.Errorf("snapshot exceeds file address range")
	}
	if err := writeFull(s.spool, buf); err != nil {
		return err
	}
	s.checksum = crc32.Update(s.checksum, castagnoli, buf)
	s.size += uint64(len(buf))
	return nil
}

func streamSnapshot(path string, state *persistedState) (*snapshotImage, error) {
	f, err := os.CreateTemp(filepath.Dir(path), ".libra-snapshot-*")
	if err != nil {
		return nil, err
	}
	s := &snapshotImage{spool: f}
	// Inline v9 records avoid v10's 31-bit page addresses and 32-bit
	// directory extents. Flush only at complete encoding boundaries.
	enc := &util.BinaryEncoder{Buf: make([]byte, 0, streamBuffer)}
	tail, err := encodeDirectoryTo(state, enc, nil, s)
	if err == nil {
		err = s.push(tail)
	}
	if err != nil {
		s.close()
		return nil, err
	}
	return s, nil
}

func encodeDiskSnapshot(path string, state *persistedState, layout snapshotLayout) (*snapshotImage, error) {
	estimate := estimateStateSize(state)
	if estimate >= streamThreshold {
		return streamSnapshot(path, state)
	}
	var buffers checkpointBuffers
	data, err := encodeIndexedState(state, &util.BinaryEncoder{Buf: buffers.reserve(estimate)}, layout)
	if err != nil {
		buffers.release()
		return nil, err
	}
	image := memorySnapshot(data)
	image.buffers = buffers
	return image, nil
}

func (s *snapshotImage) writePayload(f *os.File, off int64) error {
	if s.spool == nil {
		return writeFullAt(f, s.data, off)
	}
	// Check the bytes read back from scratch storage before publication.
	digest := crc32.New(castagnoli)
	dst := io.MultiWriter(io.NewOffsetWriter(f, off), digest)
	n, err := io.CopyBuffer(dst, io.NewSectionReader(s.spool, 0, int64(s.size)), make([]byte, streamBuffer))
	if err != nil {
		return err
	}
	if uint64(n) != s.size {
		return io.ErrUnexpectedEOF
	}
	if digest.Sum32() != s.checksum {
		return fmt.Errorf("snapshot checksum changed during staging")
	}
	return nil
}

func (s *snapshotImage) writeAt(f *os.File, off int64, staged bool) error {
	if off < 0 || off > math.MaxInt64-16 || s.size > uint64(math.MaxInt64-16-off) || s.size == 0 {
		return fmt.Errorf("invalid snapshot extent at %d length %d", off, s.size)
	}
	if s.spool == nil && uint64(len(s.data)) != s.size {
		return fmt.Errorf("snapshot size mismatch")
	}
	h := snapshotHeader(s.size, s.checksum)
	if err := writeFullAt(f, h[:], off); err != nil {
		return err
	}
	if staged {
		return nil
	}
	return s.writePayload(f, off+16)
}

func (s *snapshotImage) setVersion(h *fileHeader) {
	if s.size > math.MaxUint32 {
		h.FormatVersion = streamVersion
	}
}
