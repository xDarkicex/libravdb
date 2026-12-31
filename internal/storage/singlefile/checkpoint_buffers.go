package singlefile

import (
	"encoding/binary"
	"hash/crc32"
	"io"
	"log"
	"os"
	"unsafe"

	"github.com/xDarkicex/memory"
)

// Only bytes and numeric columns live in arenas. A checkpoint owns them until the last
// synchronous file write, including on publication and compaction failures.
type checkpointBuffers struct {
	arenas []*memory.Arena
}

func (s *checkpointBuffers) release() {
	for _, a := range s.arenas {
		if err := a.Free(); err != nil {
			log.Printf("singlefile: free checkpoint buffer: %v", err)
		}
	}
	s.arenas = nil
}

// Return empty capacity. Do not expose uninitialized bytes to the writer.
// Small buffers avoid mmap overhead. Mapping failure retains the heap path.
func (s *checkpointBuffers) reserve(n int) []byte {
	return reserveColumn[byte](s, n)
}

func reserveColumn[T byte | uint32 | uint64](s *checkpointBuffers, n int) []T {
	size := uint64(n) * uint64(unsafe.Sizeof(*new(T)))
	if s == nil || size < 64<<10 {
		return make([]T, 0, n)
	}
	a, err := memory.NewArena(size, 64)
	if err != nil {
		return make([]T, 0, n)
	}
	s.arenas = append(s.arenas, a)
	buf, err := memory.ArenaSliceUninitialized[T](a, n)
	if err != nil {
		return make([]T, 0, n)
	}
	return buf
}

// The wire payload is contiguous on disk. Keep its existing sections intact
// in memory, with one CRC over the concatenation in file order.
type checkpointParts struct {
	parts [][]byte
	size  int
	crc   uint32
}

func (p *checkpointParts) push(data []byte) {
	if len(data) == 0 {
		return
	}
	p.parts = append(p.parts, data)
	p.size += len(data)
	p.crc = crc32.Update(p.crc, castagnoli, data)
}

func (p *checkpointParts) writeAt(file *os.File, off int64) error {
	for _, data := range p.parts {
		if err := writeFullAt(file, data, off); err != nil {
			return err
		}
		off += int64(len(data))
	}
	return nil
}

func indexHeader(count int) []byte {
	buf := make([]byte, 0, 12)
	buf = binary.LittleEndian.AppendUint32(buf, indexBlockMagic)
	buf = binary.LittleEndian.AppendUint16(buf, indexBlockVersion)
	buf = binary.LittleEndian.AppendUint16(buf, 0)
	return binary.LittleEndian.AppendUint32(buf, uint32(count))
}

func entryHeader(e indexBlockEntry, size int) []byte {
	buf := make([]byte, 0, entryHeaderSize+len(e.name))
	buf = binary.LittleEndian.AppendUint16(buf, uint16(len(e.name)))
	buf = append(buf, e.name...)
	buf = append(buf, e.indexType)
	buf = binary.LittleEndian.AppendUint16(buf, e.indexVersion)
	buf = binary.LittleEndian.AppendUint64(buf, e.appliedLSN)
	return binary.LittleEndian.AppendUint32(buf, uint32(size))
}

func indexParts(entries []indexBlockEntry, demand *checkpointParts) checkpointParts {
	var block checkpointParts
	count := len(entries)
	if demand != nil {
		count++
	}
	if count == 0 {
		return block
	}
	block.push(indexHeader(count))
	for _, e := range entries {
		block.push(entryHeader(e, len(e.payload)))
		block.push(e.payload)
		block.push(binary.LittleEndian.AppendUint32(nil, e.payloadChecksum))
	}
	if demand != nil {
		block.push(entryHeader(indexBlockEntry{indexType: demandType, indexVersion: 1}, demand.size))
		for _, part := range demand.parts {
			block.push(part)
		}
		block.push(binary.LittleEndian.AppendUint32(nil, demand.crc))
	}
	return block
}

func (e *Engine) appendIndex(block checkpointParts) (uint64, error) {
	if err := checkChunkSize(chunkTypeIndex, uint64(block.size)); err != nil {
		return 0, err
	}
	off, err := e.file.Seek(0, io.SeekEnd)
	if err != nil {
		return 0, err
	}
	var hdr [16]byte
	binary.LittleEndian.PutUint32(hdr[:], chunkMagic)
	binary.LittleEndian.PutUint16(hdr[4:], chunkTypeIndex)
	binary.LittleEndian.PutUint16(hdr[6:], formatVersion)
	binary.LittleEndian.PutUint32(hdr[8:], uint32(block.size))
	binary.LittleEndian.PutUint32(hdr[12:], block.crc)
	if err := writeFull(e.file, hdr[:]); err != nil {
		return 0, err
	}
	for _, part := range block.parts {
		if err := writeFull(e.file, part); err != nil {
			return 0, err
		}
	}
	return uint64(off), nil
}
