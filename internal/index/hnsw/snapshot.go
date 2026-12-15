package hnsw

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"hash/crc32"
	"io"
)

// Version 1 protects the configuration only. Database checkpoints also
// checksum the enclosing chunk and each individual serialized index.
const snapshotVersion = 2

// snapshotCursor never advances beyond the supplied image. Counts from
// the image are checked before they are used as sizes or array indices.
type snapshotCursor struct {
	data []byte
	err  error
}

func (s *snapshotCursor) take(n uint64) []byte {
	if n > uint64(len(s.data)) || s.err != nil {
		s.err = io.ErrUnexpectedEOF
		return nil
	}
	out := s.data[:n]
	s.data = s.data[n:]
	return out
}
func (s *snapshotCursor) u32() uint32 {
	b := s.take(4)
	if b == nil {
		return 0
	}
	return binary.LittleEndian.Uint32(b)
}
func (s *snapshotCursor) marker() byte {
	b := s.take(1)
	if b == nil {
		return 255
	}
	return b[0]
}

// validateSnapshot runs before any persistent allocation or publication.
// A level plus one distinguishes a live level-zero node from a vacant slot.
func (h *Index) validateSnapshot(ctx context.Context, data []byte) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if len(data) < 52 || !bytes.Equal(data[:8], HNSWMagicBytes) {
		return fmt.Errorf("invalid HNSW header")
	}
	le := binary.LittleEndian
	version := le.Uint32(data[8:])
	var sum uint32
	switch version {
	case FormatVersion:
		sum = crc32.ChecksumIEEE(data[24:32])
		sum = crc32.Update(sum, crc32.IEEETable, data[40:44])
		sum = crc32.Update(sum, crc32.IEEETable, data[48:52])
	case snapshotVersion:
		sum = crc32.ChecksumIEEE(data[24:])
	default:
		return fmt.Errorf("unsupported HNSW version %d", version)
	}
	if sum != le.Uint32(data[20:]) {
		return fmt.Errorf("invalid HNSW checksum")
	}
	if int(le.Uint32(data[24:])) != h.config.M ||
		int(le.Uint32(data[40:])) != h.config.Dimension || le.Uint32(data[44:]) != uint32(h.config.Metric) ||
		le.Uint32(data[36:]) != MaxLevel || int(le.Uint32(data[28:])) != h.config.EfConstruction ||
		int(le.Uint32(data[32:])) != h.config.EfSearch {
		return fmt.Errorf("incompatible HNSW configuration")
	}
	s := snapshotCursor{data: data[48:]}
	slots := s.u32()
	if slots > maxNodeCapacity || uint64(slots) > uint64(len(s.data)) {
		return fmt.Errorf("invalid node count %d", slots)
	}
	levels := make([]byte, slots)
	ids := make(map[string]struct{})
	var live, highest uint32
	for i := uint32(0); i < slots; i++ {
		if i%1024 == 0 && ctx.Err() != nil {
			return ctx.Err()
		}
		switch s.marker() {
		case 0:
			continue
		case 1:
		default:
			return fmt.Errorf("invalid marker for node %d", i)
		}
		if s.u32() != i {
			return fmt.Errorf("invalid ordinal at node %d", i)
		}
		id := s.take(uint64(s.u32()))
		if len(id) == 0 || uint64(len(id)) > h.config.idMapKeyBytes() {
			return fmt.Errorf("invalid ID at node %d", i)
		}
		if _, ok := ids[string(id)]; ok {
			return fmt.Errorf("duplicate ID at node %d", i)
		}
		ids[string(id)] = struct{}{}
		dim := s.u32()
		if int(dim) != h.config.Dimension {
			return fmt.Errorf("invalid dimension at node %d", i)
		}
		vec := s.take(uint64(dim) * 4)
		for len(vec) > 0 {
			if le.Uint32(vec)&0x7f800000 == 0x7f800000 {
				return fmt.Errorf("non-finite vector at node %d", i)
			}
			vec = vec[4:]
		}
		level := s.u32()
		if s.err != nil || level >= MaxLevel {
			return fmt.Errorf("invalid level at node %d", i)
		}
		levels[i] = byte(level + 1)
		highest = max(highest, level)
		live++
	}
	if s.u32() != live {
		return fmt.Errorf("inconsistent HNSW link count")
	}

	for i, n := range levels {
		if n == 0 {
			continue
		}
		if i%1024 == 0 && ctx.Err() != nil {
			return ctx.Err()
		}
		if s.u32() != uint32(i) || s.u32() != uint32(n) {
			return fmt.Errorf("invalid link table at node %d", i)
		}
		for level := 0; level < int(n); level++ {
			if s.u32() != uint32(level) {
				return fmt.Errorf("invalid link level at node %d", i)
			}
			count := s.u32()
			if count > uint32(linkArrayCapacity(h.config.M, level)) {
				return fmt.Errorf("excess links at node %d", i)
			}

			for range count {
				target := s.u32()
				if target >= slots || int(levels[target]) <= level {
					return fmt.Errorf("invalid link %d to %d", i, target)
				}

			}
		}
	}
	marker := s.marker()
	if live == 0 {
		if marker != 0 {
			return fmt.Errorf("unexpected entry point")
		}
	} else {
		ep := s.u32()
		if marker != 1 || ep >= slots || uint32(levels[ep]) != highest+1 {
			return fmt.Errorf("invalid HNSW entry point")
		}
	}
	if s.err != nil {
		return s.err
	}
	if len(s.data) != 0 {
		return fmt.Errorf("trailing HNSW data")
	}
	return nil
}
