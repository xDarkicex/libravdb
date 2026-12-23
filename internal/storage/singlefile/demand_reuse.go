package singlefile

import (
	"cmp"
	"os"
	"slices"
)

// Only payload bytes inside optional directory chunks participate. WAL,
// chunk headers, base pages and legacy unpinned generations are immutable.
type freeSlot struct {
	Owner, Offset int64
	Size          uint32
}
type reuseWrite struct {
	off  int64
	data []byte
}
type runAllocator struct {
	sealedEnd int64
	f         *os.File
	free      []freeSlot
	retired   []freeSlot
	writes    []reuseWrite
}

func (a *runAllocator) retire(owner, base int64, s extent) {
	if owner >= a.sealedEnd && owner != 0 && s.Size >= 64 {
		a.retired = append(a.retired, freeSlot{owner, base + int64(s.Off), s.Size})
	}
}

func (a *runAllocator) alloc(buf []byte, owner, base *int64, span *extent) error {
	if a.f == nil {
		return nil
	}
	best := -1
	for i, s := range a.free {
		if s.Size >= span.Size && (best < 0 || s.Size < a.free[best].Size) {
			best = i
		}
	}
	if best < 0 {
		return nil
	}
	s := &a.free[best]
	var hdr [24]byte
	if _, err := a.f.ReadAt(hdr[:], s.Owner); err != nil {
		return err
	}
	h := decodeChunkHeader(hdr[:16])
	if h.Magic != chunkMagic || h.Kind != directoryChunk || string(hdr[16:]) != directoryMagic || s.Offset < s.Owner+32 || s.Offset+int64(s.Size) > s.Owner+16+int64(h.PayloadLen) {
		return ErrPageCorrupt
	}
	a.writes = append(a.writes, reuseWrite{s.Offset, buf})
	*owner, *base, span.Off = s.Owner, s.Offset, 0
	s.Offset += int64(span.Size)
	s.Size -= span.Size
	return nil
}

func (a *runAllocator) finish() []freeSlot {
	all := append(a.free, a.retired...)
	slices.SortFunc(all, func(x, y freeSlot) int { return cmp.Compare(x.Offset, y.Offset) })
	out := all[:0]
	for _, s := range all {
		if s.Size < 64 {
			continue
		}
		if n := len(out); n > 0 && out[n-1].Owner == s.Owner && out[n-1].Offset+int64(out[n-1].Size) == s.Offset {
			out[n-1].Size += s.Size
		} else {
			out = append(out, s)
		}
	}
	return out
}

// Validate the persisted allocator against every live page before enabling
// reuse. An invalid inventory is equivalent to losing the optional hint.
func (r *runDirectory) validFree(start, end int64) bool {
	last := start
	for _, s := range r.Free {
		if s.Owner < start || s.Owner >= end || s.Offset < last || s.Offset > end-int64(s.Size) {
			return false
		}
		last = s.Offset + int64(s.Size)
	}
	clear := func(base int64, s extent) bool {
		off := base + int64(s.Off)
		i, _ := slices.BinarySearchFunc(r.Free, off, func(slot freeSlot, pos int64) int { return cmp.Compare(slot.Offset+int64(slot.Size), pos+1) })
		return i == len(r.Free) || r.Free[i].Offset >= off+int64(s.Size)
	}
	for _, c := range r.Collections {
		for _, p := range c.Pages {
			if !clear(p.Base, p.Span) {
				return false
			}
		}
	}
	for _, p := range r.GraphPages {
		if !clear(p.Base, p.Span) {
			return false
		}
	}
	return true
}
