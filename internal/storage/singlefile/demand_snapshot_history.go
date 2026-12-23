package singlefile

import (
	"bytes"
	"encoding/binary"
	"encoding/gob"
	"errors"
	"hash/crc32"
	"runtime"
	"sort"

	"github.com/xDarkicex/libravdb/internal/storage"
	"github.com/xDarkicex/libravdb/internal/util"
)

// Snapshot locators point into the existing v9 directory within a v10
// snapshot. The optional index never stores a second copy of row payloads.
type versionLeaf struct {
	ID    string
	Begin uint64
	Span  extent
}
type versionLocator struct {
	ID                  string
	Begin, End, Version uint64
	Ordinal             uint32
	Payload             extent
}
type commitLeaf struct {
	First commitEntry
	Span  extent
}

func snapshotSpan(data []byte, start, end int) extent {
	return extent{uint32(start), uint32(end - start), crc32.Checksum(data[start:end], castagnoli)}
}

func (b *demandBuilder) snapshotHistory(s *persistedState, snapshot []byte, offsets map[uint64]int) bool {
	data := snapshot[pageHeader:]
	le := binary.LittleEndian
	// Directory starts after the value pages and their checksum table.
	start := int(le.Uint32(snapshot[1:])) + 8*int(le.Uint32(snapshot[5:]))
	start += 16 + 4 + 8*len(s.TombstonedGraphNodeIDs) + 4
	if start+16*len(s.CommitCatalog) > len(data) || start < 4 || int(le.Uint32(data[start-4:])) != len(s.CommitCatalog) {
		return false
	}
	for i := 0; i < len(s.CommitCatalog); i += 1024 {
		end := min(i+1024, len(s.CommitCatalog))
		b.root.CommitPages = append(b.root.CommitPages, commitLeaf{s.CommitCatalog[i], snapshotSpan(data, start+16*i, start+16*end)})
	}
	for name, c := range s.Collections {
		pc := b.root.Collections[name]
		off, ok := offsets[c.ID]
		if !ok {
			continue
		}
		created := make([]uint64, c.NextOrdinal)
		for _, r := range c.Records {
			if !r.Deleted {
				created[r.Ordinal] = r.CreatedLSN
			}
		}
		pc.CreatedPages = b.slots(created)
		dec := util.BinaryDecoder{Data: data, Off: off}
		count, err := dec.ReadUint32()
		if err != nil || int(count) != len(c.HistoricalVersions) {
			return false
		}
		var rows []versionLocator
		flush := func() bool {
			if len(rows) == 0 {
				return true
			}
			var buf bytes.Buffer
			if gob.NewEncoder(&buf).Encode(rows) != nil {
				return false
			}
			pc.Versions = append(pc.Versions, versionLeaf{rows[0].ID, rows[0].Begin, b.add(buf.Bytes())})
			rows = rows[:0]
			return true
		}
		for range count {
			id, err := dec.ReadString()
			if err != nil {
				return false
			}
			n, err := dec.ReadUint32()
			if err != nil || int(n) != len(c.HistoricalVersions[id]) {
				return false
			}
			for j, v := range c.HistoricalVersions[id] {
				dec.Off += 20 // BeginLSN, EndLSN and ordinal
				payload := dec.Off
				dim, err := dec.ReadUint32()
				if err != nil || int64(dim)*4 > int64(len(data)-dec.Off) {
					return false
				}
				dec.Off += 4 * int(dim)
				if dec.SkipMetadata() != nil {
					return false
				}
				rows = append(rows, versionLocator{id, v.BeginLSN, v.EndLSN, uint64(j + 1), v.Ordinal, snapshotSpan(data, payload, dec.Off)})
				if len(rows) == 128 && !flush() {
					return false
				}
			}
		}
		if !flush() {
			return false
		}
	}
	return true
}

func (d *demandView) snapshotCommit(after func(commitEntry) bool) (commitEntry, bool, error) {
	defer runtime.KeepAlive(d)
	leaves := d.CommitPages
	i := sort.Search(len(leaves), func(i int) bool { return after(leaves[i].First) })
	if i == 0 {
		return commitEntry{}, false, nil
	}
	data, err := d.checked(leaves[i-1].Span, true)
	if err != nil {
		return commitEntry{}, false, err
	}
	if len(data)%16 != 0 {
		return commitEntry{}, false, ErrPageCorrupt
	}
	entry := func(j int) commitEntry {
		raw := data[j*16:]
		return commitEntry{LSN: binary.LittleEndian.Uint64(raw), Timestamp: int64(binary.LittleEndian.Uint64(raw[8:]))}
	}
	j := sort.Search(len(data)/16, func(j int) bool { return after(entry(j)) })
	if j == 0 {
		return commitEntry{}, false, ErrPageCorrupt
	}
	return entry(j - 1), true, nil
}

func (d *demandView) snapshotRow(k historyKey, lsn uint64, dst *storage.TemporalRecord) (bool, bool, error) {
	defer runtime.KeepAlive(d)
	pc := d.Collections[k.Collection]
	if pc == nil || len(pc.CreatedPages) == 0 {
		return false, false, nil
	}
	after := func(id string, begin uint64) bool { return id > k.ID || id == k.ID && begin > lsn }
	i := sort.Search(len(pc.Versions), func(i int) bool { p := pc.Versions[i]; return after(p.ID, p.Begin) })
	if i > 0 {
		raw, err := d.checked(pc.Versions[i-1].Span, false)
		if err != nil {
			return false, true, err
		}
		var rows []versionLocator
		if gob.NewDecoder(bytes.NewReader(raw)).Decode(&rows) != nil {
			return false, true, ErrPageCorrupt
		}
		j := sort.Search(len(rows), func(j int) bool { return after(rows[j].ID, rows[j].Begin) })
		if j > 0 {
			v := rows[j-1]
			if v.ID == k.ID && (v.End == 0 || lsn < v.End) {
				if dst == nil {
					return true, true, nil
				}
				data, err := d.checked(v.Payload, true)
				if err != nil {
					return false, true, err
				}
				dec := util.BinaryDecoder{Data: data}
				vector, err := dec.ReadVector()
				if err != nil {
					return false, true, err
				}
				meta, err := dec.ReadMetadata()
				if err != nil {
					return false, true, err
				}
				*dst = storage.TemporalRecord{ID: k.ID, Ordinal: v.Ordinal, Version: v.Version, Vector: vector, Metadata: meta}
				return true, true, nil
			}
		}
	}
	r, err := d.basePrimary(k.Collection, k.ID)
	if errors.Is(err, storage.ErrRecordNotFound) {
		return false, true, nil
	}
	if err != nil {
		return false, true, err
	}
	created, err := d.slot(pc.CreatedPages, uint64(r.ordinal))
	if err != nil || created > lsn {
		return false, true, err
	}
	return d.baseTemporalRow(k, dst)
}
