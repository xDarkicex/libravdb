package singlefile

import (
	"bytes"
	"encoding/gob"
	"errors"
	"hash/crc32"
	"sort"
	"sync"
	"time"

	"github.com/xDarkicex/libravdb/internal/storage"
)

// A history page lives immediately after its immutable packed WAL interval.
// Offsets are absolute, so later promotions never rewrite old pages. The
// optional directory chunk is skipped by ordinary recovery and older readers.
type historyPage struct {
	Start, Offset, End int64
	First, Last        commitEntry
	CRC                uint32
	Keys               [4]uint64
}
type historyKey struct{ Collection, ID string }
type historyRef struct {
	LSN, Version uint64
	Offset       int64 // negative for a deletion
}
type historyBlock struct {
	Commits []commitEntry
	Rows    map[historyKey][]historyRef
}
type historyIndex struct {
	pages   []historyPage
	cache   sync.Map
	tail    sync.Mutex
	through int64
	suffix  *historyBlock
}

func (p historyPage) mightContain(id string) bool {
	h := crc32.Checksum([]byte(id), castagnoli)
	return p.Keys[(h>>6)&3]&(1<<(h&63)) != 0
}

// Index only complete transactions. Unrecognized encodings (in particular
// repeat anchors) retain the ordinary replay path. No value is inflated here.
func indexHistory(raw []byte, start int64, frontier uint64, version func(historyKey) (uint64, error)) (*historyBlock, error) {
	b := &historyBlock{Rows: make(map[historyKey][]historyRef)}
	var pending []historyKey
	var tx uint64
	for len(raw) > 0 {
		if len(raw) < 16 {
			return nil, ErrPageCorrupt
		}
		h := decodeChunkHeader(raw)
		if h.Magic != chunkMagic || int64(h.PayloadLen) > int64(len(raw)-16) {
			return nil, ErrPageCorrupt
		}
		n := 16 + int(h.PayloadLen)
		frame, off := raw[:n], start
		raw, start = raw[n:], start+int64(n)
		if h.Kind == directoryChunk || h.Kind == chunkPagedRun {
			continue
		}
		if h.Kind != chunkTypeWAL || n < 56 || crc32.Checksum(frame[16:], castagnoli) != h.Checksum {
			return nil, ErrPageCorrupt
		}
		wh := decodeWALHeader(frame[16:])
		body := frame[56:]
		if int(wh.PayloadLen) != len(body) || crc32.Checksum(body, castagnoli) != wh.Checksum {
			return nil, ErrPageCorrupt
		}
		if wh.RecordType == recordTypeTxBegin {
			if tx != 0 {
				return nil, nil
			}
			tx = wh.TxID
		}
		if tx == 0 || tx != wh.TxID {
			return nil, nil
		}
		var key historyKey
		switch wh.RecordType {
		case recordTypeTxCommit:
			c, ok := decodeTxCommitPayload(body)
			if !ok || c.Timestamp <= 0 {
				return nil, nil
			}
			b.Commits = append(b.Commits, commitEntry{LSN: wh.LSN, Timestamp: c.Timestamp})
			for i := len(pending) - 1; i >= 0; i-- {
				refs := b.Rows[pending[i]]
				for j := len(refs) - 1; j >= 0 && refs[j].LSN == 0; j-- {
					refs[j].LSN = wh.LSN
				}
			}
			pending = pending[:0]
			tx = 0
			continue
		case recordTypeTxAbort, recordTypeGraphVertexLabel:
			return nil, nil
		case recordTypeRecordPut:
			k, id, err := deltaIdentity(body)
			if err != nil || id == nil {
				return nil, err
			}
			key = historyKey{k.collection, k.id}
		case recordTypeRecordDelete:
			p, err := decodeRecordDeletePayloadBinary(body)
			if err != nil {
				return nil, err
			}
			key = historyKey(p)
			off = -off
		default:
			continue
		}
		pending = append(pending, key)
		b.Rows[key] = append(b.Rows[key], historyRef{Offset: off})
	}
	if tx != 0 || len(b.Commits) == 0 || b.Commits[len(b.Commits)-1].LSN != frontier {
		return nil, nil
	}
	for k, refs := range b.Rows {
		v, err := version(k)
		if err != nil {
			return nil, err
		}
		for i := len(refs) - 1; i >= 0; i-- {
			if refs[i].Offset > 0 {
				if v == 0 {
					return nil, nil
				}
				refs[i].Version = v
				v--
			}
		}
	}
	return b, nil
}

func (d *demandView) versionForHistory(k historyKey) (uint64, error) {
	v, _, err := d.runLookup(k.Collection, k.ID)
	return v.Version, err
}

func (d *demandView) packHistory(wal []byte, start int64) ([]byte, error) {
	r := d.directories[0]
	b, err := indexHistory(wal, start, r.LSN, d.versionForHistory)
	if err != nil || b == nil {
		r.History = nil
		return nil, err
	}
	var buf bytes.Buffer
	if err = gob.NewEncoder(&buf).Encode(b); err != nil {
		return nil, err
	}
	p := historyPage{Start: start, Offset: start + int64(len(wal)), First: b.Commits[0], Last: b.Commits[len(b.Commits)-1], CRC: crc32.Checksum(buf.Bytes(), castagnoli)}
	p.End = p.Offset + 16 + int64(buf.Len())
	for k := range b.Rows {
		h := crc32.Checksum([]byte(k.ID), castagnoli)
		p.Keys[(h>>6)&3] |= 1 << (h & 63)
	}
	r.History = append(r.History, p)
	return buf.Bytes(), nil
}

func (e *Engine) historyBlockLocked(p historyPage) (*historyBlock, error) {
	idx := &e.demand.history
	if b, ok := idx.cache.Load(p.Offset); ok {
		return b.(*historyBlock), nil
	}
	if p.Offset < p.Start || p.End <= p.Offset+16 || p.End > e.walAppliedOffset || p.End-p.Offset > 64<<20 {
		return nil, ErrPageCorrupt
	}
	raw := make([]byte, p.End-p.Offset-16)
	if _, err := e.file.ReadAt(raw, p.Offset+16); err != nil {
		return nil, err
	}
	b := new(historyBlock)
	if crc32.Checksum(raw, castagnoli) != p.CRC || gob.NewDecoder(bytes.NewReader(raw)).Decode(b) != nil || len(b.Commits) == 0 || b.Commits[0] != p.First || b.Commits[len(b.Commits)-1] != p.Last {
		return nil, ErrPageCorrupt
	}
	v, _ := idx.cache.LoadOrStore(p.Offset, b)
	return v.(*historyBlock), nil
}

// Only the small unsealed suffix needs a transient index. The engine read
// lock stabilizes the descriptor and frontier across concurrent appends.
func (e *Engine) historyTailLocked() (*historyBlock, bool, error) {
	d := e.demand
	idx := &d.history
	start := d.end()
	if n := len(idx.pages); n > 0 {
		start = idx.pages[n-1].End
	}
	// Skip the sealed live directory itself when the index reaches it.
	if start == d.seal.Offset {
		start = d.seal.End
	}
	size := e.walAppliedOffset - start
	if size < 0 || size > 16<<20 {
		return nil, false, nil
	}
	idx.tail.Lock()
	defer idx.tail.Unlock()
	if idx.through == e.walAppliedOffset {
		return idx.suffix, true, nil
	}
	raw := make([]byte, size)
	if _, err := e.file.ReadAt(raw, start); err != nil {
		return nil, false, err
	}
	b, err := indexHistory(raw, start, e.lastLSN.Load(), func(k historyKey) (uint64, error) {
		c := e.state.Collections[k.Collection]
		if c == nil {
			return 0, ErrPageCorrupt
		}
		if r := c.Records[k.ID]; r != nil {
			return r.Version, nil
		}
		return d.versionForHistory(k)
	})
	if err != nil {
		return nil, false, err
	}
	if b == nil {
		last := d.LSN
		if n := len(idx.pages); n > 0 {
			last = idx.pages[n-1].Last.LSN
		}
		if e.lastLSN.Load() != last {
			return nil, false, nil
		}
	}
	idx.through, idx.suffix = e.walAppliedOffset, b
	return b, true, nil
}

func (e *Engine) historyLookupLocked(k historyKey, lsn uint64, dst *storage.TemporalRecord) (bool, bool, error) {
	d := e.demand
	if d == nil || lsn < e.oldestRetainedLSN || e.closed.Load() {
		return false, false, nil
	}
	if c := e.state.Collections[k.Collection]; c == nil || c.Deleted {
		return false, false, nil
	}
	if lsn < d.LSN {
		return d.snapshotRow(k, lsn, dst)
	}
	if e.oldestRetainedLSN != 0 {
		return false, false, nil
	}
	pages := d.history.pages
	var b *historyBlock
	var err error
	if len(pages) == 0 || lsn > pages[len(pages)-1].Last.LSN {
		var ok bool
		b, ok, err = e.historyTailLocked()
		if !ok || err != nil {
			return false, err != nil, err
		}
	}
	// Skip all intervals newer than the requested snapshot. Check the
	// transient suffix first, then only candidate pages in descending order.
	upper := sort.Search(len(pages), func(i int) bool { return pages[i].First.LSN > lsn })
	for i := upper; i >= 0; i-- {
		if i < upper {
			p := pages[i]
			if !p.mightContain(k.ID) {
				continue
			}
			b, err = e.historyBlockLocked(p)
			if err != nil {
				return false, true, err
			}
		}
		if b == nil {
			continue
		}
		refs := b.Rows[k]
		j := sort.Search(len(refs), func(i int) bool { return refs[i].LSN > lsn })
		if j == 0 {
			continue
		}
		ref := refs[j-1]
		if ref.Offset < 0 {
			return false, true, nil
		}
		if dst == nil {
			return true, true, nil
		}
		raw, err := e.readChunkAtKind(uint64(ref.Offset), chunkTypeWAL)
		if err != nil {
			return false, true, errors.Join(ErrPageCorrupt, err)
		}
		rec, err := decodeWALRecord(raw)
		if err != nil || rec.Header.RecordType != recordTypeRecordPut {
			return false, true, ErrPageCorrupt
		}
		p, err := decodeRecordPutPayloadBinary(rec.Payload)
		if err != nil || p.ID != k.ID || p.Collection != k.Collection {
			return false, true, ErrPageCorrupt
		}
		*dst = storage.TemporalRecord{ID: k.ID, Vector: p.Vector, Metadata: p.Metadata, Version: ref.Version, Ordinal: p.Ordinal}
		return true, true, nil
	}
	if len(pages) > 0 && pages[0].Start != d.end() {
		return false, false, nil
	}
	return d.baseTemporalRow(k, dst)
}

func (d *demandView) baseTemporalRow(k historyKey, dst *storage.TemporalRecord) (bool, bool, error) {
	row, err := d.baseLookup(k.Collection, k.ID)
	if errors.Is(err, storage.ErrRecordNotFound) {
		return false, true, nil
	}
	if err != nil {
		return false, true, err
	}
	if dst != nil {
		*dst = storage.TemporalRecord{ID: k.ID, Vector: row.readVector(), Metadata: row.readMetadata(), Ordinal: row.Ordinal, Version: row.Version}
	}
	return true, true, nil
}

func (e *Engine) pagedCommit(lsn uint64, at *time.Time) (commitEntry, bool, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	d := e.demand
	if d == nil || e.closed.Load() || e.oldestRetainedLSN != 0 {
		return commitEntry{}, false, nil
	}
	after := func(c commitEntry) bool {
		if at != nil {
			return time.Unix(0, c.Timestamp).After(*at)
		}
		return c.LSN > lsn
	}
	if after(d.Last) {
		c, ok, err := d.snapshotCommit(after)
		return c, ok && (at != nil || c.LSN == lsn), err
	}
	pages := d.history.pages
	var b *historyBlock
	var err error
	if len(pages) == 0 || !after(pages[len(pages)-1].Last) {
		var ok bool
		b, ok, err = e.historyTailLocked()
		if !ok || err != nil {
			return commitEntry{}, false, err
		}
	}
	var c commitEntry
	if b == nil || after(b.Commits[0]) {
		i := sort.Search(len(pages), func(i int) bool { return after(pages[i].First) })
		if i == 0 {
			if len(pages) > 0 && pages[0].Start != d.end() {
				return commitEntry{}, false, nil
			}
			c = d.Last
			b = nil
		} else {
			b, err = e.historyBlockLocked(pages[i-1])
			if err != nil {
				return commitEntry{}, false, err
			}
		}
	}
	if b != nil {
		i := sort.Search(len(b.Commits), func(i int) bool { return after(b.Commits[i]) })
		if i == 0 {
			return commitEntry{}, false, nil
		}
		c = b.Commits[i-1]
	}
	return c, c.LSN != 0 && (at != nil || c.LSN == lsn), nil
}
