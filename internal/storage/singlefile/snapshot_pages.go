package singlefile

import (
	"encoding/binary"
	"fmt"
	"hash/crc32"
	"log"
	"maps"
	"math"
	"runtime"
	"slices"
	"sync"

	"github.com/xDarkicex/libravdb/internal/util"
)

// v10: version, payload length, page count, packed pages, (end, CRC32C)
// per page, then the v9 directory and catalog tail. A high bit in place of
// the vector count denotes a relative byte address. Each page ends on a
// record boundary so oversized values need no overflow-chain traversal.
const (
	pageCodec       byte   = 10
	payloadPageSize        = 64 << 10
	pageAddress     uint32 = 1 << 31
	pageHeader             = 9
)

// Keep the sort order from the snapshot until its page directory is built.
// History offsets are relative to the payload following pageHeader.
type snapshotLayout map[*persistedCollection]collectionLayout
type collectionLayout struct {
	ids     []string
	history int
}

type pageWriter struct {
	layout snapshotLayout
	data   *util.BinaryEncoder
	ends   []uint32
	start  int
	next   uint32
}

func encodePagedState(state *persistedState, enc *util.BinaryEncoder, layout snapshotLayout) ([]byte, error) {
	enc.AppendByte(pageCodec)
	enc.WriteUint64(0)
	// Write directly into the final image. The directory pass walks the
	// same sorted IDs and reads each slot length from the sealed payload.
	if layout == nil {
		layout = make(snapshotLayout)
	}
	w := pageWriter{data: enc, start: pageHeader, layout: layout}
	for _, name := range slices.Sorted(maps.Keys(state.Collections)) {
		c := state.Collections[name]
		ids := sortedRecordIDs(c)
		layout[c] = collectionLayout{ids: ids}
		for _, id := range ids {
			r := c.record(id, &recordValue{})
			if r.externalPayload() {
				if err := w.slot(r); err != nil {
					return nil, err
				}
			}
		}
	}
	// Only payload offsets carry the high-bit tag. The directory can
	// extend past 2 GiB, but splitPages requires the payload to fit 31 bits.
	if uint64(len(enc.Buf)-pageHeader) >= uint64(pageAddress) {
		clear(layout)
		enc.Buf = enc.Buf[:0]
		return encodeDirectory(state, enc, nil)
	}
	w.seal()
	data := enc.Buf[pageHeader:]
	binary.LittleEndian.PutUint32(enc.Buf[1:], uint32(len(data)))
	binary.LittleEndian.PutUint32(enc.Buf[5:], uint32(len(w.ends)))
	var start uint32
	for _, end := range w.ends {
		enc.WriteUint32(end)
		enc.WriteUint32(crc32.Checksum(data[start:end], castagnoli))
		start = end
	}
	image, err := encodeDirectory(state, enc, &w)
	if err != nil {
		return nil, err
	}
	enc.Buf = image
	if len(enc.Buf) > math.MaxUint32 {
		// A valid v9 snapshot near the chunk limit can lack room for page headers.
		clear(layout)
		enc.Buf = enc.Buf[:0]
		return encodeDirectory(state, enc, nil)
	}
	return enc.DetachBytes(), nil
}

func (w *pageWriter) seal() {
	if len(w.data.Buf) > w.start {
		w.start = len(w.data.Buf)
		w.ends = append(w.ends, uint32(w.start-pageHeader))
	}
}

func (r *recordValue) externalPayload() bool {
	return r.pending != nil || r.pages != nil || len(r.Metadata) > 4 || len(r.Vector) > 11
}
func (w *pageWriter) write(enc *util.BinaryEncoder, r *recordValue) error {
	if w == nil || !r.externalPayload() {
		return r.writePayload(enc)
	}
	enc.WriteUint32(pageAddress | w.next)
	w.next += binary.LittleEndian.Uint32(enc.Buf[pageHeader+w.next:])
	return nil
}

func (w *pageWriter) slot(r *recordValue) error {
	off := len(w.data.Buf)
	w.data.WriteUint32(0)
	if err := r.writePayload(w.data); err != nil {
		return err
	}
	binary.LittleEndian.PutUint32(w.data.Buf[off:], uint32(len(w.data.Buf)-off))
	if len(w.data.Buf)-w.start >= payloadPageSize {
		w.seal()
	}
	return nil
}

type pageRegion struct {
	keys  string // immutable ID tape for fresh packed rows
	data  []byte
	cache sync.Map
}
type pageReader struct {
	region *pageRegion
	next   uint32
	inline bool // v9 mapped records carry their payload directly in the directory
}

func splitPages(data []byte, region *pageRegion) ([]byte, *pageReader, error) {
	if len(data) < pageHeader {
		return nil, nil, fmt.Errorf("short page header")
	}
	n := uint64(binary.LittleEndian.Uint32(data[1:]))
	count := uint64(binary.LittleEndian.Uint32(data[5:]))
	end := pageHeader + n + 8*count
	if end >= uint64(len(data)) || n >= uint64(pageAddress) || count > n/payloadPageSize+1 {
		return nil, nil, fmt.Errorf("invalid page extent")
	}
	payload := data[pageHeader : pageHeader+n : pageHeader+n]
	if err := validatePages(payload, data[pageHeader+n:end]); err != nil {
		return nil, nil, err
	}
	if region == nil {
		region = &pageRegion{}
	}
	region.data = payload
	if traceEnabled() {
		log.Printf("singlefile: snapshot pages=%d payloadBytes=%d directoryBytes=%d", count, n, uint64(len(data))-end)
	}
	return data[end:], &pageReader{region: region}, nil
}

// Validate independent pages concurrently. Record accessors cannot surface
// deferred disk errors, so reject malformed pages before publishing a root.
func validatePages(data, table []byte) error {
	n := len(table) / 8
	if n == 0 && len(data) != 0 {
		return fmt.Errorf("missing snapshot pages")
	}
	workers := min(n, 8, runtime.GOMAXPROCS(0))
	var wg sync.WaitGroup
	errs := make([]error, workers)
	for i := range workers {
		wg.Go(func() {
			for j := i; j < n; j += workers {
				if err := validatePage(data, table, j); err != nil {
					errs[i] = err
					return
				}
			}
		})
	}
	wg.Wait()
	for _, err := range errs {
		if err != nil {
			return err
		}
	}
	return nil
}

func validatePage(data, table []byte, i int) error {
	var start uint32
	if i > 0 {
		start = binary.LittleEndian.Uint32(table[(i-1)*8:])
	}
	end := binary.LittleEndian.Uint32(table[i*8:])
	if end <= start || int(end) > len(data) || ((i+1)*8 == len(table) && int(end) != len(data)) {
		return fmt.Errorf("invalid snapshot page %d bounds", i)
	}
	page := data[start:end]
	if crc32.Checksum(page, castagnoli) != binary.LittleEndian.Uint32(table[i*8+4:]) {
		return fmt.Errorf("snapshot page %d checksum", i)
	}
	for len(page) > 0 {
		n, err := checkPageRow(page)
		if err != nil {
			return fmt.Errorf("snapshot page %d: %w", i, err)
		}
		page = page[n:]
	}
	return nil
}

func checkPageRow(data []byte) (uint32, error) {
	if len(data) < 12 {
		return 0, fmt.Errorf("short page slot")
	}
	n := binary.LittleEndian.Uint32(data)
	v := uint64(binary.LittleEndian.Uint32(data[4:])) * 4
	if uint64(n) > uint64(len(data)) || v > util.MaxVectorSize || v+12 > uint64(n) {
		return 0, fmt.Errorf("bad page slot")
	}
	d := util.BinaryDecoder{Data: data[:n], Off: int(v) + 8}
	if err := d.SkipMetadata(); err != nil {
		return 0, err
	}
	if d.Off != int(n) {
		return 0, fmt.Errorf("invalid page record length")
	}
	return n, nil
}

func (p *pageReader) load(r *recordValue, d *util.BinaryDecoder, labels *labelCache, lazy bool) error {
	if p != nil && p.inline {
		if err := r.deferVector(d); err != nil {
			return err
		}
		r.pending.region = p.region
		return r.deferMetadata(d)
	}
	if p == nil || !wideField(d, pageAddress-1) {
		return r.loadPayload(d, labels, lazy && p == nil)
	}
	ref, _ := d.ReadUint32()
	off := ref &^ pageAddress
	data := p.region.data
	if off != p.next || int(off) >= len(data) {
		return fmt.Errorf("invalid snapshot address %d", off)
	}
	// Sequential, gap-free references plus prior validation prove slot alignment.
	p.next += binary.LittleEndian.Uint32(data[off:])
	if !lazy {
		return r.loadPayload(&util.BinaryDecoder{Data: data[off+4 : p.next : p.next]}, labels, false)
	}
	r.pages, r.pageOffset = p.region, off
	return nil
}

// Only accessed rows need a cache. The address is unique within this
// immutable region and is shared by concurrent reads and snapshot copies.
func (r *recordValue) payloadForRead() *snapshotPayload {
	pages := r.pages
	if pages == nil {
		return r.pending
	}
	if cached, ok := pages.cache.Load(r.pageOffset); ok {
		return cached.(*snapshotPayload)
	}
	slot := r.pageSlot()
	v := 4 + 4*int(binary.LittleEndian.Uint32(slot))
	entry := &snapshotPayload{region: pages, vectorBytes: slot[:v:v], metadataBytes: slot[v:]}
	actual, _ := pages.cache.LoadOrStore(r.pageOffset, entry)
	return actual.(*snapshotPayload)
}

func (r *recordValue) pageSlot() []byte {
	off := r.pageOffset
	data := r.pages.data
	end := off + binary.LittleEndian.Uint32(data[off:])
	return data[off+4 : end : end]
}

func (e *Engine) readSnapshotRegion(meta *metaPage) (*persistedState, error) {
	off := meta.SnapshotOffset
	header, err := e.checkedChunkHeader(off, chunkTypeSnapshot)
	if err != nil {
		return nil, err
	}
	if header.PayloadLen != meta.SnapshotLength {
		return nil, fmt.Errorf("snapshot length %d does not match chunk length %d", meta.SnapshotLength, header.PayloadLen)
	}
	// Page three is subject to legacy catalog relocation. Never retain
	// borrowed bytes there. Compaction replaces a file by atomic rename.
	if off >= 4*pageSize && header.PayloadLen >= pageHeader {
		var version [1]byte
		if _, err := e.file.ReadAt(version[:], int64(off)+16); err != nil {
			return nil, err
		}
		if header.PayloadLen > math.MaxUint32 && version[0] != snapshotCodecVersion {
			return nil, fmt.Errorf("invalid streamed snapshot codec %d", version[0])
		}
		if version[0] == snapshotCodecVersion && header.PayloadLen >= streamThreshold {
			if region := mapSnapshot(e.file, int64(off)+16, int(header.PayloadLen)); region != nil {
				defer runtime.KeepAlive(region)
				if crc32.Checksum(region.data, castagnoli) != header.Checksum {
					return nil, fmt.Errorf("invalid streamed snapshot checksum")
				}
				return decodeDirectory(region.data[1:], true, &pageReader{region: region, inline: true})
			}
		}
		if version[0] == pageCodec {
			if region := mapSnapshot(e.file, int64(off)+16, int(header.PayloadLen)); region != nil {
				return decodeMapped(region, header.Checksum)
			}
		}
	}
	data, err := e.readCheckedPayload(off, header)
	if err != nil {
		return nil, err
	}
	return decodeSnapshot(data, true)
}

func decodeMapped(region *pageRegion, checksum uint32) (*persistedState, error) {
	defer runtime.KeepAlive(region)
	data := region.data
	verified := make(chan bool, 1)
	go func() { verified <- crc32.Checksum(data, castagnoli) == checksum }()
	root, pages, err := splitPages(data, region)
	if !<-verified {
		return nil, fmt.Errorf("invalid chunk checksum for paged snapshot")
	}
	if err != nil {
		return nil, err
	}
	return decodePageDirectory(root, pages, true)
}

func (r *recordValue) graphStringMismatch(key, want string) bool {
	if r.pages != nil {
		defer runtime.KeepAlive(r.pages)
		slot := r.pageSlot()
		d := util.BinaryDecoder{Data: slot, Off: 4 + 4*int(binary.LittleEndian.Uint32(slot))}
		return d.MetadataStringMismatch(key, want)
	}
	value, ok := r.readMetadata()[key].(string)
	return ok && value != want
}
