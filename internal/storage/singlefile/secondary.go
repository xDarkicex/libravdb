package singlefile

import (
	"cmp"
	"context"
	"hash/crc32"
	"maps"
	"runtime"
	"slices"
	"unsafe"

	"github.com/xDarkicex/libravdb/internal/util"
)

// Secondary entries use the empty name (not a collection name), so older
// readers ignore them and still recover their ordinary vector indexes.
const secondaryType = 255
const secondaryVersion = 1

// Unlike vector serialization this pure key function needs no database
// locks. It remains available when Close detaches the vector provider.
type secondaryKeyProvider interface {
	SecondaryKeys(field string, metadata map[string]any) []string
}

type ordinalPostings map[string][]uint32
type secondaryImage struct {
	lsn    uint64
	fields map[string]ordinalPostings
}

func (e *Engine) checkpointEntries(buffers *checkpointBuffers, state *persistedState, lsn uint64, vectors bool, graph indexBlockEntry) ([]indexBlockEntry, error) {
	entries := e.frozenIndexes(state, lsn)
	for _, name := range slices.Sorted(maps.Keys(state.Collections)) {
		if vectors && e.indexProvider != nil && e.closeImages == nil {
			entry, present, err := e.serializeIndexEntry(name, lsn)
			if err != nil {
				return nil, err
			}
			if present {
				entries = append(entries, entry)
			}
		}
	}
	entries = e.appendSecondaryBuffered(buffers, entries, state, lsn)
	if len(graph.payload) > 0 && fitsGraph(entries, graph) {
		entries = append(entries, graph)
	}
	return entries, nil
}

func (e *Engine) appendSecondary(entries []indexBlockEntry, state *persistedState, lsn uint64) []indexBlockEntry {
	return e.appendSecondaryBuffered(nil, entries, state, lsn)
}

func (e *Engine) appendSecondaryBuffered(buffers *checkpointBuffers, entries []indexBlockEntry, state *persistedState, lsn uint64) []indexBlockEntry {
	size := 12
	for _, entry := range entries {
		size += 21 + len(entry.name) + len(entry.payload)
	}
	for _, name := range slices.Sorted(maps.Keys(state.Collections)) {
		col := state.Collections[name]
		// A background checkpoint may publish a prefix with a newer WAL suffix.
		// Never attach postings built from a later collection to that prefix.
		if col.Deleted || col.UpdatedLSN > lsn {
			continue
		}
		for _, def := range col.Config.SQLIndexes {
			if def.BM25 == nil {
				continue
			}
			entry := col.encodeTextIndex(name, def)
			if len(entry.payload) > maxIndexEntrySize || size+21+len(entry.payload) > maxChunkSize {
				continue
			}
			size += 21 + len(entry.payload)
			entries = append(entries, entry)
		}
		if e.secondaryKeys == nil {
			continue
		}
		for _, field := range col.Config.IndexedFields {
			payload := encodeSecondary(buffers, name, field, col, e.secondaryKeys)
			if size+21+len(payload) > maxChunkSize {
				return entries
			}
			size += 21 + len(payload)
			entries = append(entries, indexBlockEntry{
				indexType: secondaryType, indexVersion: secondaryVersion,
				appliedLSN: col.UpdatedLSN,
				payload:    payload, payloadChecksum: crc32.Checksum(payload, castagnoli),
			})
		}
	}
	return entries
}

// Sort references by (key, ordinal) instead of allocating a map bucket
// and a growing ordinal list for every distinct key. Provider strings
// need GC roots. Only numeric references and encoded bytes use arenas.
func encodeSecondary(buffers *checkpointBuffers, name, field string, col *persistedCollection, provider secondaryKeyProvider) []byte {
	defer runtime.KeepAlive(col)
	var scratch checkpointBuffers
	defer scratch.release()
	keys := make([]string, 0, col.recordCount())
	order := reserveColumn[uint64](&scratch, col.recordCount())
	// A column of direct text values has one common prefix. Borrow the
	// immutable strings and write the prefix once per distinct value.
	prefix := ""
	if text, ok := provider.(interface{ SecondaryTextPrefix() string }); ok {
		prefix = text.SecondaryTextPrefix()
		for _, row := range col.allRecords {
			if row.Deleted {
				continue
			}
			var key string
			var ok bool
			if row.pages != nil {
				slot := row.pageSlot()
				dec := util.BinaryDecoder{Data: slot}
				n, err := dec.ReadUint32()
				if err == nil && uint64(n)*4 <= uint64(len(slot)-4) {
					dec.Off += 4 * int(n)
					var b []byte
					b, ok = dec.MetadataText(field)
					key = unsafe.String(unsafe.SliceData(b), len(b))
				}
			} else {
				key, ok = row.readMetadata()[field].(string)
			}
			if !ok {
				prefix = ""
				break
			}
			order = append(order, uint64(len(keys))<<32|uint64(row.Ordinal))
			keys = append(keys, key)
		}
	}
	if prefix == "" {
		keys, order = keys[:0], order[:0]
		for _, row := range col.allRecords {
			if row.Deleted {
				continue
			}
			for _, key := range provider.SecondaryKeys(field, row.readMetadata()) {
				if len(order) == cap(order) {
					next := reserveColumn[uint64](&scratch, max(16, len(order)*2))
					order = append(next, order...)
				}
				order = append(order, uint64(len(keys))<<32|uint64(row.Ordinal))
				keys = append(keys, key)
			}
		}
	}
	slices.SortFunc(order, func(a, b uint64) int {
		if c := cmp.Compare(keys[a>>32], keys[b>>32]); c != 0 {
			return c
		}
		return cmp.Compare(uint32(a), uint32(b))
	})
	size, count := 20+len(name)+len(field)+4*len(order), 0
	for i, v := range order {
		key := keys[v>>32]
		if i == 0 || key != keys[order[i-1]>>32] {
			size += 8 + min(len(prefix)+len(key), util.MaxStringLen)
			count++
		}
	}
	enc := util.BinaryEncoder{Buf: buffers.reserve(size)}
	enc.WriteString(name)
	enc.WriteUint64(col.ID)
	enc.WriteString(field)
	enc.WriteUint32(uint32(count))
	for len(order) > 0 {
		key := keys[order[0]>>32]
		n := 1
		for n < len(order) && keys[order[n]>>32] == key {
			n++
		}
		length := min(len(prefix)+len(key), util.MaxStringLen)
		enc.WriteUint32(uint32(length))
		head := min(len(prefix), length)
		enc.Buf = append(enc.Buf, prefix[:head]...)
		enc.Buf = append(enc.Buf, key[:length-head]...)
		enc.WriteUint32(uint32(n))
		for _, v := range order[:n] {
			enc.WriteUint32(uint32(v))
		}
		order = order[n:]
	}
	return enc.DetachBytes()
}

func (e *Engine) restoreSecondary(entry indexBlockEntry, lsn uint64) {
	if !entry.hasAppliedLSN || entry.appliedLSN > lsn || entry.indexVersion != secondaryVersion || entry.payloadChecksum != crc32.Checksum(entry.payload, castagnoli) {
		return
	}
	dec := util.BinaryDecoder{Data: entry.payload}
	col, field := e.secondaryOwner(&dec, entry.appliedLSN)
	if col == nil {
		return
	}
	postings, ok := decodePostings(&dec, col.NextOrdinal)
	if !ok {
		return
	}
	if col.secondary == nil {
		col.secondary = &secondaryImage{lsn: entry.appliedLSN, fields: make(map[string]ordinalPostings)}
	}
	col.secondary.fields[field] = postings
}

func (e *Engine) secondaryOwner(dec *util.BinaryDecoder, lsn uint64) (*persistedCollection, string) {
	name, err := dec.ReadString()
	if err != nil {
		return nil, ""
	}
	id, err := dec.ReadUint64()
	col := e.state.Collections[name]
	if err != nil || col == nil || col.Deleted || col.ID != id || col.UpdatedLSN != lsn {
		return nil, ""
	}
	field, err := dec.ReadString()
	if err != nil || !slices.Contains(col.Config.IndexedFields, field) {
		return nil, ""
	}
	return col, field
}

func decodePostings(dec *util.BinaryDecoder, limit uint32) (ordinalPostings, bool) {
	n, err := dec.ReadUint32()
	if err != nil || uint64(n) > uint64(len(dec.Data)-dec.Off)/12 {
		return nil, false
	}
	postings := make(ordinalPostings)
	for range n {
		key, err := dec.ReadString()
		if err != nil || postings[key] != nil {
			return nil, false
		}
		list := decodeOrdinals(dec, limit)
		if list == nil {
			return nil, false
		}
		postings[key] = list
	}
	return postings, dec.Off == len(dec.Data)
}

func decodeOrdinals(dec *util.BinaryDecoder, limit uint32) []uint32 {
	n, err := dec.ReadUint32()
	if err != nil || n == 0 || uint64(n) > uint64(len(dec.Data)-dec.Off)/4 {
		return nil
	}
	list := make([]uint32, n)
	for i := range list {
		ordinal, err := dec.ReadUint32()
		if err != nil || ordinal >= limit || (i > 0 && list[i-1] >= ordinal) {
			return nil
		}
		list[i] = ordinal
	}
	return list
}

// SecondaryIDs resolves only the requested lists. Replay, writes and schema
// changes advance UpdatedLSN, fencing the image without a per-record scan.
func (c *Collection) SecondaryIDs(ctx context.Context, field string, keys []string) ([]string, bool, error) {
	c.engine.mu.RLock()
	defer c.engine.mu.RUnlock()
	col, err := c.readOnlyCollectionLocked()
	if err != nil {
		return nil, false, err
	}
	post, ok, err := c.secondaryPostings(ctx, col, field, keys)
	if err != nil || !ok {
		return nil, ok, err
	}
	return col.resolveSecondary(ctx, post, keys)
}

func (c *Collection) secondaryPostings(ctx context.Context, col *persistedCollection, field string, keys []string) (ordinalPostings, bool, error) {
	var postings ordinalPostings
	var err error
	if col.demand != nil {
		postings, err = col.demand.postings(c.name, field, keys)
		if err != nil || postings == nil {
			return nil, false, err
		}
	} else {
		if col.secondary == nil || col.secondary.lsn != col.UpdatedLSN {
			return nil, false, nil
		}
		postings = col.secondary.fields[field]
		if postings == nil {
			return nil, false, nil
		}
	}
	if col.demand != nil && (len(col.changedOrdinals) > 0 || len(col.demand.directories) > 0) {
		changed := maps.Clone(col.changedOrdinals)
		rows, err := col.demand.changedRows(c.name)
		if err != nil {
			return nil, false, err
		}
		for _, r := range col.demand.directories {
			for _, ord := range r.Collections[c.name].Holes {
				if _, ok := changed[ord]; !ok {
					changed[ord] = ""
				}
			}
		}
		for id, v := range rows {
			if _, ok := col.changedOrdinals[v.Ordinal]; ok {
				continue
			}
			if v.Deleted {
				changed[v.Ordinal] = ""
			} else {
				changed[v.Ordinal] = id
			}
		}
		// Drop overwritten ordinals from the saved lists. Only the bounded
		// WAL delta needs its comparison keys calculated again.
		provider := c.engine.secondaryKeys
		if provider == nil {
			return nil, false, nil
		}
		delta := make(ordinalPostings, len(keys))
		for _, key := range keys {
			for _, ord := range postings[key] {
				if _, replaced := changed[ord]; !replaced {
					delta[key] = append(delta[key], ord)
				}
			}
		}
		for ord, id := range changed {
			if err := ctx.Err(); err != nil {
				return nil, false, err
			}
			if id == "" {
				continue
			}
			row := col.record(id, &recordValue{})
			if row == nil {
				row, err = rows[id].record()
				if err != nil {
					return nil, false, err
				}
			}
			for _, key := range provider.SecondaryKeys(field, row.readMetadata()) {
				if slices.Contains(keys, key) {
					delta[key] = append(delta[key], ord)
				}
			}
		}
		for _, list := range delta {
			slices.Sort(list)
		}
		postings = delta
	}
	return postings, true, nil
}

func (col *persistedCollection) resolveSecondary(ctx context.Context, postings ordinalPostings, keys []string) ([]string, bool, error) {
	var ids []string
	for _, key := range keys {
		for _, ord := range postings[key] {
			if err := ctx.Err(); err != nil {
				return nil, false, err
			}
			if col.demand != nil {
				id, err := col.pagedID(ord)
				if err != nil {
					return nil, false, err
				}
				ids = append(ids, id)
				continue
			}
			if int(ord) >= col.ordinalLimit() || col.ordinalID(ord) == "" {
				return nil, false, nil
			}
			ids = append(ids, col.ordinalID(ord))
		}
	}
	return ids, true, nil
}

func fitsGraph(entries []indexBlockEntry, graph indexBlockEntry) bool {
	size := 12 + 21 + len(graph.payload)
	for _, entry := range entries {
		size += 21 + len(entry.name) + len(entry.payload)
	}
	return size <= maxChunkSize && len(graph.payload) <= maxIndexEntrySize
}

type postingField struct{ name, field string }

// Index the byte offsets once. A point lookup decodes only its posting
// lists, and a command that never uses a secondary index pays no decode cost.
func (d *demandView) indexPostings() error {
	d.postingOffsets = make(map[postingField]map[string]uint32)
	for _, span := range d.Secondary {
		raw, err := d.checked(span, false)
		if err != nil {
			return err
		}
		dec := util.BinaryDecoder{Data: raw}
		name, err := dec.ReadString()
		if err != nil {
			return ErrPageCorrupt
		}
		c := d.Collections[name]
		id, err := dec.ReadUint64()
		if err != nil || c == nil || c.ID != id {
			return ErrPageCorrupt
		}
		field, err := dec.ReadString()
		if err != nil || !slices.Contains(c.Config.IndexedFields, field) {
			return ErrPageCorrupt
		}
		n, err := dec.ReadUint32()
		if err != nil || uint64(n)*12 > uint64(len(raw)-dec.Off) {
			return ErrPageCorrupt
		}
		offsets := make(map[string]uint32, n)
		for range n {
			key, err := dec.ReadString()
			if err != nil || offsets[key] != 0 {
				return ErrPageCorrupt
			}
			offsets[key] = span.Off + uint32(dec.Off)
			count, err := dec.ReadUint32()
			if err != nil || count == 0 || uint64(count)*4 > uint64(len(raw)-dec.Off) {
				return ErrPageCorrupt
			}
			dec.Off += int(count) * 4
		}
		if dec.Off != len(raw) {
			return ErrPageCorrupt
		}
		d.postingOffsets[postingField{name, field}] = offsets
	}
	return nil
}

func (d *demandView) postings(name, field string, keys []string) (ordinalPostings, error) {
	defer runtime.KeepAlive(d)
	d.postingOnce.Do(func() { d.postingErr = d.indexPostings() })
	if d.postingErr != nil {
		return nil, d.postingErr
	}
	offsets := d.postingOffsets[postingField{name, field}]
	if offsets == nil {
		return nil, nil
	}
	out := make(ordinalPostings, len(keys))
	for _, key := range keys {
		off, ok := offsets[key]
		if !ok {
			continue
		}
		dec := util.BinaryDecoder{Data: d.index.data, Off: int(off)}
		list := decodeOrdinals(&dec, d.Collections[name].Next)
		if list == nil {
			return nil, ErrPageCorrupt
		}
		out[key] = list
	}
	return out, nil
}
