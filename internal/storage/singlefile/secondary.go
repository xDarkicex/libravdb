package singlefile

import (
	"context"
	"hash/crc32"
	"maps"
	"slices"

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

func (e *Engine) checkpointIndexes(state *persistedState, lsn uint64, vectors bool) ([]byte, uint32, error) {
	return e.encodeCheckpointIndexes(state, lsn, vectors, indexBlockEntry{})
}

func (e *Engine) encodeCheckpointIndexes(state *persistedState, lsn uint64, vectors bool, graph indexBlockEntry) ([]byte, uint32, error) {
	entries := e.frozenIndexes(state, lsn)
	for _, name := range slices.Sorted(maps.Keys(state.Collections)) {
		if vectors && e.indexProvider != nil {
			entry, present, err := e.serializeIndexEntry(name, lsn)
			if err != nil {
				return nil, 0, err
			}
			if present {
				entries = append(entries, entry)
			}
		}
	}
	entries = e.appendSecondary(entries, state, lsn)
	if len(graph.payload) > 0 && fitsGraph(entries, graph) {
		entries = append(entries, graph)
	}
	if len(entries) == 0 {
		return nil, 0, nil
	}
	block := encodeIndexBlock(entries)
	return block, crc32.Checksum(block, castagnoli), nil
}

func (e *Engine) appendSecondary(entries []indexBlockEntry, state *persistedState, lsn uint64) []indexBlockEntry {
	if e.secondaryKeys == nil {
		return entries
	}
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
		for _, field := range col.Config.IndexedFields {
			payload := encodeSecondary(name, field, col, e.secondaryKeys)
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

func encodeSecondary(name, field string, col *persistedCollection, provider secondaryKeyProvider) []byte {
	postings := make(ordinalPostings)
	for _, row := range col.Records {
		if row.Deleted {
			continue
		}
		for _, key := range provider.SecondaryKeys(field, row.readMetadata()) {
			postings[key] = append(postings[key], row.Ordinal)
		}
	}
	var enc util.BinaryEncoder
	enc.WriteString(name)
	enc.WriteUint64(col.ID)
	enc.WriteString(field)
	enc.WriteUint32(uint32(len(postings)))
	for _, key := range slices.Sorted(maps.Keys(postings)) {
		list := postings[key]
		slices.Sort(list)
		enc.WriteString(key)
		enc.WriteUint32(uint32(len(list)))
		for _, ordinal := range list {
			enc.WriteUint32(ordinal)
		}
	}
	return enc.Bytes()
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
	if col.secondary == nil || col.secondary.lsn != col.UpdatedLSN {
		return nil, false, nil
	}
	postings, ok := col.secondary.fields[field]
	if !ok {
		return nil, false, nil
	}
	return col.resolveSecondary(ctx, postings, keys)
}

func (col *persistedCollection) resolveSecondary(ctx context.Context, postings ordinalPostings, keys []string) ([]string, bool, error) {
	var ids []string
	for _, key := range keys {
		for _, ord := range postings[key] {
			if err := ctx.Err(); err != nil {
				return nil, false, err
			}
			if d := col.demand; d != nil {
				_, id, err := d.identify(d.Collections[d.names[col.ID]].Ordinals, uint64(ord))
				if err != nil {
					return nil, false, err
				}
				ids = append(ids, id)
				continue
			}
			if int(ord) >= len(col.ordinalToID) || col.ordinalToID[ord] == "" {
				return nil, false, nil
			}
			ids = append(ids, col.ordinalToID[ord])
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
