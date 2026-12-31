package singlefile

import (
	"context"
	"fmt"
	"hash/crc32"
	"strings"

	"github.com/xDarkicex/libravdb/internal/bm25"
	"github.com/xDarkicex/libravdb/internal/storage"
	"github.com/xDarkicex/libravdb/internal/util"
)

const bm25Type = 252

func (col *persistedCollection) buildTextIndex(def storage.SQLIndexDefinition) *bm25.Index {
	x := bm25.New(def.Columns, *def.BM25)
	for id, row := range col.allRecords {
		if !row.Deleted {
			x.Add(row.Ordinal, id, row.readMetadata())
		}
	}
	return x
}

// Config WAL replay builds indexes declared after bulk load. Recovery only
// rebuilds missing or rejected images. Subsequent row WAL uses normal deltas.
func (col *persistedCollection) ensureTextIndexes() {
	for _, def := range col.Config.SQLIndexes {
		if def.BM25 != nil && col.textIndexes[def.Name] == nil {
			if col.textIndexes == nil {
				col.textIndexes = make(map[string]*bm25.Index)
			}
			col.textIndexes[def.Name] = col.buildTextIndex(def)
		}
	}
}

func (col *persistedCollection) encodeTextIndex(name string, def storage.SQLIndexDefinition) indexBlockEntry {
	x := col.textIndexes[def.Name]
	if x == nil {
		x = col.buildTextIndex(def)
	}
	var enc util.BinaryEncoder
	enc.WriteString(name)
	enc.WriteUint64(col.ID)
	enc.WriteString(def.Name)
	x.Encode(&enc)
	return indexBlockEntry{indexType: bm25Type, indexVersion: 1, appliedLSN: col.UpdatedLSN, hasAppliedLSN: true, payload: enc.Buf, payloadChecksum: crc32.Checksum(enc.Buf, castagnoli)}
}

func (e *Engine) restoreTextIndex(entry indexBlockEntry, lsn uint64) {
	if !entry.hasAppliedLSN || entry.appliedLSN > lsn || entry.indexVersion != 1 || crc32.Checksum(entry.payload, castagnoli) != entry.payloadChecksum {
		return
	}
	d := util.BinaryDecoder{Data: entry.payload}
	name, err := d.ReadString()
	if err != nil {
		return
	}
	col := e.state.Collections[name]
	id, err := d.ReadUint64()
	if err != nil || col == nil || col.Deleted || id != col.ID || entry.appliedLSN != col.UpdatedLSN {
		return
	}
	key, err := d.ReadString()
	if err != nil {
		return
	}
	for _, def := range col.Config.SQLIndexes {
		if def.Name != key || def.BM25 == nil {
			continue
		}
		x := bm25.Decode(&d, def.Columns, *def.BM25, col.LiveCount, func(ord uint32) bool {
			return int(ord) < col.ordinalLimit() && col.ordinalID(ord) != ""
		})
		if x != nil {
			if col.textIndexes == nil {
				col.textIndexes = make(map[string]*bm25.Index)
			}
			col.textIndexes[key] = x
		}
		return
	}
}

// BM25Row borrows row data under the same read lock as corpus statistics.
// Copy selected payloads before returning. Do not re-enter storage in visit.
type BM25Row struct {
	Ordinal  uint32
	ID       string
	Version  uint64
	Metadata map[string]any
	Vector   []float32
}

// Avoid decoding lazy vectors and metadata for every candidate on a cold read.
type BM25Fields uint8

const (
	BM25ID BM25Fields = iota
	BM25Metadata
	BM25Vector
	BM25Full = BM25Metadata | BM25Vector
)

type BM25Reader func(uint32, BM25Fields) BM25Row

// BM25View borrows the rows corresponding to the posting lists.
type BM25View struct {
	col *persistedCollection
}

func (v BM25View) Len() int { return int(v.col.LiveCount) }

// LiveOrdinal resolves a vector index hit against the pinned text view.
func (v BM25View) LiveOrdinal(id string, ordinal uint32) (uint32, bool) {
	if id == "" {
		return ordinal, uint64(ordinal) < uint64(v.col.ordinalLimit()) && v.col.ordinalID(ordinal) != ""
	}
	row := v.col.record(id, &recordValue{})
	ok := row != nil
	if !ok || row.Deleted {
		return 0, false
	}
	return row.Ordinal, true
}

func (v BM25View) Ordinals(yield func(uint32) bool) {
	for ord := 0; ord < v.col.ordinalLimit(); ord++ {
		id := v.col.ordinalID(uint32(ord))
		if id != "" && !yield(uint32(ord)) {
			return
		}
	}
}

func (v BM25View) Read(ord uint32, fields BM25Fields) BM25Row {
	id := v.col.ordinalID(ord)
	row := BM25Row{ID: id, Ordinal: ord}
	if fields != BM25ID {
		r := v.col.record(id, &recordValue{})
		row.Version = r.Version
		if fields&BM25Metadata != 0 {
			row.Metadata = r.readMetadata()
		}
		if fields&BM25Vector != 0 {
			row.Vector = r.readVector()
		}
	}
	return row
}

// WithBM25 holds a single read view across posting lookup, vector ranking
// and winner projection. Both the reader and live ordinal iterator expire
// when visit returns.
func (c *Collection) WithBM25(ctx context.Context, name string, visit func(*bm25.Index, BM25View) error) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := c.engine.materialize(); err != nil {
		return err
	}
	c.engine.mu.RLock()
	defer c.engine.mu.RUnlock()
	col, err := c.readOnlyCollectionLocked()
	if err != nil {
		return err
	}
	for key, x := range col.textIndexes {
		if strings.EqualFold(name, key) {
			return visit(x, BM25View{col: col})
		}
	}
	return fmt.Errorf("BM25 index %q not found on %q", name, c.name)
}
