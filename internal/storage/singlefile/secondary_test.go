package singlefile

import (
	"context"
	"hash/crc32"
	"slices"
	"testing"

	"github.com/xDarkicex/libravdb/internal/storage"
)

type secondaryFixture struct{}

func (secondaryFixture) SecondaryKeys(field string, metadata map[string]any) []string {
	if key, ok := metadata[field].(string); ok {
		return []string{key}
	}
	return nil
}

func postingFixture(t *testing.T) (*Engine, *persistedCollection, indexBlockEntry) {
	t.Helper()
	col := &persistedCollection{ID: 7, UpdatedLSN: 11, NextOrdinal: 4, ordinalToID: []string{"one", "", "three", "four"},
		Config: storage.CollectionConfig{IndexedFields: []string{"doc"}},
		Records: map[string]*recordValue{
			"one":   {Metadata: map[string]any{"doc": "A"}},
			"two":   {Ordinal: 1, Deleted: true, Metadata: map[string]any{"doc": "A"}},
			"three": {Ordinal: 2, Metadata: map[string]any{"doc": "A"}},
			"four":  {Ordinal: 3},
		}}
	e := &Engine{state: &persistedState{Collections: map[string]*persistedCollection{"docs": col}}, secondaryKeys: secondaryFixture{}}
	block, _, err := e.checkpointIndexes(e.state, 12, false)
	if err != nil {
		t.Fatal(err)
	}
	entries, err := decodeIndexBlock(block)
	if err != nil || len(entries) != 1 {
		t.Fatalf("entries=%d err=%v", len(entries), err)
	}
	return e, col, entries[0]
}

func TestSecondaryRecoveryFrontier(t *testing.T) {
	e, col, entry := postingFixture(t)
	if entries := e.appendSecondary(nil, e.state, 10); len(entries) != 0 {
		t.Fatal("newer postings attached to older prefix")
	}
	e.restoreSecondary(entry, 12)
	c := &Collection{engine: e, name: "docs"}
	ids, used, err := c.SecondaryIDs(context.Background(), "doc", []string{"A"})
	if err != nil || !used || !slices.Equal(ids, []string{"one", "three"}) {
		t.Fatalf("ids=%v used=%v err=%v", ids, used, err)
	}
	col.UpdatedLSN++
	if _, used, _ := c.SecondaryIDs(context.Background(), "doc", []string{"A"}); used {
		t.Fatal("accepted stale postings")
	}
}

func TestSecondaryRejectsInvalidImages(t *testing.T) {
	for name, change := range map[string]func(*persistedCollection, *indexBlockEntry){
		"wrong version":         func(_ *persistedCollection, p *indexBlockEntry) { p.indexVersion++ },
		"wrong checksum":        func(_ *persistedCollection, p *indexBlockEntry) { p.payloadChecksum++ },
		"wrong collection":      func(c *persistedCollection, _ *indexBlockEntry) { c.ID++ },
		"different declaration": func(c *persistedCollection, _ *indexBlockEntry) { c.Config.IndexedFields = nil },
		"stale":                 func(c *persistedCollection, _ *indexBlockEntry) { c.UpdatedLSN++ },
		"future":                func(c *persistedCollection, p *indexBlockEntry) { c.UpdatedLSN = 13; p.appliedLSN = 13 },
		"out of bounds":         func(c *persistedCollection, _ *indexBlockEntry) { c.NextOrdinal = 2 },
		"truncated": func(_ *persistedCollection, p *indexBlockEntry) {
			p.payload = p.payload[:len(p.payload)-1]
			p.payloadChecksum = crc32.Checksum(p.payload, castagnoli)
		},
	} {
		t.Run(name, func(t *testing.T) {
			e, col, entry := postingFixture(t)
			change(col, &entry)
			e.restoreSecondary(entry, 12)
			if col.secondary != nil {
				t.Fatal("invalid index published")
			}
		})
	}
}
