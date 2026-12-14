package libravdb

import (
	"fmt"
	"hash/fnv"
	"strings"
	"sync"

	"github.com/xDarkicex/libravdb/internal/index"
	"github.com/xDarkicex/libravdb/internal/storage"
)

// shardCount is the number of internal write lanes per collection.
// This is a private constant; not user-configurable in this patch.
const shardCount = 4

// shardSeparator is the delimiter used to create hidden shard collection names.
const shardSeparator = "__shard__"

// shard represents one independent write lane with its own storage and index.
// Each shard owns its own storage collection and index, providing true parallelism.
type shard struct {
	storage storage.Collection
	index   index.Index
	name    string
	mu      sync.RWMutex
}

// shardForID returns the shard index for a given vector ID.
// Uses a stable FNV-1a hash so the same ID always routes to the same shard.
func shardForID(id string) int {
	h := fnv.New32a()
	h.Write([]byte(id))
	return int(h.Sum32() % shardCount)
}

// shardName constructs the hidden storage collection name for a given parent and shard index.
// Format: parent + "__shard__" + index
func shardName(parent string, shardIdx int) string {
	return fmt.Sprintf("%s%s%d", parent, shardSeparator, shardIdx)
}

// parseShardName parses a shard collection name and returns parent and shard index.
// Returns empty parent if not a valid shard name.
func parseShardName(name string) (parent string, shardIdx int, ok bool) {
	parts := strings.Split(name, shardSeparator)
	if len(parts) != 2 {
		return "", 0, false
	}
	parent = parts[0]
	var idx int
	for _, c := range parts[1] {
		if c < '0' || c > '9' {
			return "", 0, false
		}
		idx = idx*10 + int(c-'0')
	}
	if idx < 0 || idx >= shardCount {
		return "", 0, false
	}
	return parent, idx, true
}

// groupEntriesByShard groups entries by their target shard index.
func groupEntriesByShard(entries []*index.VectorEntry) [shardCount][]*index.VectorEntry {
	var counts [shardCount]int
	for _, entry := range entries {
		counts[shardForID(entry.ID)]++
	}
	// Partition a flat pointer array into disjoint, capacity-limited lanes.
	var groups [shardCount][]*index.VectorEntry
	slots := make([]*index.VectorEntry, len(entries))
	for i, n := range counts {
		groups[i] = slots[:0:n]
		slots = slots[n:]
	}
	for _, entry := range entries {
		i := shardForID(entry.ID)
		groups[i] = append(groups[i], entry)
	}
	return groups
}

// initShards creates N independent shard storage collections and indexes for a collection.
// Each shard gets its own storage collection and index for true parallelism.
func (c *Collection) initShards(storageEngine storage.Engine, shardStorageNames []string, engineConfig *storage.CollectionConfig) error {
	c.shards = make([]shard, shardCount)

	for i := 0; i < shardCount; i++ {
		// Create shard storage collection
		shardStorage, err := storageEngine.CreateCollection(shardStorageNames[i], engineConfig)
		if err != nil {
			return fmt.Errorf("failed to create shard %d storage: %w", i, err)
		}

		// Create index provider for this shard's storage
		provider, _ := shardStorage.(interface {
			GetByOrdinal(uint32) ([]float32, error)
			Distance([]float32, uint32) (float32, error)
		})

		// Create index for this shard
		idx, err := createIndexForCollection(c.config, provider)
		if err != nil {
			shardStorage.Close()
			return fmt.Errorf("failed to create shard %d index: %w", i, err)
		}

		c.shards[i] = shard{
			name:    shardStorageNames[i],
			storage: shardStorage,
			index:   idx,
		}
	}

	return nil
}

// getShard returns the shard for a given vector ID.
func (c *Collection) getShard(id string) *shard {
	return &c.shards[shardForID(id)]
}

// shardStorageNames returns the storage collection names for all shards of a parent.
func shardStorageNames(parent string) []string {
	names := make([]string, shardCount)
	for i := 0; i < shardCount; i++ {
		names[i] = shardName(parent, i)
	}
	return names
}
