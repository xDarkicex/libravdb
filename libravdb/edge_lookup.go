package libravdb

import (
	"context"
	"errors"
	"fmt"
	"hash/maphash"
	"math"
	"math/bits"

	"github.com/xDarkicex/memory"
)

// A qualified single-table batch can borrow the input strings until
// resolution finishes. Slots hold only column positions and node IDs.
type endpointCache struct {
	arena            *memory.Arena
	seed             maphash.Seed
	slots            []endpointSlot
	sources, targets []string
	col              *Collection
	row              int
}
type endpointSlot struct {
	node     uint64
	position uint32
}

func newEndpointCache(b edgeInput) *endpointCache {
	n := len(b.Targets)
	if n < 16384 || n > math.MaxUint32/2 || b.SourceTables == nil || b.fanout != nil {
		return nil
	}
	table := b.SourceTables[0]
	for i := range b.Targets {
		if b.SourceTables[i] != table || b.TargetTables[i] != table {
			return nil
		}
	}
	// Four probes, with eviction on collision. Even an adversarial batch
	// cannot force an unbounded search or retain all distinct endpoints.
	size := 1 << min(21, bits.Len(uint(n/2)))
	a, err := memory.NewArena(uint64(size)*16, 64)
	if err != nil {
		return nil
	}
	slots, err := memory.ArenaSlice[endpointSlot](a, size)
	if err != nil {
		_ = a.Free()
		return nil
	}
	return &endpointCache{arena: a, seed: maphash.MakeSeed(), slots: slots[:size], sources: b.Sources, targets: b.Targets}
}

func (c *endpointCache) lookup(ctx context.Context, db *Database, k endpointKey) (edgeEndpoint, error) {
	hash := maphash.String(c.seed, k.id)
	mask := uint64(len(c.slots) - 1)
	var slot *endpointSlot
	for i := uint64(0); i < 4; i++ {
		slot = &c.slots[(hash+i)&mask]
		if slot.node == 0 {
			break
		}
		ids := c.sources
		if slot.position&1 != 0 {
			ids = c.targets
		}
		if ids[slot.position>>1] == k.id {
			return edgeEndpoint{c.col, slot.node}, nil
		}
	}
	v, err := lookupEdgeNode(ctx, db, k.collection, k.id)
	if errors.Is(err, ErrRecordNotFound) {
		return edgeEndpoint{}, fmt.Errorf("%w: %s", ErrRecordNotFound, k.id)
	}
	if err != nil {
		return edgeEndpoint{}, err
	}
	c.col = v.col
	pos := uint32(c.row) * 2
	if c.sources[c.row] != k.id {
		pos++
	}
	*slot = endpointSlot{v.id, pos}
	return v, nil
}
