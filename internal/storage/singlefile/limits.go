package singlefile

import (
	"fmt"
	"math"
)

const (
	// Keep the allocation guard for WAL, indexes and other non-snapshot chunks.
	maxChunkSize = 2 << 30
	// Leave room for the header within signed file offsets.
	maxSnapshotSize = math.MaxInt64 - 16

	// maxIndexEntrySize is the maximum allowed size for a single index's serialized state (1 GiB)
	maxIndexEntrySize = 1 * 1024 * 1024 * 1024
)

func chunkLimit(kind uint16) uint64 {
	if kind == chunkTypeSnapshot {
		return maxSnapshotSize
	}
	return maxChunkSize
}

// Check before narrowing a length or writing any part of a chunk.
func checkChunkSize(kind uint16, size uint64) error {
	if limit := chunkLimit(kind); size > limit {
		return fmt.Errorf("chunk size %d exceeds limit %d (kind %d)", size, limit, kind)
	}
	return nil
}
