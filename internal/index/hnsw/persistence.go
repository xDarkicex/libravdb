package hnsw

import (
	"bufio"
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"hash/crc32"
	"io"
	"os"
	"path/filepath"
	"slices"
	"sync/atomic"
	"time"
	"unsafe"

	"github.com/xDarkicex/libravdb/internal/util"
)

const (
	// File format constants
	ChunkSize = 1000 // Process nodes in batches
)

var HNSWMagicBytes = []byte("LIBRAHNS")

// Core serialization functions
func (h *Index) saveToDiskImpl(ctx context.Context, path string) error {
	return h.saveToDiskWithoutLock(ctx, path)
}

// saveToDiskWithoutLock saves to disk without acquiring locks (must be called with lock held)
func (h *Index) saveToDiskWithoutLock(ctx context.Context, path string) error {
	// Ensure directory exists
	if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
		return fmt.Errorf("failed to create directory: %w", err)
	}

	return atomicWrite(path, func(file *os.File) error {
		writer := bufio.NewWriter(file)
		defer writer.Flush()

		// Write in order: header, config, nodes, links, metadata
		if err := h.writeHeader(writer); err != nil {
			return fmt.Errorf("failed to write header: %w", err)
		}

		if err := h.writeConfig(writer); err != nil {
			return fmt.Errorf("failed to write config: %w", err)
		}

		if err := h.writeNodes(writer); err != nil {
			return fmt.Errorf("failed to write nodes: %w", err)
		}

		if err := h.writeLinks(writer); err != nil {
			return fmt.Errorf("failed to write links: %w", err)
		}

		if err := h.writeMetadata(writer); err != nil {
			return fmt.Errorf("failed to write metadata: %w", err)
		}

		return nil
	})
}

func (h *Index) loadFromDiskImpl(ctx context.Context, path string) error {
	if err := validateFileFormat(path); err != nil {
		return fmt.Errorf("invalid file format: %w", err)
	}

	file, err := os.Open(path)
	if err != nil {
		return fmt.Errorf("failed to open file: %w", err)
	}
	defer file.Close()

	reader := bufio.NewReader(file)

	// Read in order: header, config, nodes, links, metadata
	if err := h.readHeader(reader); err != nil {
		return fmt.Errorf("failed to read header: %w", err)
	}

	if err := h.readConfig(reader); err != nil {
		return fmt.Errorf("failed to read config: %w", err)
	}

	// Always restore a local raw vector store during load so the persisted
	// index can answer searches even before external storage is populated.
	if h.rawVectorStore == nil {
		switch h.config.RawVectorStore {
		case "", RawVectorStoreMemory:
			h.rawVectorStore = NewInMemoryRawVectorStoreWithCapacity(h.config.Dimension, h.config.RawStoreCap)
		case RawVectorStoreSlabby:
			store, err := NewSlabbyRawVectorStore(h.config.Dimension, h.config.RawStoreCap)
			if err != nil {
				return fmt.Errorf("failed to create slabby raw vector store: %w", err)
			}
			h.rawVectorStore = store
		default:
			return fmt.Errorf("unsupported raw vector store backend: %s", h.config.RawVectorStore)
		}
	}

	if err := h.readNodes(ctx, reader); err != nil {
		return fmt.Errorf("failed to read nodes: %w", err)
	}

	if err := h.readLinks(ctx, reader); err != nil {
		return fmt.Errorf("failed to read links: %w", err)
	}

	if err := h.readMetadata(reader); err != nil {
		return fmt.Errorf("failed to read metadata: %w", err)
	}

	// Rebuild internal state after loading
	if err := h.rebuildIndexState(false); err != nil {
		return fmt.Errorf("failed to rebuild index state: %w", err)
	}

	return nil
}

func (h *Index) writeHeader(writer io.Writer) error {
	// Magic bytes (8 bytes)
	if _, err := writer.Write(HNSWMagicBytes); err != nil {
		return err
	}

	// Format version (4 bytes)
	if err := binary.Write(writer, binary.LittleEndian, uint32(FormatVersion)); err != nil {
		return err
	}

	// Timestamp (8 bytes)
	timestamp := time.Now().Unix()
	if err := binary.Write(writer, binary.LittleEndian, int64(timestamp)); err != nil {
		return err
	}

	// CRC32 placeholder (4 bytes) - will be updated later
	crc := h.calculateCRC32()
	if err := binary.Write(writer, binary.LittleEndian, crc); err != nil {
		return err
	}

	return nil
}

func (h *Index) writeConfig(writer io.Writer) error {
	// Write index parameters
	if err := binary.Write(writer, binary.LittleEndian, uint32(h.config.M)); err != nil {
		return err
	}
	if err := binary.Write(writer, binary.LittleEndian, uint32(h.config.EfConstruction)); err != nil {
		return err
	}
	if err := binary.Write(writer, binary.LittleEndian, uint32(h.config.EfSearch)); err != nil {
		return err
	}
	if err := binary.Write(writer, binary.LittleEndian, uint32(16)); err != nil { // MaxLevels hardcoded for now
		return err
	}

	// Write dimension
	if err := binary.Write(writer, binary.LittleEndian, uint32(h.config.Dimension)); err != nil {
		return err
	}

	// Write metric type (as uint32)
	if err := binary.Write(writer, binary.LittleEndian, uint32(h.config.Metric)); err != nil {
		return err
	}

	return nil
}

func (h *Index) writeNodes(writer io.Writer) error {
	if h.pqMmap != nil {
		h.pqMmap.PrepareScan()
	}
	// Write total node count
	nodeCount := uint32(h.nodes.Len())
	if err := binary.Write(writer, binary.LittleEndian, nodeCount); err != nil {
		return err
	}

	// Write nodes in chunks for memory efficiency
	for i := 0; i < h.nodes.Len(); i += ChunkSize {
		end := i + ChunkSize
		if end > h.nodes.Len() {
			end = h.nodes.Len()
		}

		for j := i; j < end; j++ {
			node := h.nodes.Get(uint32(j))
			if node == nil {
				// Write marker for nil node
				if err := binary.Write(writer, binary.LittleEndian, uint8(0)); err != nil {
					return err
				}
				continue
			}

			// Write marker for valid node
			if err := binary.Write(writer, binary.LittleEndian, uint8(1)); err != nil {
				return err
			}

			if err := binary.Write(writer, binary.LittleEndian, node.Ordinal); err != nil {
				return err
			}

			idBytes := []byte(h.ordinalToID.Get(node.Ordinal))
			if err := binary.Write(writer, binary.LittleEndian, uint32(len(idBytes))); err != nil {
				return err
			}
			if _, err := writer.Write(idBytes); err != nil {
				return err
			}

			vector, err := h.getNodeVectorLocal(node)
			if err != nil {
				return fmt.Errorf("failed to get node vector for persistence: %w", err)
			}

			// Write vector dimension and data
			if err := binary.Write(writer, binary.LittleEndian, uint32(len(vector))); err != nil {
				return err
			}
			if len(vector) > 0 {
				vectorBytes := unsafe.Slice((*byte)(unsafe.Pointer(&vector[0])), len(vector)*4)
				if _, err := writer.Write(vectorBytes); err != nil {
					return err
				}
			}

			// Write level
			if err := binary.Write(writer, binary.LittleEndian, uint32(node.Level)); err != nil {
				return err
			}
		}
	}

	return nil
}

func (h *Index) writeLinks(writer io.Writer) error {
	// Count nodes with links
	nodeCount := 0
	for i := 0; i < h.nodes.Len(); i++ {
		node := h.nodes.Get(uint32(i))
		if node == nil {
			continue
		}
		if node != nil && (node.Level+1) > 0 {
			nodeCount++
		}
	}

	// Write total node count with links
	if err := binary.Write(writer, binary.LittleEndian, uint32(nodeCount)); err != nil {
		return err
	}

	// Write links for each node
	for i := 0; i < h.nodes.Len(); i++ {
		node := h.nodes.Get(uint32(i))
		if node == nil {
			continue
		}
		if node == nil || (node.Level+1) == 0 {
			continue
		}

		// Write node index
		if err := binary.Write(writer, binary.LittleEndian, uint32(i)); err != nil {
			return err
		}

		// Write number of levels
		if err := binary.Write(writer, binary.LittleEndian, uint32((node.Level + 1))); err != nil {
			return err
		}

		// Write each level's connections
		for level := 0; level <= node.Level; level++ {
			connections := h.getNodeLinks(node, level)
			if err := binary.Write(writer, binary.LittleEndian, uint32(level)); err != nil {
				return err
			}
			if err := binary.Write(writer, binary.LittleEndian, uint32(len(connections))); err != nil {
				return err
			}

			for _, connIndex := range connections {
				if err := binary.Write(writer, binary.LittleEndian, connIndex); err != nil {
					return err
				}
			}
		}
	}

	return nil
}

func (h *Index) writeMetadata(writer io.Writer) error {
	// Write entry point
	if h.getEntryPoint() != nil {
		if err := binary.Write(writer, binary.LittleEndian, uint8(1)); err != nil {
			return err
		}
		if err := binary.Write(writer, binary.LittleEndian, h.getEntryPoint().Ordinal); err != nil {
			return err
		}
	} else {
		if err := binary.Write(writer, binary.LittleEndian, uint8(0)); err != nil {
			return err
		}
	}

	return nil
}

func (h *Index) calculateCRC32() uint32 {
	// Simple CRC32 calculation based on key parameters
	crc := crc32.NewIEEE()

	// Include key parameters in CRC
	_ = binary.Write(crc, binary.LittleEndian, uint32(h.config.M))
	_ = binary.Write(crc, binary.LittleEndian, uint32(h.config.EfConstruction))
	_ = binary.Write(crc, binary.LittleEndian, uint32(h.config.Dimension))
	_ = binary.Write(crc, binary.LittleEndian, uint32(h.nodes.Len()))

	return crc.Sum32()
}

// Atomic file operations
func atomicWrite(finalPath string, writeFunc func(*os.File) error) error {
	// 1. Write to temporary file
	tempPath := finalPath + ".tmp"
	file, err := os.Create(tempPath)
	if err != nil {
		return fmt.Errorf("failed to create temp file: %w", err)
	}

	// 2. Write all data
	writeErr := writeFunc(file)

	// 3. Sync and close
	if syncErr := file.Sync(); syncErr != nil && writeErr == nil {
		writeErr = syncErr
	}

	if closeErr := file.Close(); closeErr != nil && writeErr == nil {
		writeErr = closeErr
	}

	// 4. Clean up on error
	if writeErr != nil {
		os.Remove(tempPath)
		return fmt.Errorf("failed to write data: %w", writeErr)
	}

	// 5. Atomic rename
	if err := os.Rename(tempPath, finalPath); err != nil {
		os.Remove(tempPath)
		return fmt.Errorf("failed to rename temp file: %w", err)
	}

	return nil
}

func validateFileFormat(path string) error {
	file, err := os.Open(path)
	if err != nil {
		return fmt.Errorf("failed to open file: %w", err)
	}
	defer file.Close()

	// Read and validate magic bytes
	magic := make([]byte, 8)
	if _, err := io.ReadFull(file, magic); err != nil {
		return fmt.Errorf("failed to read magic bytes: %w", err)
	}

	if string(magic) != string(HNSWMagicBytes) {
		return fmt.Errorf("invalid magic number: expected %q, got %q", HNSWMagicBytes, magic)
	}

	// Read and validate version
	var version uint32
	if err := binary.Read(file, binary.LittleEndian, &version); err != nil {
		return fmt.Errorf("failed to read version: %w", err)
	}

	if version != FormatVersion {
		return fmt.Errorf("unsupported format version: expected %d, got %d", FormatVersion, version)
	}

	return nil
}

// Read functions for loading from disk
func (h *Index) readHeader(reader io.Reader) error {
	// Read magic bytes (already validated, but we must consume them from the reader)
	magic := make([]byte, 8)
	if _, err := io.ReadFull(reader, magic); err != nil {
		return err
	}

	// Read version (already validated)
	var version uint32
	if err := binary.Read(reader, binary.LittleEndian, &version); err != nil {
		return err
	}

	// Read timestamp
	var timestamp int64
	if err := binary.Read(reader, binary.LittleEndian, &timestamp); err != nil {
		return err
	}

	// Read CRC32 (for future validation)
	var crc uint32
	if err := binary.Read(reader, binary.LittleEndian, &crc); err != nil {
		return err
	}

	return nil
}

func (h *Index) readConfig(reader io.Reader) error {
	// Read index parameters
	var m, efConstruction, efSearch, maxLevels uint32
	if err := binary.Read(reader, binary.LittleEndian, &m); err != nil {
		return err
	}
	if err := binary.Read(reader, binary.LittleEndian, &efConstruction); err != nil {
		return err
	}
	if err := binary.Read(reader, binary.LittleEndian, &efSearch); err != nil {
		return err
	}
	if err := binary.Read(reader, binary.LittleEndian, &maxLevels); err != nil {
		return err
	}

	// Read dimension
	var dimension uint32
	if err := binary.Read(reader, binary.LittleEndian, &dimension); err != nil {
		return err
	}
	// Read metric type
	var metric uint32
	if err := binary.Read(reader, binary.LittleEndian, &metric); err != nil {
		return err
	}
	if int(m) != h.config.M {
		return fmt.Errorf("persisted M %d differs from configured M %d", m, h.config.M)
	}
	if int(dimension) != h.config.Dimension {
		return fmt.Errorf("persisted dimension %d differs from configured dimension %d", dimension, h.config.Dimension)
	}
	if util.DistanceMetric(metric) != h.config.Metric {
		return fmt.Errorf("persisted metric %d differs from configured metric %d", metric, h.config.Metric)
	}
	h.config.EfConstruction = int(efConstruction)
	h.config.EfSearch = int(efSearch)

	return nil
}

// Reuse the scalar buffer across a snapshot section. binary.Read
// allocates temporary storage for each scalar read through io.Reader.
func snapshotUint32Reader(r io.Reader) func(*uint32) error {
	var buf [4]byte
	return func(dst *uint32) error {
		if _, err := io.ReadFull(r, buf[:]); err != nil {
			return err
		}
		*dst = binary.LittleEndian.Uint32(buf[:])
		return nil
	}
}

func (h *Index) readNodes(ctx context.Context, reader io.Reader) error {
	return h.readNodesWithVectors(ctx, reader, nil)
}

const sharedPageSize = 256

func (h *Index) readNodesWithVectors(ctx context.Context, reader io.Reader, lookup func(string, []float32) ([]float32, error)) error {
	readUint32 := snapshotUint32Reader(reader)
	// Read total node count
	var nodeCount uint32
	if err := readUint32(&nodeCount); err != nil {
		return err
	}

	// Reuse scratch space for the marker, ordinal, ID length and short IDs.
	var scratch [64]byte
	// Put copies each vector into the index-owned store before reuse.
	vector := make([]float32, h.config.Dimension)
	// Read nodes
	for i := uint32(0); i < nodeCount; i++ {
		if i%1024 == 0 {
			select {
			case <-ctx.Done():
				return ctx.Err()
			default:
			}
		}

		if _, err := io.ReadFull(reader, scratch[:1]); err != nil {
			return err
		}
		if scratch[0] == 0 {
			continue
		}
		if _, err := io.ReadFull(reader, scratch[:8]); err != nil {
			return err
		}
		ordinal := binary.LittleEndian.Uint32(scratch[:4])
		idLen := binary.LittleEndian.Uint32(scratch[4:8])
		if idLen == 0 || uint64(idLen) > h.config.idMapKeyBytes() {
			return fmt.Errorf("invalid ID length %d", idLen)
		}
		idBytes := scratch[:]
		if idLen > uint32(len(idBytes)) {
			idBytes = make([]byte, idLen)
		}
		idBytes = idBytes[:idLen]
		if _, err := io.ReadFull(reader, idBytes); err != nil {
			return err
		}
		nodeID := string(idBytes)
		// Read vector dimension
		var vectorLen uint32
		if err := readUint32(&vectorLen); err != nil {
			return err
		}

		if vectorLen == 0 || int(vectorLen) != len(vector) {
			return fmt.Errorf("invalid vector dimension %d", vectorLen)
		}
		raw := unsafe.Slice((*byte)(unsafe.Pointer(&vector[0])), int(vectorLen)*4)
		if _, err := io.ReadFull(reader, raw); err != nil {
			return err
		}

		// Read level
		var level uint32
		if err := readUint32(&level); err != nil {
			return err
		}
		if level >= MaxLevel {
			return fmt.Errorf("node level %d exceeds maximum %d", level, MaxLevel-1)
		}

		// The segmented registry is off-heap and cannot keep Go heap nodes alive.
		slot, err := h.nodeSFL.Allocate()
		if err != nil {
			return fmt.Errorf("allocate restored node: %w", err)
		}
		node := (*Node)(unsafe.Pointer(&slot[SFLMetadataOverhead]))
		*node = Node{
			Ordinal: ordinal,
			Level:   int(level),
			Slot:    SentinelNodeID,
		}
		var shared []float32
		if lookup != nil {
			v, err := lookup(nodeID, vector)
			if err != nil {
				h.releaseUnpublishedNode(node)
				return err
			}
			// Cosine indexes may contain normalized values while records retain
			// the original vector. Never replace one representation with another.
			if len(v) == len(vector) && bytes.Equal(raw, unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), len(raw))) {
				shared = v
			}
		}
		if shared != nil {
			if h.sharedVectors == nil {
				h.sharedVectors = make([]*[sharedPageSize]*float32, (nodeCount+sharedPageSize-1)/sharedPageSize)
			}
			page := ordinal / sharedPageSize
			if h.sharedVectors[page] == nil {
				h.sharedVectors[page] = new([sharedPageSize]*float32)
			}
			h.sharedVectors[page][ordinal%sharedPageSize] = &shared[0]
			h.sharedCount++
			node.setVector(shared)
		} else if h.rawVectorStore != nil {
			ref, err := h.rawVectorStore.Put(vector)
			if err != nil {
				h.releaseUnpublishedNode(node)
				return fmt.Errorf("failed to restore raw vector into store: %w", err)
			}
			node.Slot = ref.Slot
			vec, err := h.rawVectorStore.Get(ref)
			if err != nil || len(vec) != h.config.Dimension {
				h.releaseUnpublishedNode(node)
				return fmt.Errorf("invalid restored vector for ordinal %d: %v", ordinal, err)
			}
			node.setVector(vec)
		}

		h.nodes.Set(ordinal, node)
		if nodeID != "" {
			node := h.nodes.Get(ordinal)
			if err := h.idToIndex.PutString(nodeID, node); err != nil {
				return fmt.Errorf("restore node ID %q: %w", nodeID, err)
			}
			h.ordinalToID.Set(ordinal, nodeID)
		}

	}

	return nil
}

func (h *Index) readLinks(ctx context.Context, reader io.Reader) error {
	readUint32 := snapshotUint32Reader(reader)
	// Read total node count with links
	var nodeCount uint32
	if err := readUint32(&nodeCount); err != nil {
		return err
	}

	// Reuse one buffer for whole adjacency lists, decoding little-endian
	// ordinals without a binary.Read allocation for every edge.
	var edges []byte
	// Read links for each node
	for i := uint32(0); i < nodeCount; i++ {
		if i%1024 == 0 {
			select {
			case <-ctx.Done():
				return ctx.Err()
			default:
			}
		}

		// Read node index
		var nodeIndex uint32
		if err := readUint32(&nodeIndex); err != nil {
			return err
		}

		// Validate node index
		if int(nodeIndex) >= h.nodes.Len() || h.nodes.Get(nodeIndex) == nil {
			return fmt.Errorf("invalid node index: %d", nodeIndex)
		}

		node := h.nodes.Get(nodeIndex)

		// Read number of levels
		var levelCount uint32
		if err := readUint32(&levelCount); err != nil {
			return err
		}

		// Initialize links for this node. Allocate from SFL (not Go heap)
		// so freeNodeLinks can safely deallocate them during Delete.
		h.initNodeArrays(node, node.Level, h.config.M)
		for j := uint32(0); j < levelCount; j++ {
			var level uint32
			if err := readUint32(&level); err != nil {
				return err
			}

			var connectionCount uint32
			if err := readUint32(&connectionCount); err != nil {
				return err
			}

			if int(level) < (node.Level + 1) {
				maxCount := uint32(linkArrayCapacity(h.config.M, int(level)))
				if connectionCount > maxCount {
					return fmt.Errorf("connection count %d exceeds level %d capacity %d", connectionCount, level, maxCount)
				}
				size := int(connectionCount) * 4
				if cap(edges) < size {
					edges = make([]byte, int(maxCount)*4)
				}
				if _, err := io.ReadFull(reader, edges[:size]); err != nil {
					return err
				}
				// Older graphs may contain redundant self edges and repeated neighbors.
				valid := unsafe.Slice(node.Links[level], int(maxCount))[:0]
				for offset := 0; offset < size; offset += 4 {
					target := binary.LittleEndian.Uint32(edges[offset:])
					if target != nodeIndex && !slices.Contains(valid, target) {
						valid = append(valid, target)
					}
				}
				atomic.StoreUint32(&node.LinkCounts[level], uint32(len(valid)))
			} else {
				// Skip the bytes if the level is invalid, to keep reader in sync
				for k := uint32(0); k < connectionCount; k++ {
					var dummy uint32
					if err := readUint32(&dummy); err != nil {
						return err
					}
				}
			}
		}
	}

	return nil
}

func (h *Index) readMetadata(reader io.Reader) error {
	// Read entry point marker
	var hasEntryPoint uint8
	if err := binary.Read(reader, binary.LittleEndian, &hasEntryPoint); err != nil {
		return err
	}

	if hasEntryPoint == 1 {
		var entryPointOrdinal uint32
		if err := binary.Read(reader, binary.LittleEndian, &entryPointOrdinal); err != nil {
			return err
		}
		if int(entryPointOrdinal) < h.nodes.Len() {
			h.setEntryPoint(h.nodes.Get(entryPointOrdinal))
		}
	}

	return nil
}

// rebuildIndexState reconstructs internal state after loading from disk
func (h *Index) rebuildIndexState(privateSnapshot bool) error {
	// Reset state
	h.size.Store(0)
	h.nextOrdinal.Store(0)
	// Keep the serialized entry point when several nodes share the top level.

	// Rebuild state from loaded nodes
	for i := 0; i < h.nodes.Len(); i++ {
		node := h.nodes.Get(uint32(i))
		if node == nil {
			continue
		}
		if node != nil {
			h.size.Add(1)
			if h.provider == nil && node.Ordinal >= h.nextOrdinal.Load() {
				h.nextOrdinal.Store(node.Ordinal + 1)
			}
			// Note: idToIndex and ordinalToID are already populated during readNodes

			// Set entry point (highest level node, or first high-level node found)
			if h.getEntryPoint() == nil || node.Level > h.getEntryPoint().Level {
				h.setEntryPoint(node)
			}
		}
	}

	// Rebuild Backlinks
	// We no longer clear Backlinks since newNodeArrays already sets them to SentinelNodeID
	for i := 0; i < h.nodes.Len(); i++ {
		node := h.nodes.Get(uint32(i))
		if node == nil {
			continue
		}
		if node != nil {
			for level := 0; level <= node.Level; level++ {
				links := h.getNodeLinks(node, level)
				for _, linkID := range links {
					if int(linkID) < h.nodes.Len() {
						linkNode := h.nodes.Get(linkID)
						if linkNode != nil && level < (linkNode.Level+1) {
							// Byte snapshots are private until recovery finishes. readLinks
							// already deduplicated each source list, so every reverse edge
							// is unique. Keep the same capacity and insertion order.
							if privateSnapshot {
								capacity := linkArrayCapacity(h.config.M, level)
								count := linkNode.BacklinkCounts[level]
								if int(count) < capacity {
									unsafe.Slice(linkNode.Backlinks[level], capacity)[count] = uint32(i)
									linkNode.BacklinkCounts[level] = count + 1
								}
								continue
							}
							h.appendWithSpinlock(linkNode, linkNode.Backlinks[level], uint32(i), h.config.M, level)
						}
					}
				}
			}
		}
	}

	return nil
}
