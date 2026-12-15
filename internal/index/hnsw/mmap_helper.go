package hnsw

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"math"
	"os"

	internalmemory "github.com/xDarkicex/libravdb/internal/memory"
)

func (h *Index) createMmapRawVectorStore(mmapPath string) (*MmapRawVectorStore, error) {
	// Open file for writing sequentially
	file, err := os.OpenFile(mmapPath, os.O_RDWR|os.O_CREATE|os.O_TRUNC, 0644)
	if err != nil {
		return nil, fmt.Errorf("failed to create vector mmap file: %w", err)
	}
	defer file.Close()

	bytesPerVector := h.config.Dimension * 4
	writer := bufio.NewWriterSize(file, 64<<10)
	row := make([]byte, bytesPerVector)
	active := 0

	for i := 0; i < h.nodes.Len(); i++ {
		node := h.nodes.Get(uint32(i))
		var vec []float32
		if node != nil {
			vec, err = h.getNodeVectorLocal(node)
			if err != nil {
				return nil, fmt.Errorf("get vector for ordinal %d: %w", node.Ordinal, err)
			}
		}
		if len(vec) == h.config.Dimension {
			for j, val := range vec {
				binary.LittleEndian.PutUint32(row[j*4:], math.Float32bits(val))
			}
			active++
		} else {
			// Preserve ordinal offsets for empty and deleted slots.
			clear(row)
		}
		if _, err := writer.Write(row); err != nil {
			return nil, err
		}
	}
	if err := writer.Flush(); err != nil {
		return nil, err
	}

	// Now memory map the file
	mmap, err := internalmemory.NewMemoryMap(mmapPath, 0, true)
	if err != nil {
		return nil, fmt.Errorf("failed to memory map vectors: %w", err)
	}

	return NewMmapRawVectorStore(h.config.Dimension, active, mmap), nil
}

func (h *Index) createMmapCompressedVectorStore(mmapPath string) (*internalmemory.MemoryMap, error) {
	file, err := os.OpenFile(mmapPath, os.O_RDWR|os.O_CREATE|os.O_TRUNC, 0644)
	if err != nil {
		return nil, fmt.Errorf("failed to create compressed vector mmap file: %w", err)
	}
	defer file.Close()

	numCodebooks := 1
	if h.config.Quantization != nil {
		numCodebooks = h.config.Quantization.Codebooks
	}
	bytesPerVector := numCodebooks // For typical PQ where 1 codebook = 1 byte
	writer := bufio.NewWriterSize(file, min(64<<10, h.nodes.Len()*bytesPerVector))
	zeros := make([]byte, bytesPerVector)

	for i := 0; i < h.nodes.Len(); i++ {
		node := h.nodes.Get(uint32(i))
		if node == nil || node.CompressedVector == nil {
			if _, err := writer.Write(zeros); err != nil {
				return nil, err
			}
			continue
		}

		if len(node.CompressedVector) != bytesPerVector {
			return nil, fmt.Errorf("compressed vector length %d mismatch expected %d", len(node.CompressedVector), bytesPerVector)
		}

		if _, err := writer.Write(node.CompressedVector); err != nil {
			return nil, err
		}
	}
	if err := writer.Flush(); err != nil {
		return nil, err
	}

	// Now memory map the file
	mmap, err := internalmemory.NewMemoryMap(mmapPath, 0, true)
	if err != nil {
		return nil, fmt.Errorf("failed to memory map compressed vectors: %w", err)
	}

	// Slice into mmap data
	data := mmap.Data()
	for i := 0; i < h.nodes.Len(); i++ {
		node := h.nodes.Get(uint32(i))
		if node != nil && node.CompressedVector != nil {
			offset := int64(i) * int64(bytesPerVector)
			node.CompressedVector = data[offset : offset+int64(bytesPerVector)]
		}
	}

	return mmap, nil
}
