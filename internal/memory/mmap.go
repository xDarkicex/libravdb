//go:build linux || darwin || freebsd || netbsd || openbsd

package memory

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"golang.org/x/sys/unix"
)

// MemoryMap represents a memory-mapped file
type MemoryMap struct {
	file     *os.File
	path     string
	data     []byte
	size     int64
	mu       sync.RWMutex
	readOnly bool
}

// NewMemoryMap creates a new memory map for the given file
func NewMemoryMap(path string, size int64, readOnly bool) (*MemoryMap, error) {
	// Ensure directory exists
	if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
		return nil, fmt.Errorf("failed to create directory: %w", err)
	}

	// Open or create file
	var file *os.File
	var err error

	if readOnly {
		file, err = os.OpenFile(path, os.O_RDONLY, 0644)
	} else {
		file, err = os.OpenFile(path, os.O_RDWR|os.O_CREATE, 0644)
		if err == nil && size > 0 {
			// Ensure file is large enough
			if err := file.Truncate(size); err != nil {
				file.Close()
				return nil, fmt.Errorf("failed to truncate file: %w", err)
			}
		}
	}

	if err != nil {
		return nil, fmt.Errorf("failed to open file: %w", err)
	}

	// Get actual file size if not specified
	if size == 0 {
		stat, err := file.Stat()
		if err != nil {
			file.Close()
			return nil, fmt.Errorf("failed to stat file: %w", err)
		}
		size = stat.Size()
	}

	if size <= 0 {
		file.Close()
		return nil, fmt.Errorf("cannot memory map empty or invalid sized file")
	}

	// Memory map the file
	prot := unix.PROT_READ
	if !readOnly {
		prot |= unix.PROT_WRITE
	}

	data, err := unix.Mmap(int(file.Fd()), 0, int(size), prot, unix.MAP_SHARED)
	if err != nil {
		file.Close()
		return nil, fmt.Errorf("failed to mmap file: %w", err)
	}

	return &MemoryMap{
		file:     file,
		data:     data,
		size:     size,
		path:     path,
		readOnly: readOnly,
	}, nil
}

// Data returns the memory-mapped data
func (m *MemoryMap) Data() []byte {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.data
}

// Size returns the size of the memory-mapped region
func (m *MemoryMap) Size() int64 {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.size
}

// Path returns the file path
func (m *MemoryMap) Path() string {
	return m.path
}

// IsReadOnly returns true if the mapping is read-only
func (m *MemoryMap) IsReadOnly() bool {
	return m.readOnly
}

// Sync flushes changes to disk
func (m *MemoryMap) Sync() error {
	m.mu.RLock()
	defer m.mu.RUnlock()

	if m.data == nil {
		return fmt.Errorf("memory map is closed")
	}

	if m.readOnly {
		return nil // No need to sync read-only mappings
	}

	// Use msync to flush changes
	if err := unix.Msync(m.data, unix.MS_SYNC); err != nil {
		return fmt.Errorf("msync failed: %w", err)
	}

	return nil
}

// Close unmaps the memory and closes the file
func (m *MemoryMap) Close() error {
	m.mu.Lock()
	defer m.mu.Unlock()

	var err error

	// Unmap memory
	if m.data != nil {
		if unmapErr := unix.Munmap(m.data); unmapErr != nil {
			err = fmt.Errorf("failed to unmap memory: %w", unmapErr)
		}
		m.data = nil
	}

	// Close file
	if m.file != nil {
		if closeErr := m.file.Close(); closeErr != nil && err == nil {
			err = fmt.Errorf("failed to close file: %w", closeErr)
		}
		m.file = nil
	}

	return err
}

// Resize changes the mapping size. Stop using slices returned by Data before resizing.
func (m *MemoryMap) Resize(newSize int64) error {
	m.mu.Lock()
	defer m.mu.Unlock()

	if m.readOnly {
		return fmt.Errorf("cannot resize read-only mapping")
	}

	if m.data == nil {
		return fmt.Errorf("memory map is closed")
	}

	if newSize <= 0 || int64(int(newSize)) != newSize {
		return fmt.Errorf("invalid mapping size: %d", newSize)
	}
	if newSize == m.size {
		return nil
	}

	// Grow the file before exposing new pages. For a shrink, prepare the
	// smaller mapping first so a failed mmap cannot leave a truncated view.
	if newSize > m.size {
		if err := m.file.Truncate(newSize); err != nil {
			return fmt.Errorf("failed to grow file: %w", err)
		}
		if data := tryGrowMapping(m.data, int(newSize)); data != nil {
			m.data, m.size = data, newSize
			return nil
		}
	}

	data, err := unix.Mmap(int(m.file.Fd()), 0, int(newSize),
		unix.PROT_READ|unix.PROT_WRITE, unix.MAP_SHARED)
	if err != nil {
		return fmt.Errorf("failed to remap file: %w", err)
	}
	if newSize < m.size {
		if err := m.file.Truncate(newSize); err != nil {
			unix.Munmap(data)
			return fmt.Errorf("failed to shrink file: %w", err)
		}
	}
	err = unix.Munmap(m.data)
	m.data = data
	m.size = newSize
	return err
}

// MemoryMapManager manages multiple memory mappings
type MemoryMapManager struct {
	mappings map[string]*MemoryMap
	basePath string
	mu       sync.RWMutex
}

// NewMemoryMapManager creates a new memory map manager
func NewMemoryMapManager(basePath string) *MemoryMapManager {
	return &MemoryMapManager{
		mappings: make(map[string]*MemoryMap),
		basePath: basePath,
	}
}

// validateMappingName rejects names that would escape basePath via path
// traversal. Names must be non-empty, single path components, and free of
// reserved names and ".." sequences.
func validateMappingName(name string) error {
	if name == "" {
		return fmt.Errorf("mapping name must not be empty")
	}
	if name == "." || name == ".." {
		return fmt.Errorf("mapping name %q is reserved", name)
	}
	if strings.ContainsAny(name, `/\`) {
		return fmt.Errorf("mapping name %q must not contain path separators", name)
	}
	if filepath.Clean(name) != name {
		return fmt.Errorf("mapping name %q must not contain traversal sequences", name)
	}
	return nil
}

// CreateMapping creates a new memory mapping
func (m *MemoryMapManager) CreateMapping(name string, size int64, readOnly bool) (*MemoryMap, error) {
	if err := validateMappingName(name); err != nil {
		return nil, err
	}

	m.mu.Lock()
	defer m.mu.Unlock()

	if _, exists := m.mappings[name]; exists {
		return nil, fmt.Errorf("mapping %s already exists", name)
	}

	path := filepath.Join(m.basePath, name+".mmap")
	mapping, err := NewMemoryMap(path, size, readOnly)
	if err != nil {
		return nil, fmt.Errorf("failed to create mapping: %w", err)
	}

	m.mappings[name] = mapping
	return mapping, nil
}

// GetMapping returns an existing memory mapping
func (m *MemoryMapManager) GetMapping(name string) (*MemoryMap, bool) {
	m.mu.RLock()
	defer m.mu.RUnlock()

	mapping, exists := m.mappings[name]
	return mapping, exists
}

// RemoveMapping removes and closes a memory mapping
func (m *MemoryMapManager) RemoveMapping(name string) error {
	m.mu.Lock()
	defer m.mu.Unlock()

	mapping, exists := m.mappings[name]
	if !exists {
		return fmt.Errorf("mapping %s not found", name)
	}

	if err := mapping.Close(); err != nil {
		return fmt.Errorf("failed to close mapping: %w", err)
	}

	delete(m.mappings, name)

	// Remove the file
	if err := os.Remove(mapping.Path()); err != nil && !os.IsNotExist(err) {
		return fmt.Errorf("failed to remove mapping file: %w", err)
	}

	return nil
}

// TotalSize returns the total size of all mappings
func (m *MemoryMapManager) TotalSize() int64 {
	m.mu.RLock()
	defer m.mu.RUnlock()

	var total int64
	for _, mapping := range m.mappings {
		total += mapping.Size()
	}
	return total
}

// Close closes all mappings
func (m *MemoryMapManager) Close() error {
	m.mu.Lock()
	defer m.mu.Unlock()

	var firstErr error
	for name, mapping := range m.mappings {
		if err := mapping.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
		delete(m.mappings, name)
	}

	return firstErr
}
