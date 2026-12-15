package hnsw

import (
	"bytes"
	"context"
	"encoding/binary"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/xDarkicex/libravdb/internal/util"
)

func TestReadNodesOwnsOffHeapMemory(t *testing.T) {
	idx, err := NewHNSW(&Config{Dimension: 2, M: 8, EfConstruction: 32, EfSearch: 16, ML: 1, Metric: util.L2Distance})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := idx.Close(); err != nil {
			t.Error(err)
		}
	})
	var data bytes.Buffer
	ids := []string{"a", strings.Repeat("x", 64), strings.Repeat("y", 65), "last"}
	write := func(value any) {
		if err := binary.Write(&data, binary.LittleEndian, value); err != nil {
			t.Fatal(err)
		}
	}
	write(uint32(len(ids)))
	for i, id := range ids {
		write(uint8(1))
		write(uint32(i))
		write(uint32(len(id)))
		data.WriteString(id)
		write(uint32(2))
		write(float32(1))
		write(float32(2))
		write(uint32(0))
	}
	if err := idx.readNodes(context.Background(), &data); err != nil {
		t.Fatal(err)
	}
	runtime.GC()
	for i, id := range ids {
		if got := idx.ordinalToID.Get(uint32(i)); got != id {
			t.Fatalf("node %d ID = %q, want %q", i, got, id)
		}
	}
	if node := idx.nodes.Get(0); node == nil || node.Ordinal != 0 || node.Level != 0 {
		t.Fatalf("invalid restored node: %+v", node)
	}
}

func TestLoadRejectsIncompatibleConfig(t *testing.T) {
	base := Config{Dimension: 2, M: 8, EfConstruction: 32, EfSearch: 16, ML: 1, Metric: util.L2Distance}
	source, err := NewHNSW(&base)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := source.Close(); err != nil {
			t.Error(err)
		}
	})
	path := filepath.Join(t.TempDir(), "index.hnsw")
	if err := source.SaveToDisk(context.Background(), path); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name   string
		change func(*Config)
	}{
		{"m", func(c *Config) { c.M = 4 }},
		{"dimension", func(c *Config) { c.Dimension = 3 }},
		{"metric", func(c *Config) { c.Metric = util.CosineDistance }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			config := base
			tc.change(&config)
			target, err := NewHNSW(&config)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() {
				if err := target.Close(); err != nil {
					t.Error(err)
				}
			})
			if err := target.LoadFromDisk(context.Background(), path); err == nil {
				t.Fatal("load succeeded with incompatible config")
			}
		})
	}
}
