//go:build !windows

package memory

func (*MemoryMap) PrepareScan()                 {}
func (*MemoryMap) PrepareScatter([]uint32, int) {}
