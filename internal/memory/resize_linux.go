package memory

import "golang.org/x/sys/unix"

// Preserve populated page tables even if the kernel must move the mapping.
func tryGrowMapping(data []byte, size int) []byte {
	grown, err := unix.Mremap(data, size, unix.MREMAP_MAYMOVE)
	if err != nil {
		return nil
	}
	return grown
}
