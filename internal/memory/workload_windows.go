//go:build windows

package memory

import (
	"runtime"
	"sync/atomic"
	"time"
	"unsafe"

	"golang.org/x/sys/windows"
)

var prefetchVirtualMemory = windows.NewLazySystemDLL("kernel32.dll").NewProc("PrefetchVirtualMemory")

// Probe only pages the caller is about to use. Two slow touches filter out
// isolated scheduler pauses. This is a latency hint, not a residency test.
func slowPages(data []byte, offsets [3]int) bool {
	slow := 0
	for _, off := range offsets {
		start := PerformanceTick()
		atomic.LoadUint32((*uint32)(unsafe.Pointer(&data[off])))
		if PerformanceElapsed(start) >= 40*time.Microsecond {
			slow++
		}
	}
	return slow >= 2
}

var reopenFile = windows.NewLazySystemDLL("kernel32.dll").NewProc("ReOpenFile")

// PrepareScatter warms independent mapped pages. Reads are hints only:
// callers always consume the original mapping, including on I/O failure.
func (m *MemoryMap) PrepareScatter(slots []uint32, width int) {
	const page = 4096
	const depth = 8
	// This path fetches only the first page of each small code. Larger
	// records are better served by the mapping's ordinary read-ahead.
	if len(slots) < 32 || width <= 0 || width > 256 {
		return
	}
	m.mu.RLock()
	defer m.mu.RUnlock()
	if !m.readOnly || len(m.data) < 8<<20 {
		return
	}
	var pages [256]int
	n := 0
	var probes [3]int
	// Nearby codes benefit from normal read-ahead. Require a dispersed
	// batch and issue at most one request per 128 KiB region.
	slots = slots[:min(len(slots), len(pages))]
	// Collisions only suppress speculative hints. Avoid heap allocations
	// when inspecting warm batches on the search path.
	var seen [64]uint64
	for _, slot := range slots {
		if uint64(slot) >= uint64(len(m.data)/width) {
			continue
		}
		off := int(slot) * width
		p := off &^ (page - 1)
		if p > len(m.data)-page {
			continue
		}
		region := p >> 17
		word, bit := (region>>6)%len(seen), uint64(1)<<uint(region&63)
		if seen[word]&bit != 0 {
			continue
		}
		seen[word] |= bit
		if n < 3 {
			probes[n] = p
		}
		pages[n] = p
		n++
	}
	if n < 24 || n*2 < len(slots) || !slowPages(m.data, probes) || reopenFile.Find() != nil {
		return
	}
	// Reopen the mapped file object, never a possibly replaced pathname.
	raw, _, _ := reopenFile.Call(m.file.Fd(), windows.GENERIC_READ, windows.FILE_SHARE_READ|windows.FILE_SHARE_WRITE|windows.FILE_SHARE_DELETE, windows.FILE_FLAG_OVERLAPPED)
	h := windows.Handle(raw)
	if h == windows.InvalidHandle {
		return
	}
	defer windows.CloseHandle(h)
	var ops [depth]windows.Overlapped
	var buf [depth][page]byte
	var pin runtime.Pinner
	pin.Pin(&ops[0])
	pin.Pin(&buf[0][0])
	defer pin.Unpin()
	for i := range ops {
		ev, err := windows.CreateEvent(nil, 1, 0, nil)
		if err != nil {
			return
		}
		ops[i].HEvent = ev
		defer windows.CloseHandle(ev)
	}
	for pos := 3; pos < n; pos += depth {
		var pending [depth]bool
		failed := false
		for i, off := range pages[pos:min(pos+depth, n)] {
			op := &ops[i]
			op.Offset, op.OffsetHigh = uint32(off), uint32(uint64(off)>>32)
			var done uint32
			err := windows.ReadFile(h, buf[i][:], &done, op)
			if err == windows.ERROR_IO_PENDING {
				pending[i] = true
			} else if err != nil || done != page {
				failed = true
				break
			}
		}
		// Drain all pending requests before buffers or events can be reused.
		for i, wait := range pending {
			if wait {
				var done uint32
				if err := windows.GetOverlappedResult(h, &ops[i], &done, true); err != nil || done != page {
					failed = true
				}
			}
		}
		if failed {
			return
		}
	}
}

// PrepareScan hints a dense read of a large read-only mapping. Keep the
// window bounded even when the mapped index is much larger than RAM.
func (m *MemoryMap) PrepareScan() {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if !m.readOnly || len(m.data) < 8<<20 || !slowPages(m.data, [3]int{0, 1 << 20, 2 << 20}) {
		return
	}
	if prefetchVirtualMemory.Find() != nil {
		return
	}
	r := struct{ address, length uintptr }{uintptr(unsafe.Pointer(&m.data[0])), uintptr(min(len(m.data), 32<<20))}
	// A failed hint leaves the normal mapped read path intact.
	prefetchVirtualMemory.Call(uintptr(windows.CurrentProcess()), 1, uintptr(unsafe.Pointer(&r)), 0)
}
