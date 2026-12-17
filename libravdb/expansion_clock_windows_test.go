package libravdb

import (
	"golang.org/x/sys/windows"
	"syscall"
	"unsafe"
)

func init() {
	dll := windows.NewLazySystemDLL("kernel32.dll")
	counter := dll.NewProc("QueryPerformanceCounter")
	var freq, ticks int64
	if ok, _, _ := dll.NewProc("QueryPerformanceFrequency").Call(uintptr(unsafe.Pointer(&freq))); ok == 0 || freq == 0 {
		panic("performance counter unavailable")
	}
	// Only used by the serial latency benchmark.
	addr := counter.Addr()
	args := []uintptr{uintptr(unsafe.Pointer(&ticks))}
	expansionClock = func() int64 {
		syscall.SyscallN(addr, args...)
		return ticks/freq*1e9 + ticks%freq*1e9/freq
	}
}
