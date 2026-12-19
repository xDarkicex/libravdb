package main

import (
	"testing"
	"unsafe"

	"golang.org/x/sys/windows"
)

var processMemory = windows.NewLazySystemDLL("kernel32.dll").NewProc("K32GetProcessMemoryInfo")

func processCounters(t *testing.T) (uint64, uint64, uint32) {
	var counters struct {
		size, faults  uint32
		peak, current uintptr
		quota         [6]uintptr
	}
	counters.size = uint32(unsafe.Sizeof(counters))
	ok, _, err := processMemory.Call(uintptr(windows.CurrentProcess()), uintptr(unsafe.Pointer(&counters)), uintptr(counters.size))
	if ok == 0 {
		t.Fatal(err)
	}
	return uint64(counters.current), uint64(counters.peak), counters.faults
}

func residentBytes(t *testing.T) (uint64, uint64) {
	current, peak, _ := processCounters(t)
	return current, peak
}

func pageFaults(t *testing.T) uint32 {
	_, _, faults := processCounters(t)
	return faults
}
