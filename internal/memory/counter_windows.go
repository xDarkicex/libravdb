package memory

import (
	"time"
	"unsafe"

	"golang.org/x/sys/windows"
)

var counterDLL = windows.NewLazySystemDLL("kernel32.dll")
var counter = counterDLL.NewProc("QueryPerformanceCounter")
var frequency = func() int64 {
	var hz int64
	counterDLL.NewProc("QueryPerformanceFrequency").Call(uintptr(unsafe.Pointer(&hz)))
	return hz
}()

// PerformanceTick uses the native performance counter for sub-millisecond I/O.
func PerformanceTick() int64 {
	var t int64
	counter.Call(uintptr(unsafe.Pointer(&t)))
	return t
}

func PerformanceElapsed(start int64) time.Duration {
	return time.Duration((PerformanceTick() - start) * int64(time.Second) / frequency)
}
