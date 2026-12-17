//go:build windows

package main

import (
	"syscall"
	"time"
	"unsafe"
)

type timerStamp struct {
	ticks    int64
	fallback time.Time
}

var qpcFrequency int64
var kernel32 = syscall.NewLazyDLL("kernel32.dll")
var queryPerformanceCounter = kernel32.NewProc("QueryPerformanceCounter")
var queryPerformanceFrequency = kernel32.NewProc("QueryPerformanceFrequency")

func queryCounter(value *int64) bool {
	r, _, _ := queryPerformanceCounter.Call(uintptr(unsafe.Pointer(value)))
	return r != 0
}

func queryFrequency(value *int64) bool {
	r, _, _ := queryPerformanceFrequency.Call(uintptr(unsafe.Pointer(value)))
	return r != 0
}

func init() {
	_ = queryFrequency(&qpcFrequency)
}

func startTimer() timerStamp {
	var ticks int64
	if qpcFrequency > 0 && queryCounter(&ticks) {
		return timerStamp{ticks: ticks}
	}
	return timerStamp{fallback: time.Now()}
}

func elapsedSince(start timerStamp) time.Duration {
	if start.ticks != 0 && qpcFrequency > 0 {
		var end int64
		if queryCounter(&end) && end >= start.ticks {
			return time.Duration(float64(end-start.ticks) * float64(time.Second) / float64(qpcFrequency))
		}
	}
	return time.Since(start.fallback)
}
