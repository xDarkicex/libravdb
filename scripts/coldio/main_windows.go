//go:build windows

// Command coldio compares Windows first reads with immediate cached rereads.
// Each sample uses a new, unbuffered fixture. No system cache is purged.
package main

import (
	"bytes"
	"crypto/rand"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"unsafe"

	"github.com/xDarkicex/libravdb/internal/memory"
	"golang.org/x/sys/windows"
)

const size = 32 << 20

var prefetch = windows.NewLazySystemDLL("kernel32.dll").NewProc("PrefetchVirtualMemory")

func check(err error) {
	if err != nil {
		panic(err)
	}
}

func open(path string, access, mode, flags uint32) windows.Handle {
	p, err := windows.UTF16PtrFromString(path)
	check(err)
	h, err := windows.CreateFile(p, access, windows.FILE_SHARE_READ|windows.FILE_SHARE_WRITE|windows.FILE_SHARE_DELETE, nil, mode, flags, 0)
	check(err)
	return h
}

// IOCTL_DISK_PERFORMANCE returns DISK_PERFORMANCE with BytesRead first.
func diskRead(h windows.Handle) uint64 {
	var out [16]uint64
	var n uint32
	check(windows.DeviceIoControl(h, 0x70020, nil, 0, (*byte)(unsafe.Pointer(&out[0])), uint32(unsafe.Sizeof(out)), &n, nil))
	if n < 8 {
		panic("missing volume counters")
	}
	return out[0]
}

func fixture(path string, data []byte) {
	h := open(path, windows.GENERIC_WRITE, windows.CREATE_NEW, windows.FILE_FLAG_NO_BUFFERING|windows.FILE_FLAG_WRITE_THROUGH)
	defer windows.CloseHandle(h)
	var n uint32
	check(windows.WriteFile(h, data, &n, nil))
	if n != size {
		panic(io.ErrShortWrite)
	}
	check(windows.FlushFileBuffers(h))
}

func touch(path string, mode string) uint64 {
	m, err := memory.NewMemoryMap(path, 0, true)
	check(err)
	data := m.Data()
	if mode == "adaptiveDense" {
		m.PrepareScan()
	}
	if mode == "prefetch" {
		r := struct{ addr, length uintptr }{uintptr(unsafe.Pointer(&data[0])), uintptr(len(data))}
		ok, _, err := prefetch.Call(uintptr(windows.CurrentProcess()), 1, uintptr(unsafe.Pointer(&r)), 0)
		if ok == 0 {
			panic(err)
		}
	}
	var sum uint64
	if mode == "sparse" || mode == "adaptiveSparse" || mode == "neighbors" || mode == "adaptiveNeighbors" {
		var offsets [256]uint32
		for i := range offsets {
			offsets[i] = uint32(i*101%256) * (128 << 10) / 16
		}
		if mode == "adaptiveSparse" {
			m.PrepareScatter(offsets[:], 16)
		}
		for i, off := range offsets {
			if mode == "adaptiveNeighbors" && i%32 == 0 {
				m.PrepareScatter(offsets[i:i+32], 16)
			}
			sum += uint64(data[off*16])
		}
	} else if mode == "mappedScatter" || mode == "adaptiveScatter" {
		offsets := make([]uint32, size/(16<<10))
		for i := range offsets {
			offsets[i] = uint32(i * 613 % len(offsets))
		}
		for pos := 0; pos < len(offsets); pos += 256 {
			batch := offsets[pos : pos+256]
			if mode == "adaptiveScatter" {
				m.PrepareScatter(batch, 16<<10)
			}
			for _, slot := range batch {
				off := slot * (16 << 10)
				sum += checksum(data[off : off+(16<<10)])
			}
		}
	} else {
		sum = checksum(data)
	}
	check(m.Close())
	return sum
}

func checksum(data []byte) uint64 {
	var sum uint64
	for i := 0; i < len(data); i += 4096 {
		sum += uint64(data[i])
	}
	return sum
}

func syncRead(path string, buf []byte, width, stride int) {
	f, err := os.Open(path)
	check(err)
	defer f.Close()
	for pos := 0; pos < size; pos += width {
		off := (pos * stride) % size
		_, err = f.ReadAt(buf[off:off+width], int64(off))
		check(err)
	}
}

// Each in-flight request owns one event and a disjoint output range.
func queuedRead(path string, buf []byte, width, depth, stride int) {
	h := open(path, windows.GENERIC_READ, windows.OPEN_EXISTING, windows.FILE_FLAG_OVERLAPPED)
	defer windows.CloseHandle(h)
	var ops [8]windows.Overlapped
	var pin runtime.Pinner
	pin.Pin(&ops[0])
	pin.Pin(&buf[0])
	defer pin.Unpin()
	for i := range depth {
		ev, err := windows.CreateEvent(nil, 1, 0, nil)
		check(err)
		ops[i].HEvent = ev
		defer windows.CloseHandle(ev)
	}
	for pos := 0; pos < size; pos += width * depth {
		var pending [8]bool
		var failure error
		for i := range depth {
			off := ((pos + i*width) * stride) % size
			op := &ops[i]
			op.Offset = uint32(off)
			var done uint32
			err := windows.ReadFile(h, buf[off:off+width], &done, op)
			if err == windows.ERROR_IO_PENDING {
				pending[i] = true
			} else if err != nil {
				failure = err
				break
			} else if int(done) != width {
				failure = io.ErrUnexpectedEOF
				break
			}
		}
		for i := range depth {
			if !pending[i] {
				continue
			}
			var n uint32
			if err := windows.GetOverlappedResult(h, &ops[i], &n, true); err != nil {
				failure = err
			} else if int(n) != width {
				failure = io.ErrUnexpectedEOF
			}
		}
		check(failure)
	}
}

type variant struct {
	name                 string
	width, depth, stride int
}

func sample(dir string, volume windows.Handle, src, dst []byte, v variant, round int) {
	path := filepath.Join(dir, fmt.Sprintf("%d-%s.bin", round, v.name))
	defer os.Remove(path)
	_, err := rand.Read(src)
	check(err)
	want := checksum(src)
	if v.name == "sparse" || v.name == "adaptiveSparse" || v.name == "neighbors" || v.name == "adaptiveNeighbors" {
		want = 0
		for i := 0; i < size; i += 128 << 10 {
			want += uint64(src[i])
		}
	}
	fixture(path, src)
	for _, state := range []string{"first", "repeat"} {
		clear(dst)
		before := diskRead(volume)
		start := memory.PerformanceTick()
		var got uint64
		switch {
		case v.width == 0:
			got = touch(path, v.name)
		case v.depth == 0:
			syncRead(path, dst, v.width, v.stride)
			got = checksum(dst)
		default:
			queuedRead(path, dst, v.width, v.depth, v.stride)
			got = checksum(dst)
		}
		elapsed := memory.PerformanceElapsed(start)
		count := diskRead(volume) - before
		if got != want || (v.width != 0 && !bytes.Equal(src, dst)) {
			panic("page checksum mismatch")
		}
		fmt.Printf("%d,%s,%s,%d,%d\n", round, v.name, state, elapsed.Nanoseconds(), count)
	}
}

func main() {
	rounds := flag.Int("rounds", 7, "paired rounds")
	workload := flag.String("workload", "all", "all, dense, scatter, neighbors or sparse")
	flag.Parse()
	check(prefetch.Find())
	dir, err := os.MkdirTemp("", "libra-cold-")
	check(err)
	defer os.Remove(dir)
	volume := open("\\\\.\\"+filepath.VolumeName(dir), 0, windows.OPEN_EXISTING, 0)
	defer windows.CloseHandle(volume)
	diskRead(volume)
	// Align the untimed fixture write to a 4 KiB sector boundary.
	const alignment = 4096
	raw := make([]byte, size+alignment-1)
	start := int(-uintptr(unsafe.Pointer(&raw[0])) & (alignment - 1))
	src := raw[start : start+size]
	dst := make([]byte, size)
	// An odd stride permutes all power-of-two blocks exactly once.
	modes := []variant{
		{"map", 0, 0, 1}, {"prefetch", 0, 0, 1},
		{"sync4", 4096, 0, 1}, {"queue4x1", 4096, 1, 1}, {"queue4x8", 4096, 8, 1},
		{"sync16", 16384, 0, 1}, {"queue16x1", 16384, 1, 1}, {"queue16x8", 16384, 8, 1},
		{"sync128", 131072, 0, 1},
		{"scatter16", 16384, 0, 613}, {"scatter16x1", 16384, 1, 613}, {"scatter16x8", 16384, 8, 613},
	}
	switch *workload {
	case "neighbors":
		modes = []variant{{name: "neighbors"}, {name: "adaptiveNeighbors"}}
	case "sparse":
		modes = []variant{{name: "sparse"}, {name: "adaptiveSparse"}}
	case "dense":
		modes = []variant{{name: "map"}, {name: "adaptiveDense"}}
	case "scatter":
		modes = []variant{{name: "mappedScatter"}, {name: "adaptiveScatter"}}
	case "all":
	default:
		panic("unknown workload")
	}
	fmt.Println("round,mode,pass,ns,volume_read_bytes")
	for r := 0; r < *rounds; r++ {
		for j := range modes {
			i := (r + j) % len(modes)
			sample(dir, volume, src, dst, modes[i], r)
		}
	}
}
