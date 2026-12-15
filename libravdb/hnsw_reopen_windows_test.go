package libravdb

import (
	"fmt"
	"golang.org/x/sys/windows"
	"os"
	"path/filepath"
	"testing"
	"unsafe"
)

// Run with -benchtime=1x. Fresh unbuffered copies leave the first read
// uncached. The second open uses the same file immediately after close.
func BenchmarkHNSWReopenCaches(b *testing.B)     { benchmarkHNSWReopenCaches(b, false) }
func BenchmarkHNSWReopenUnitCaches(b *testing.B) { benchmarkHNSWReopenCaches(b, true) }

func benchmarkHNSWReopenCaches(b *testing.B, unit bool) {
	prefix := "hnsw"
	if unit {
		prefix = "hnsw-unit"
	}
	for _, count := range []int{1000, 10000} {
		b.Run(fmt.Sprint(count), func(b *testing.B) {
			dir := b.TempDir()
			path := filepath.Join(dir, "source.db")
			if root := os.Getenv("LIBRAVDB_BENCH_FIXTURES"); root != "" {
				path = filepath.Join(root, fmt.Sprintf("%s-%d.db", prefix, count))
			}
			if _, err := os.Stat(path); os.IsNotExist(err) {
				createAndCompact(b, b.Context(), path, restartBenchConfig{dim: 128, count: count, indexType: HNSW, unitVectors: unit})
			}
			data, err := os.ReadFile(path)
			if err != nil {
				b.Fatal(err)
			}
			padded := (len(data) + 4095) &^ 4095
			raw := make([]byte, padded+4095)
			start := int(-uintptr(unsafe.Pointer(&raw[0])) & 4095)
			buf := raw[start : start+padded]
			copy(buf, data)
			vol, err := windows.CreateFile(windows.StringToUTF16Ptr("\\\\.\\"+filepath.VolumeName(dir)), 0, 7, nil, windows.OPEN_EXISTING, 0, 0)
			if err != nil {
				b.Fatal(err)
			}
			defer windows.CloseHandle(vol)
			reads := func() uint64 {
				var out [16]uint64
				var n uint32
				if err := windows.DeviceIoControl(vol, 0x70020, nil, 0, (*byte)(unsafe.Pointer(&out[0])), 128, &n, nil); err != nil {
					b.Fatal(err)
				}
				return out[0]
			}
			dll := windows.NewLazySystemDLL("kernel32.dll")
			tick := dll.NewProc("QueryPerformanceCounter")
			var hz int64
			dll.NewProc("QueryPerformanceFrequency").Call(uintptr(unsafe.Pointer(&hz)))
			now := func() int64 { var v int64; tick.Call(uintptr(unsafe.Pointer(&v))); return v }
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				b.StopTimer()
				dst := filepath.Join(dir, fmt.Sprintf("%d.db", i))
				h, err := windows.CreateFile(windows.StringToUTF16Ptr(dst), windows.GENERIC_WRITE, 0, nil, windows.CREATE_NEW, windows.FILE_FLAG_NO_BUFFERING|windows.FILE_FLAG_WRITE_THROUGH, 0)
				if err != nil {
					b.Fatal(err)
				}
				var n uint32
				err = windows.WriteFile(h, buf, &n, nil)
				closeErr := windows.CloseHandle(h)
				if err != nil || closeErr != nil || int(n) != len(buf) {
					b.Fatalf("fixture: %v %v %d", err, closeErr, n)
				}
				if err := os.Truncate(dst, int64(len(data))); err != nil {
					b.Fatal(err)
				}
				for _, mode := range []string{"cold", "warm"} {
					before := reads()
					b.StartTimer()
					t := now()
					db, err := Open(WithStoragePath(dst))
					elapsed := now() - t
					b.StopTimer()
					if err != nil {
						b.Fatal(err)
					}
					b.ReportMetric(float64(elapsed)*1000/float64(hz), mode+"-ms")
					b.ReportMetric(float64(reads()-before), mode+"-read-B")
					if err := db.Close(); err != nil {
						b.Fatal(err)
					}
				}
				if err := os.Remove(dst); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
