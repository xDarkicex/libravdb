package singlefile

import (
	"os"
	"testing"

	"golang.org/x/sys/unix"
)

// Set TMPDIR to a disk-backed directory for storage benchmarks.
func BenchmarkLinuxSnapshot(b *testing.B) {
	f, err := os.CreateTemp(b.TempDir(), "snapshot")
	if err != nil {
		b.Fatal(err)
	}
	defer f.Close()
	var st unix.Statfs_t
	if err := unix.Fstatfs(int(f.Fd()), &st); err != nil {
		b.Fatal(err)
	}
	if st.Type == unix.TMPFS_MAGIC {
		b.Skip("set TMPDIR to a disk-backed directory")
	}
	e := &Engine{file: f}
	buf := make([]byte, 16<<20)
	for i := range buf {
		buf[i] = byte(i * 31)
	}
	for _, mode := range []string{"Default", "Fallocate"} {
		b.Run("AppendSync/"+mode, func(b *testing.B) {
			f, err := os.CreateTemp(b.TempDir(), "append")
			if err != nil {
				b.Fatal(err)
			}
			defer f.Close()
			e := &Engine{file: f}
			b.SetBytes(int64(len(buf)))
			for b.Loop() {
				b.StopTimer()
				if err := f.Truncate(0); err != nil {
					b.Fatal(err)
				}
				b.StartTimer()
				if mode == "Fallocate" {
					if err := unix.Fallocate(int(f.Fd()), unix.FALLOC_FL_KEEP_SIZE, 0, int64(len(buf)+16)); err != nil {
						b.Skip(err)
					}
				}
				if _, err := e.appendChunkLocked(chunkTypeSnapshot, buf); err != nil {
					b.Fatal(err)
				}
				if err := f.Sync(); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
	if err := f.Truncate(0); err != nil {
		b.Fatal(err)
	}
	if _, err := e.appendChunkLocked(chunkTypeSnapshot, buf); err != nil {
		b.Fatal(err)
	}
	if err := f.Sync(); err != nil {
		b.Fatal(err)
	}
	for _, mode := range []string{"Default", "WillNeed", "Sequential"} {
		b.Run("ReadAfterEviction/"+mode, func(b *testing.B) {
			if mode == "Sequential" {
				if err := unix.Fadvise(int(f.Fd()), 0, 0, unix.FADV_SEQUENTIAL); err != nil {
					b.Fatal(err)
				}
				defer func() {
					if err := unix.Fadvise(int(f.Fd()), 0, 0, unix.FADV_NORMAL); err != nil {
						b.Error(err)
					}
				}()
			}
			b.SetBytes(int64(len(buf)))
			for b.Loop() {
				b.StopTimer()
				if err := unix.Fadvise(int(f.Fd()), 0, 0, unix.FADV_DONTNEED); err != nil {
					b.Fatal(err)
				}
				b.StartTimer()
				if mode == "WillNeed" {
					if err := unix.Fadvise(int(f.Fd()), 0, 4<<20, unix.FADV_WILLNEED); err != nil {
						b.Fatal(err)
					}
				}
				if _, err := e.readChunkAtKind(0, chunkTypeSnapshot); err != nil {
					b.Fatal(err)
				}
			}
		})
	}

}
