// Linux/glibc only. Load into the disposable benchmark server, never the
// latency run. The parent supplies a private directory for the counter.
#include <fcntl.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <unistd.h>

extern void *__libc_malloc(size_t);
extern void *__libc_calloc(size_t, size_t);
extern void *__libc_realloc(void *, size_t);
static _Atomic uint64_t *calls;

__attribute__((constructor)) static void init_counter(void) {
    const char *path = getenv("FALKOR_ALLOC_COUNTER");
    if (!path) return;
    int fd = open(path, O_CREAT | O_EXCL | O_RDWR, 0600);
    if (fd < 0 || ftruncate(fd, sizeof(*calls))) _exit(120);
    void *p = mmap(NULL, sizeof(*calls), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) _exit(121);
    calls = p;
}

static inline void count(void) {
    if (calls) atomic_fetch_add_explicit(calls, 1, memory_order_relaxed);
}
void *malloc(size_t n) { count(); return __libc_malloc(n); }
void *calloc(size_t n, size_t size) { count(); return __libc_calloc(n, size); }
void *realloc(void *p, size_t n) { count(); return __libc_realloc(p, n); }
