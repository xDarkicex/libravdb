package main

/*
#include <stddef.h>
typedef struct {
    const char *const *data;
    size_t count;
    const char *packed;
    size_t bytes;
} LibraEdgeColumn;
*/
import "C"
import (
	"fmt"
	"slices"
	"strings"
	"sync"
	"unsafe"

	"github.com/xDarkicex/libravdb/libravdb"
)

// Serialized separately from SQLSession so parsing cannot overwrite another
// call's borrowed columns before it stages. Never retain C pointers on exit.
type edgeColumns struct {
	mu    sync.Mutex
	cells []string
	props [][]byte
}

func (w *edgeColumns) release() {
	clear(w.cells)
	clear(w.props)
	if cap(w.cells) > 6*4096 {
		w.cells = nil
		w.props = nil
	}
	w.mu.Unlock()
}

// DatabaseSessionAddGraphEdges borrows six columns of NUL-terminated UTF-8
// strings for this call. Properties may be {NULL,0} or contain NULL cells.
// Returns NULL on success or a FreeString-owned error document.
//
//export DatabaseSessionAddGraphEdges
func DatabaseSessionAddGraphEdges(sessionID C.int, sourceTables, sources, kinds, targetTables, targets, properties C.LibraEdgeColumn) *C.char {
	mu.RLock()
	handle, ok := sessions[int(sessionID)]
	mu.RUnlock()
	if !ok || handle.session == nil {
		return C.CString(sqlErrorJSON(fmt.Errorf("SQL session not found")))
	}
	cols := [5]C.LibraEdgeColumn{sourceTables, sources, kinds, targetTables, targets}
	handle.edges.mu.Lock()
	defer handle.edges.release()
	b, err := handle.edges.nativeEdgeBatch(cols, properties)
	if err == nil {
		err = handle.session.AddGraphEdges(b)
	}
	if err != nil {
		return C.CString(sqlErrorJSON(err))
	}
	return nil
}

func (w *edgeColumns) nativeEdgeBatch(cols [5]C.LibraEdgeColumn, properties C.LibraEdgeColumn) (libravdb.GraphEdgeBatch, error) {
	var b libravdb.GraphEdgeBatch
	count := cols[1].count
	const rowBytes = unsafe.Sizeof([6]string{})
	if count > C.size_t(^uint(0)>>1)/C.size_t(rowBytes) {
		return b, fmt.Errorf("edge count overflow")
	}
	for i, c := range cols {
		if !validColumn(c, count) {
			return b, fmt.Errorf("invalid edge column %d", i+1)
		}
	}
	hasProps := properties != (C.LibraEdgeColumn{})
	if hasProps && !validColumn(properties, count) {
		return b, fmt.Errorf("invalid properties column")
	}
	n := int(count)
	const width = 6 // leave space for optional properties across calls
	w.cells = slices.Grow(w.cells[:0], n*width)[:n*width]
	buf := w.cells
	for i, dst := range []*[]string{&b.SourceTables, &b.Sources, &b.Kinds, &b.TargetTables, &b.Targets} {
		*dst = buf[:n:n]
		buf = buf[n:]
		if err := copyEdgeColumn(cols[i], *dst, false); err != nil {
			return b, fmt.Errorf("edge column %d: %w", i+1, err)
		}
	}
	if hasProps {
		return w.withProperties(b, properties, buf)
	}
	return b, nil
}

// C callers can supply a pointer array or a bounded buffer of exactly
// count NUL-terminated strings. Never retain memory owned by the caller.
func validColumn(c C.LibraEdgeColumn, count C.size_t) bool {
	if c.count != count {
		return false
	}
	if c.packed != nil {
		return c.data == nil && c.bytes >= count && c.bytes <= 1<<31-1
	}
	return c.bytes == 0 && (count == 0 || c.data != nil)
}

func copyEdgeColumn(c C.LibraEdgeColumn, out []string, optional bool) error {
	if c.packed != nil {
		// validColumn checked the byte bound. The packed strings are immutable
		// during this call and the resolver retains only owned names and IDs.
		raw := unsafe.String((*byte)(unsafe.Pointer(c.packed)), int(c.bytes))
		return unpackEdgeColumn(raw, out, optional)
	}
	for i, p := range unsafe.Slice(c.data, len(out)) {
		if p == nil || *p == 0 {
			if optional {
				continue
			}
			return fmt.Errorf("empty edge value at row %d", i+1)
		}
		out[i] = C.GoString(p)
	}
	return nil
}

func unpackEdgeColumn(raw string, out []string, optional bool) error {
	for i := range out {
		v, rest, ok := strings.Cut(raw, "\x00")
		if !ok || v == "" && !optional {
			return fmt.Errorf("invalid packed value at row %d", i+1)
		}
		out[i], raw = v, rest
	}
	if len(raw) != 0 {
		return fmt.Errorf("extra packed edge values")
	}
	return nil
}

func (w *edgeColumns) withProperties(b libravdb.GraphEdgeBatch, c C.LibraEdgeColumn, cells []string) (libravdb.GraphEdgeBatch, error) {

	if err := copyEdgeColumn(c, cells, true); err != nil {
		return b, err
	}
	w.props = slices.Grow(w.props[:0], len(cells))[:len(cells)]
	b.Properties = w.props
	for i, s := range cells {
		if len(s) > 0 {
			// NormalizeEdgeProperties reads these bytes and emits an owned envelope.
			b.Properties[i] = unsafe.Slice(unsafe.StringData(s), len(s))
		}
	}
	return b, nil
}
