package main

import "C"
import (
	"context"
	"fmt"
	"io"

	"github.com/xDarkicex/libravdb/libravdb"
)

type cursorHandle struct {
	dbID   int
	cursor *libravdb.SQLCursor
}

var cursors = make(map[int]cursorHandle)
var nextCursorID int64 = 1

//export DatabaseOpenCursor
func DatabaseOpenCursor(dbID C.int, sql, paramsJSON *C.char, batch C.int) *C.char {
	mu.RLock()
	db := dbs[int(dbID)]
	mu.RUnlock()
	if db == nil {
		return C.CString(sqlErrorJSON(fmt.Errorf("database not found")))
	}
	params, err := queryParamsFromJSON(paramsJSON)
	if err != nil {
		return C.CString(sqlErrorJSON(err))
	}
	c, err := db.QueryCursor(context.Background(), C.GoString(sql), params, int(batch))
	if err != nil {
		return C.CString(sqlErrorJSON(err))
	}
	mu.Lock()
	defer mu.Unlock()
	if dbs[int(dbID)] != db || nextCursorID > 1<<31-1 {
		_ = c.Close()
		return C.CString(sqlErrorJSON(fmt.Errorf("cannot register cursor")))
	}
	id := int(nextCursorID)
	nextCursorID++
	cursors[id] = cursorHandle{int(dbID), c}
	return C.CString(fmt.Sprintf(`{"cursor_id":%d}`, id))
}

func lookupCursor(id C.int) *libravdb.SQLCursor {
	mu.RLock()
	defer mu.RUnlock()
	return cursors[int(id)].cursor
}

//export DatabaseCursorNext
func DatabaseCursorNext(id C.int) *C.char {
	c := lookupCursor(id)
	if c == nil {
		return C.CString(sqlErrorJSON(fmt.Errorf("cursor is closed")))
	}
	page, err := c.Next()
	if err == io.EOF {
		return sqlResultsJSON(&libravdb.SearchResults{}, nil)
	}
	return sqlResultsJSON(page, err)
}

//export DatabaseCancelCursor
func DatabaseCancelCursor(id C.int) {
	if c := lookupCursor(id); c != nil {
		c.Cancel()
	}
}

//export DatabaseCloseCursor
func DatabaseCloseCursor(id C.int) {
	if c := lookupCursor(id); c != nil {
		_ = c.Close()
		mu.Lock()
		delete(cursors, int(id))
		mu.Unlock()
	}
}
