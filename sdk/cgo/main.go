package main

/*
#include <stdlib.h>
#include <string.h>
*/
import "C"

import (
	"context"
	"fmt"
	"strconv"
	"sync"
	"unsafe"

	apexjson "github.com/xDarkicex/apexJSON/v2"
	"github.com/xDarkicex/libravdb/libravdb"
)

type sqlFFIError struct {
	Code     string `json:"code"`
	SQLState string `json:"sqlstate"`
	Message  string `json:"message"`
}

func sqlErrorJSON(err error) string {
	message := "unknown SQL error"
	if err != nil {
		message = err.Error()
	}
	details := sqlFFIError{Message: message}
	if structured := libravdb.AsSQLError(err); structured != nil {
		details.Code = structured.Code
		details.SQLState = structured.SQLState
		details.Message = structured.Message
	}
	payload := map[string]interface{}{
		// Keep the legacy string field so existing SDKs remain source- and
		// binary-compatible while new SDKs can consume error_details.
		"error":         message,
		"error_details": details,
	}
	encoded, marshalErr := apexjson.Marshal(payload)
	if marshalErr != nil {
		fallback, _ := apexjson.Marshal(map[string]string{"error": message})
		return string(fallback)
	}
	return string(encoded)
}

var (
	mu              sync.RWMutex
	dbs             = make(map[int]*libravdb.Database)
	collections     = make(map[int]*libravdb.Collection)
	sessions        = make(map[int]sessionHandle)
	nextDBID        = 1
	nextColID       = 1
	nextSessionID   = 1
	statements      = make(map[int]statementHandle)
	nextStatementID = 1
)

type statementHandle struct {
	dbID int
	stmt *libravdb.PreparedStatement
}

type sessionHandle struct {
	prepared map[int]*libravdb.SessionStatement
	edges    *edgeColumns
	dbID     int
	session  *libravdb.SQLSession
}

//export OpenDB
func OpenDB(path *C.char) C.int {
	goPath := C.GoString(path)

	db, err := libravdb.Open(libravdb.WithStoragePath(goPath))
	if err != nil {
		fmt.Printf("Error opening DB: %v\n", err)
		return -1
	}

	mu.Lock()
	defer mu.Unlock()
	id := nextDBID
	nextDBID++
	dbs[id] = db

	return C.int(id)
}

//export CloseDB
func CloseDB(dbID C.int) C.int {
	mu.Lock()
	id := int(dbID)
	db, ok := dbs[id]
	if !ok {
		mu.Unlock()
		return -1
	}
	active := make([]*libravdb.SQLSession, 0)
	for sessionID, handle := range sessions {
		if handle.dbID == id {
			active = append(active, handle.session)
			delete(sessions, sessionID)
		}
	}
	var readers []*libravdb.SQLCursor
	for key, h := range cursors {
		if h.dbID == id {
			readers = append(readers, h.cursor)
			delete(cursors, key)
		}
	}
	var pending []*libravdb.PreparedStatement
	for key, h := range statements {
		if h.dbID == id {
			pending = append(pending, h.stmt)
			delete(statements, key)
		}
	}
	delete(dbs, id)
	mu.Unlock()

	for _, r := range readers {
		r.Cancel()
	}
	for _, r := range readers {
		_ = r.Close()
	}
	for _, stmt := range pending {
		_ = stmt.Close()
	}
	for _, tx := range active {
		_ = tx.Close()
	}

	if err := db.Close(); err != nil {
		return -1
	}
	return 0
}

//export CreateCollection
func CreateCollection(dbID C.int, name *C.char, dim C.int) C.int {
	mu.RLock()
	db, ok := dbs[int(dbID)]
	mu.RUnlock()

	if !ok {
		return -1
	}

	goName := C.GoString(name)
	ctx := context.Background()

	// Using cosine distance as default for the MVP
	col, err := db.CreateCollection(ctx, goName,
		libravdb.WithDimension(int(dim)),
		libravdb.WithMetric(libravdb.CosineDistance),
	)
	if err != nil {
		fmt.Printf("Error creating collection: %v\n", err)
		return -1
	}

	mu.Lock()
	defer mu.Unlock()
	id := nextColID
	nextColID++
	collections[id] = col

	return C.int(id)
}

//export GetCollection
func GetCollection(dbID C.int, name *C.char) C.int {
	mu.RLock()
	db, ok := dbs[int(dbID)]
	mu.RUnlock()

	if !ok {
		return -1
	}

	goName := C.GoString(name)
	col, err := db.GetCollection(goName)
	if err != nil {
		return -1
	}

	mu.Lock()
	defer mu.Unlock()
	id := nextColID
	nextColID++
	collections[id] = col

	return C.int(id)
}

// C.float has the float32 ABI. Borrow only for the bulk copy: async
// indexes and storage may still use the owned block after the C call.
func copyVectorBlock(ptr *C.float, rows, dim int) ([]float32, bool) {
	const maxFloats = int(^uint(0)>>1) / 4
	if rows < 0 || dim < 0 || rows > 0 && dim > maxFloats/rows {
		return nil, false
	}
	n := rows * dim
	if n != 0 && ptr == nil {
		return nil, false
	}
	src := unsafe.Slice((*float32)(unsafe.Pointer(ptr)), n)
	dst := make([]float32, n)
	copy(dst, src)
	return dst, true
}

//export InsertVector
func InsertVector(colID C.int, id *C.char, vec *C.float, dim C.int, metadataJSON *C.char) *C.char {
	mu.RLock()
	col, ok := collections[int(colID)]
	mu.RUnlock()

	if !ok {
		return C.CString("error: collection not found")
	}

	goID := C.GoString(id)
	goVec, ok := copyVectorBlock(vec, 1, int(dim))
	if !ok {
		return C.CString("error: invalid vector buffer")
	}

	var metadata map[string]interface{}
	if metadataJSON != nil {
		goMetaJSON := C.GoString(metadataJSON)
		if goMetaJSON != "" {
			if err := apexjson.Unmarshal([]byte(goMetaJSON), &metadata); err != nil {
				return C.CString(fmt.Sprintf("error parsing metadata: %v", err))
			}
		}
	}

	ctx := context.Background()
	err := col.Insert(ctx, goID, goVec, metadata)
	if err != nil {
		return C.CString(fmt.Sprintf("error inserting: %v", err))
	}

	return nil // Success
}

//export DeleteVector
func DeleteVector(colID C.int, id *C.char) *C.char {
	mu.RLock()
	col, ok := collections[int(colID)]
	mu.RUnlock()

	if !ok {
		return C.CString("error: collection not found")
	}

	goID := C.GoString(id)
	ctx := context.Background()
	err := col.Delete(ctx, goID)
	if err != nil {
		return C.CString(fmt.Sprintf("error deleting: %v", err))
	}
	return nil
}

//export UpsertVector
func UpsertVector(colID C.int, id *C.char, vec *C.float, dim C.int, metadataJSON *C.char) *C.char {
	mu.RLock()
	col, ok := collections[int(colID)]
	mu.RUnlock()

	if !ok {
		return C.CString("error: collection not found")
	}

	goID := C.GoString(id)
	goVec, ok := copyVectorBlock(vec, 1, int(dim))
	if !ok {
		return C.CString("error: invalid vector buffer")
	}

	var metadata map[string]interface{}
	if metadataJSON != nil {
		goMetaJSON := C.GoString(metadataJSON)
		if goMetaJSON != "" {
			if err := apexjson.Unmarshal([]byte(goMetaJSON), &metadata); err != nil {
				return C.CString(fmt.Sprintf("error parsing metadata: %v", err))
			}
		}
	}

	ctx := context.Background()
	err := col.Upsert(ctx, goID, goVec, metadata)
	if err != nil {
		return C.CString(fmt.Sprintf("error upserting: %v", err))
	}

	return nil
}

//export OptimizeCollection
func OptimizeCollection(dbID C.int, name *C.char) *C.char {
	mu.RLock()
	db, ok := dbs[int(dbID)]
	mu.RUnlock()

	if !ok {
		return C.CString("error: database not found")
	}

	goName := C.GoString(name)
	ctx := context.Background()
	err := db.OptimizeCollection(ctx, goName, nil)
	if err != nil {
		return C.CString(fmt.Sprintf("error optimizing: %v", err))
	}
	return nil
}

//export GetCollectionStats
func GetCollectionStats(colID C.int) *C.char {
	mu.RLock()
	col, ok := collections[int(colID)]
	mu.RUnlock()

	if !ok {
		return C.CString(`{"error": "collection not found"}`)
	}

	ctx := context.Background()
	stats := col.Stats(ctx)

	bytes, err := apexjson.Marshal(stats)
	if err != nil {
		return C.CString(fmt.Sprintf(`{"error": "failed to marshal stats: %v"}`, err))
	}

	return C.CString(string(bytes))
}

//export QueryVector
func QueryVector(colID C.int, vec *C.float, dim C.int, limit C.int, filterJSON *C.char) *C.char {
	mu.RLock()
	col, ok := collections[int(colID)]
	mu.RUnlock()

	if !ok {
		return C.CString(`{"error": "collection not found"}`)
	}

	goDim := int(dim)
	slice := unsafe.Slice(vec, goDim)
	goVec := make([]float32, goDim)
	for i := 0; i < goDim; i++ {
		goVec[i] = float32(slice[i])
	}

	ctx := context.Background()
	q := col.Query(ctx).WithVector(goVec).Limit(int(limit))

	if filterJSON != nil {
		goFilterJSON := C.GoString(filterJSON)
		if goFilterJSON != "" {
			f, err := parseFilterJSON(goFilterJSON)
			if err != nil {
				return C.CString(fmt.Sprintf(`{"error": "failed to parse filter: %v"}`, err))
			}
			if f != nil {
				q = q.WithFilter(f)
			}
		}
	}

	results, err := q.Execute()

	if err != nil {
		return C.CString(fmt.Sprintf(`{"error": "%v"}`, err))
	}

	// For MVP, we serialize the Results directly to JSON
	type simpleResult struct {
		ID       string                 `json:"id"`
		Score    float32                `json:"score"`
		Metadata map[string]interface{} `json:"metadata"`
	}

	var formattedResults []simpleResult
	for _, r := range results.Results {
		formattedResults = append(formattedResults, simpleResult{
			ID:       r.ID,
			Score:    r.Score,
			Metadata: r.Metadata,
		})
	}

	bytes, err := apexjson.Marshal(formattedResults)
	if err != nil {
		return C.CString(fmt.Sprintf(`{"error": "failed to marshal results: %v"}`, err))
	}

	return C.CString(string(bytes))
}

//export ScanCollection
func ScanCollection(colID C.int, offset C.int, limit C.int) *C.char {
	mu.RLock()
	col, ok := collections[int(colID)]
	mu.RUnlock()

	if !ok {
		return C.CString(`{"error": "collection not found"}`)
	}

	type simpleResult struct {
		ID       string                 `json:"id"`
		Metadata map[string]interface{} `json:"metadata"`
	}
	var results []simpleResult

	goOffset := int(offset)
	goLimit := int(limit)
	count := 0

	ctx := context.Background()
	_ = col.Iterate(ctx, func(record libravdb.Record) error {
		if count >= goOffset && count < goOffset+goLimit {
			results = append(results, simpleResult{
				ID:       record.ID,
				Metadata: record.Metadata,
			})
		}
		count++
		if count >= goOffset+goLimit {
			return fmt.Errorf("limit_reached")
		}
		return nil
	})

	bytes, err := apexjson.Marshal(results)
	if err != nil {
		return C.CString(fmt.Sprintf(`{"error": "failed to marshal results: %v"}`, err))
	}
	return C.CString(string(bytes))
}

//export UpdateVector
func UpdateVector(colID C.int, id *C.char, vec *C.float, dim C.int, metadataJSON *C.char) *C.char {
	mu.RLock()
	col, ok := collections[int(colID)]
	mu.RUnlock()

	if !ok {
		return C.CString("error: collection not found")
	}

	goID := C.GoString(id)
	goDim := int(dim)
	slice := unsafe.Slice(vec, goDim)
	goVec := make([]float32, goDim)
	for i := 0; i < goDim; i++ {
		goVec[i] = float32(slice[i])
	}

	var metadata map[string]interface{}
	if metadataJSON != nil {
		goMetaJSON := C.GoString(metadataJSON)
		if goMetaJSON != "" {
			_ = apexjson.Unmarshal([]byte(goMetaJSON), &metadata)
		}
	}

	ctx := context.Background()
	err := col.Update(ctx, goID, goVec, metadata)
	if err != nil {
		return C.CString(fmt.Sprintf("error updating: %v", err))
	}
	return nil
}

//export InsertBatch
func InsertBatch(colID C.int, ids **C.char, vecs *C.float, count C.int, dim C.int, metas **C.char) *C.char {
	mu.RLock()
	col, ok := collections[int(colID)]
	mu.RUnlock()

	if !ok {
		return C.CString("error: collection not found")
	}

	goCount := int(count)
	goDim := int(dim)

	if goCount > 0 && ids == nil {
		return C.CString("error: missing ids")
	}
	block, ok := copyVectorBlock(vecs, goCount, goDim)
	if !ok {
		return C.CString("error: invalid vector batch")
	}
	idsSlice := unsafe.Slice(ids, goCount)

	var metasSlice []*C.char
	if metas != nil {
		metasSlice = unsafe.Slice(metas, goCount)
	}

	entries := make([]libravdb.VectorEntry, goCount)
	for i := 0; i < goCount; i++ {
		goID := C.GoString(idsSlice[i])

		end := (i + 1) * goDim
		v := block[i*goDim : end : end]

		var metadata map[string]interface{}
		if metasSlice != nil && metasSlice[i] != nil {
			mStr := C.GoString(metasSlice[i])
			if mStr != "" {
				_ = apexjson.Unmarshal([]byte(mStr), &metadata)
			}
		}

		entries[i] = libravdb.VectorEntry{
			ID:       goID,
			Vector:   v,
			Metadata: metadata,
		}
	}

	ctx := context.Background()
	err := col.InsertBatch(ctx, entries)
	if err != nil {
		return C.CString(fmt.Sprintf("error insert batch: %v", err))
	}
	return nil
}

//export DeleteBatch
func DeleteBatch(colID C.int, ids **C.char, count C.int) *C.char {
	mu.RLock()
	col, ok := collections[int(colID)]
	mu.RUnlock()

	if !ok {
		return C.CString("error: collection not found")
	}

	goCount := int(count)
	idsSlice := unsafe.Slice(ids, goCount)

	goIDs := make([]string, goCount)
	for i := 0; i < goCount; i++ {
		goIDs[i] = C.GoString(idsSlice[i])
	}

	ctx := context.Background()
	err := col.DeleteBatch(ctx, goIDs)
	if err != nil {
		return C.CString(fmt.Sprintf("error delete batch: %v", err))
	}
	return nil
}

//export ListCollections
func ListCollections(dbID C.int) *C.char {
	mu.RLock()
	db, ok := dbs[int(dbID)]
	mu.RUnlock()

	if !ok {
		return C.CString(sqlErrorJSON(fmt.Errorf("database not found")))
	}

	names := db.ListCollections()
	bytes, err := apexjson.Marshal(names)
	if err != nil {
		return C.CString(fmt.Sprintf(`{"error": "%v"}`, err))
	}
	return C.CString(string(bytes))
}

//export DeleteCollection
func DeleteCollection(dbID C.int, name *C.char) *C.char {
	mu.RLock()
	db, ok := dbs[int(dbID)]
	mu.RUnlock()

	if !ok {
		return C.CString("error: database not found")
	}

	goName := C.GoString(name)
	err := db.DeleteCollection(context.Background(), goName)
	if err != nil {
		return C.CString(fmt.Sprintf("error deleting collection: %v", err))
	}
	return nil
}

//export Vacuum
func Vacuum(dbID C.int) *C.char {
	mu.RLock()
	db, ok := dbs[int(dbID)]
	mu.RUnlock()

	if !ok {
		return C.CString("error: database not found")
	}
	err := db.Vacuum(context.Background())
	if err != nil {
		return C.CString(fmt.Sprintf("error vacuuming: %v", err))
	}
	return nil
}

//export Backup
func Backup(dbID C.int, dest *C.char) *C.char {
	mu.RLock()
	db, ok := dbs[int(dbID)]
	mu.RUnlock()

	if !ok {
		return C.CString("error: database not found")
	}
	goDest := C.GoString(dest)
	err := db.Backup(context.Background(), goDest)
	if err != nil {
		return C.CString(fmt.Sprintf("error backing up: %v", err))
	}
	return nil
}

//export DropDatabase
func DropDatabase(dbID C.int) *C.char {
	mu.RLock()
	db, ok := dbs[int(dbID)]
	mu.RUnlock()

	if !ok {
		return C.CString("error: database not found")
	}
	err := db.Drop(context.Background())
	if err != nil {
		return C.CString(fmt.Sprintf("error dropping database: %v", err))
	}
	return nil
}

//export SetGlobalMemoryLimit
func SetGlobalMemoryLimit(dbID C.int, limit C.longlong) *C.char {
	mu.RLock()
	db, ok := dbs[int(dbID)]
	mu.RUnlock()

	if !ok {
		return C.CString("error: database not found")
	}
	err := db.SetGlobalMemoryLimit(int64(limit))
	if err != nil {
		return C.CString(fmt.Sprintf("error setting memory limit: %v", err))
	}
	return nil
}

//export GetGlobalMemoryUsage
func GetGlobalMemoryUsage(dbID C.int) *C.char {
	mu.RLock()
	db, ok := dbs[int(dbID)]
	mu.RUnlock()

	if !ok {
		return C.CString(`{"error": "database not found"}`)
	}
	usage, err := db.GetGlobalMemoryUsage(context.Background())
	if err != nil {
		return C.CString(fmt.Sprintf(`{"error": "%v"}`, err))
	}
	bytes, _ := apexjson.Marshal(usage)
	return C.CString(string(bytes))
}

//export TriggerGlobalGC
func TriggerGlobalGC(dbID C.int) *C.char {
	mu.RLock()
	db, ok := dbs[int(dbID)]
	mu.RUnlock()

	if !ok {
		return C.CString("error: database not found")
	}
	err := db.TriggerGlobalGC()
	if err != nil {
		return C.CString(fmt.Sprintf("error triggering GC: %v", err))
	}
	return nil
}

//export Ping
func Ping(dbID C.int) *C.char {
	mu.RLock()
	db, ok := dbs[int(dbID)]
	mu.RUnlock()

	if !ok {
		return C.CString("error: database not found")
	}
	err := db.Ping(context.Background())
	if err != nil {
		return C.CString(fmt.Sprintf("error pinging: %v", err))
	}
	return nil
}

//export GetDatabaseHealth
func GetDatabaseHealth(dbID C.int) *C.char {
	mu.RLock()
	db, ok := dbs[int(dbID)]
	mu.RUnlock()

	if !ok {
		return C.CString(`{"error": "database not found"}`)
	}
	health, err := db.Health(context.Background())
	if err != nil {
		return C.CString(fmt.Sprintf(`{"error": "%v"}`, err))
	}
	bytes, _ := apexjson.Marshal(health)
	return C.CString(string(bytes))
}

//export GetDatabaseStats
func GetDatabaseStats(dbID C.int) *C.char {
	mu.RLock()
	db, ok := dbs[int(dbID)]
	mu.RUnlock()

	if !ok {
		return C.CString(`{"error": "database not found"}`)
	}
	stats := db.Stats(context.Background())
	bytes, _ := apexjson.Marshal(stats)
	return C.CString(string(bytes))
}

//export GetVector
func GetVector(colID C.int, id *C.char) *C.char {
	mu.RLock()
	col, ok := collections[int(colID)]
	mu.RUnlock()

	if !ok {
		return C.CString(`{"error": "collection not found"}`)
	}

	goID := C.GoString(id)
	record, err := col.Get(context.Background(), goID)
	if err != nil {
		return C.CString(fmt.Sprintf(`{"error": "%v"}`, err))
	}

	type simpleRecord struct {
		ID       string                 `json:"id"`
		Metadata map[string]interface{} `json:"metadata"`
	}

	res := simpleRecord{
		ID:       record.ID,
		Metadata: record.Metadata,
	}

	bytes, _ := apexjson.Marshal(res)
	return C.CString(string(bytes))
}

//export GetCollectionCount
func GetCollectionCount(colID C.int) C.longlong {
	mu.RLock()
	col, ok := collections[int(colID)]
	mu.RUnlock()

	if !ok {
		return -1
	}

	count, err := col.Count(context.Background())
	if err != nil {
		return -1
	}
	return C.longlong(count)
}

//export UpdateVectorIfVersion
func UpdateVectorIfVersion(colID C.int, id *C.char, vec *C.float, dim C.int, metadataJSON *C.char, expectedVersion C.ulonglong) *C.char {
	mu.RLock()
	col, ok := collections[int(colID)]
	mu.RUnlock()

	if !ok {
		return C.CString("error: collection not found")
	}

	goID := C.GoString(id)
	goDim := int(dim)
	slice := unsafe.Slice(vec, goDim)
	goVec := make([]float32, goDim)
	for i := 0; i < goDim; i++ {
		goVec[i] = float32(slice[i])
	}

	var metadata map[string]interface{}
	if metadataJSON != nil {
		goMetaJSON := C.GoString(metadataJSON)
		if goMetaJSON != "" {
			_ = apexjson.Unmarshal([]byte(goMetaJSON), &metadata)
		}
	}

	ctx := context.Background()
	err := col.UpdateIfVersion(ctx, goID, goVec, metadata, uint64(expectedVersion))
	if err != nil {
		return C.CString(fmt.Sprintf("error: %v", err))
	}
	return nil
}

//export DeleteVectorIfVersion
func DeleteVectorIfVersion(colID C.int, id *C.char, expectedVersion C.ulonglong) *C.char {
	mu.RLock()
	col, ok := collections[int(colID)]
	mu.RUnlock()

	if !ok {
		return C.CString("error: collection not found")
	}

	goID := C.GoString(id)
	ctx := context.Background()
	err := col.DeleteIfVersion(ctx, goID, uint64(expectedVersion))
	if err != nil {
		return C.CString(fmt.Sprintf("error: %v", err))
	}
	return nil
}

//export SetCollectionMemoryLimit
func SetCollectionMemoryLimit(colID C.int, limit C.longlong) *C.char {
	mu.RLock()
	col, ok := collections[int(colID)]
	mu.RUnlock()

	if !ok {
		return C.CString("error: collection not found")
	}

	err := col.SetMemoryLimit(int64(limit))
	if err != nil {
		return C.CString(fmt.Sprintf("error: %v", err))
	}
	return nil
}

//export GetCollectionMemoryUsage
func GetCollectionMemoryUsage(colID C.int) *C.char {
	mu.RLock()
	col, ok := collections[int(colID)]
	mu.RUnlock()

	if !ok {
		return C.CString(`{"error": "collection not found"}`)
	}

	usage, err := col.GetMemoryUsage(context.Background())
	if err != nil {
		return C.CString(fmt.Sprintf(`{"error": "%v"}`, err))
	}
	bytes, _ := apexjson.Marshal(usage)
	return C.CString(string(bytes))
}

//export TriggerCollectionGC
func TriggerCollectionGC(colID C.int) *C.char {
	mu.RLock()
	col, ok := collections[int(colID)]
	mu.RUnlock()

	if !ok {
		return C.CString("error: collection not found")
	}

	err := col.TriggerGC()
	if err != nil {
		return C.CString(fmt.Sprintf("error: %v", err))
	}
	return nil
}

//export EnableMemoryMapping
func EnableMemoryMapping(colID C.int, path *C.char) *C.char {
	mu.RLock()
	col, ok := collections[int(colID)]
	mu.RUnlock()

	if !ok {
		return C.CString("error: collection not found")
	}

	goPath := C.GoString(path)
	err := col.EnableMemoryMapping(goPath)
	if err != nil {
		return C.CString(fmt.Sprintf("error: %v", err))
	}
	return nil
}

//export DisableMemoryMapping
func DisableMemoryMapping(colID C.int) *C.char {
	mu.RLock()
	col, ok := collections[int(colID)]
	mu.RUnlock()

	if !ok {
		return C.CString("error: collection not found")
	}

	err := col.DisableMemoryMapping()
	if err != nil {
		return C.CString(fmt.Sprintf("error: %v", err))
	}
	return nil
}

//export SaveIndex
func SaveIndex(colID C.int, path *C.char) *C.char {
	mu.RLock()
	col, ok := collections[int(colID)]
	mu.RUnlock()

	if !ok {
		return C.CString("error: collection not found")
	}

	goPath := C.GoString(path)
	err := col.SaveIndex(context.Background(), goPath)
	if err != nil {
		return C.CString(fmt.Sprintf("error: %v", err))
	}
	return nil
}

//export LoadIndex
func LoadIndex(colID C.int, path *C.char) *C.char {
	mu.RLock()
	col, ok := collections[int(colID)]
	mu.RUnlock()

	if !ok {
		return C.CString("error: collection not found")
	}

	goPath := C.GoString(path)
	err := col.LoadIndex(context.Background(), goPath)
	if err != nil {
		return C.CString(fmt.Sprintf("error: %v", err))
	}
	return nil
}

//export FreeString
func FreeString(str *C.char) {
	if str != nil {
		C.free(unsafe.Pointer(str))
	}
}

//export DatabaseQuery
func DatabaseQuery(dbID C.int, sql *C.char) *C.char {
	mu.RLock()
	db, ok := dbs[int(dbID)]
	mu.RUnlock()

	if !ok {
		return C.CString(`{"error": "database not found"}`)
	}

	goSQL := C.GoString(sql)

	results, err := db.Query(context.Background(), goSQL)
	if err != nil {
		return C.CString(sqlErrorJSON(err))
	}

	bytes, err := apexjson.Marshal(results)
	if err != nil {
		return C.CString(sqlErrorJSON(fmt.Errorf("failed to marshal results: %w", err)))
	}
	return C.CString(string(bytes))
}

func queryParamsFromJSON(paramsJSON *C.char) (libravdb.QueryParams, error) {
	params := libravdb.QueryParams{}
	if paramsJSON == nil {
		return params, nil
	}
	goParamsJSON := C.GoString(paramsJSON)
	if goParamsJSON == "" {
		return params, nil
	}
	if err := apexjson.Unmarshal([]byte(goParamsJSON), &params); err != nil {
		return nil, fmt.Errorf("failed to parse params: %w", err)
	}
	// Normalize []interface{} to []float32 for vectors.
	for k, v := range params {
		if slice, ok := v.([]interface{}); ok {
			vec := make([]float32, len(slice))
			isVec := true
			for i, val := range slice {
				if f, ok := val.(float64); ok {
					vec[i] = float32(f)
				} else {
					isVec = false
					break
				}
			}
			if isVec {
				params[k] = vec
			}
		}
	}
	return params, nil
}

//export DatabaseQueryWithParams
func DatabaseQueryWithParams(dbID C.int, sql *C.char, paramsJSON *C.char) *C.char {
	mu.RLock()
	db, ok := dbs[int(dbID)]
	mu.RUnlock()

	if !ok {
		return C.CString(sqlErrorJSON(fmt.Errorf("database not found")))
	}

	goSQL := C.GoString(sql)

	params, err := queryParamsFromJSON(paramsJSON)
	if err != nil {
		return C.CString(sqlErrorJSON(err))
	}

	return sqlResultsJSON(db.QueryWithParams(context.Background(), goSQL, params))
}

func sqlResultsJSON(results *libravdb.SearchResults, err error) *C.char {
	if err != nil {
		return C.CString(sqlErrorJSON(err))
	}

	bytes, err := apexjson.Marshal(results)
	if err != nil {
		return C.CString(sqlErrorJSON(fmt.Errorf("failed to marshal results: %w", err)))
	}
	return C.CString(string(bytes))
}

//export DatabasePrepare
func DatabasePrepare(dbID C.int, sql *C.char) *C.char {
	mu.RLock()
	db := dbs[int(dbID)]
	mu.RUnlock()
	if db == nil {
		return C.CString(sqlErrorJSON(fmt.Errorf("database not found")))
	}
	stmt, err := db.Prepare(C.GoString(sql))
	if err != nil {
		return C.CString(sqlErrorJSON(err))
	}
	mu.Lock()
	defer mu.Unlock()
	if dbs[int(dbID)] != db || nextStatementID > 1<<31-1 {
		_ = stmt.Close()
		return C.CString(sqlErrorJSON(fmt.Errorf("cannot register prepared statement")))
	}
	id := nextStatementID
	nextStatementID++
	statements[id] = statementHandle{dbID: int(dbID), stmt: stmt}
	return C.CString(fmt.Sprintf(`{"statement_id":%d}`, id))
}

//export DatabaseExecutePrepared
func DatabaseExecutePrepared(statementID C.int, paramsJSON *C.char) *C.char {
	mu.RLock()
	h := statements[int(statementID)]
	mu.RUnlock()
	if h.stmt == nil {
		return C.CString(sqlErrorJSON(fmt.Errorf("prepared statement not found")))
	}
	params, err := queryParamsFromJSON(paramsJSON)
	if err != nil {
		return C.CString(sqlErrorJSON(err))
	}
	return sqlResultsJSON(h.stmt.Execute(context.Background(), params))
}

//export DatabaseFinalize
func DatabaseFinalize(statementID C.int) *C.char {
	mu.RLock()
	h := statements[int(statementID)]
	mu.RUnlock()
	if h.stmt == nil {
		return C.CString(sqlErrorJSON(fmt.Errorf("prepared statement not found")))
	}
	// Keep it visible to concurrent CloseDB until outstanding executions drain.
	_ = h.stmt.Close()
	mu.Lock()
	delete(statements, int(statementID))
	mu.Unlock()
	return nil
}

//export DatabaseOpenSQLSession
func DatabaseOpenSQLSession(dbID C.int) *C.char {
	mu.RLock()
	db, ok := dbs[int(dbID)]
	mu.RUnlock()
	if !ok {
		return C.CString(sqlErrorJSON(fmt.Errorf("database not found")))
	}

	session, err := db.NewSQLSession(context.Background())
	if err != nil {
		return C.CString(sqlErrorJSON(err))
	}
	mu.Lock()
	if dbs[int(dbID)] != db || nextSessionID > 1<<31-1 {
		mu.Unlock()
		_ = session.Close()
		return C.CString(sqlErrorJSON(fmt.Errorf("cannot register session")))
	}
	id := nextSessionID
	nextSessionID++
	sessions[id] = sessionHandle{dbID: int(dbID), session: session, edges: new(edgeColumns), prepared: make(map[int]*libravdb.SessionStatement)}
	mu.Unlock()

	payload, marshalErr := apexjson.Marshal(map[string]interface{}{
		"session_id": id,
	})
	if marshalErr != nil {
		_ = session.Close()
		return C.CString(sqlErrorJSON(fmt.Errorf("failed to marshal epoch response: %w", marshalErr)))
	}
	return C.CString(string(payload))
}

//export DatabaseSessionPrepare
func DatabaseSessionPrepare(sessionID C.int, sql *C.char) *C.char {
	mu.RLock()
	h := sessions[int(sessionID)]
	mu.RUnlock()
	if h.session == nil {
		return C.CString(sqlErrorJSON(fmt.Errorf("SQL session not found")))
	}
	stmt, err := h.session.Prepare(C.GoString(sql))
	if err != nil {
		return C.CString(sqlErrorJSON(err))
	}
	mu.Lock()
	if sessions[int(sessionID)].session != h.session || stmt.Closed() || nextStatementID > 1<<31-1 {
		mu.Unlock()
		_ = stmt.Close()
		return C.CString(sqlErrorJSON(fmt.Errorf("cannot register session statement")))
	}
	id := nextStatementID
	nextStatementID++
	h.prepared[id] = stmt
	mu.Unlock()
	return C.CString(fmt.Sprintf(`{"statement_id":%d}`, id))
}

//export DatabaseSessionExecutePrepared
func DatabaseSessionExecutePrepared(sessionID, statementID C.int, paramsJSON *C.char) *C.char {
	mu.RLock()
	stmt := sessions[int(sessionID)].prepared[int(statementID)]
	mu.RUnlock()
	if stmt == nil {
		return C.CString(sqlErrorJSON(libravdb.ErrStatementExpired))
	}
	params, err := queryParamsFromJSON(paramsJSON)
	if err != nil {
		return C.CString(sqlErrorJSON(err))
	}
	return sqlResultsJSON(stmt.Execute(params))
}

//export DatabaseSessionFinalize
func DatabaseSessionFinalize(sessionID, statementID C.int) {
	mu.Lock()
	m := sessions[int(sessionID)].prepared
	stmt := m[int(statementID)]
	delete(m, int(statementID))
	mu.Unlock()
	if stmt != nil {
		_ = stmt.Close()
	}
}

//export DatabaseSessionQuery
func DatabaseSessionQuery(sessionID C.int, sql *C.char, paramsJSON *C.char) *C.char {
	mu.RLock()
	handle, ok := sessions[int(sessionID)]
	mu.RUnlock()
	if !ok || handle.session == nil {
		return C.CString(sqlErrorJSON(fmt.Errorf("SQL session not found")))
	}
	params, err := queryParamsFromJSON(paramsJSON)
	if err != nil {
		return C.CString(sqlErrorJSON(err))
	}
	results, err := handle.session.QueryWithParams(C.GoString(sql), params)
	// Reclaim IDs even when ending the transaction returned a commit error.
	// Closed reads an atomic pointer and never takes the session lock.
	mu.RLock()
	var expired []int
	for id, stmt := range handle.prepared {
		if stmt.Closed() {
			expired = append(expired, id)
		}
	}
	mu.RUnlock()
	if len(expired) > 0 {
		mu.Lock()
		for _, id := range expired {
			delete(handle.prepared, id)
		}
		mu.Unlock()
	}
	if err != nil {
		return C.CString(sqlErrorJSON(err))
	}
	bytes, err := apexjson.Marshal(results)
	if err != nil {
		return C.CString(sqlErrorJSON(fmt.Errorf("failed to marshal results: %w", err)))
	}
	return C.CString(string(bytes))
}

//export DatabaseCloseSQLSession
func DatabaseCloseSQLSession(sessionID C.int) *C.char {
	mu.Lock()
	handle, ok := sessions[int(sessionID)]
	if ok {
		delete(sessions, int(sessionID))
	}
	mu.Unlock()
	if !ok || handle.session == nil {
		return C.CString(sqlErrorJSON(fmt.Errorf("SQL session not found")))
	}
	if err := handle.session.Close(); err != nil {
		return C.CString(sqlErrorJSON(err))
	}
	return nil
}

//export DatabaseLatestCommitLSN
func DatabaseLatestCommitLSN(dbID C.int) *C.char {
	mu.RLock()
	db, ok := dbs[int(dbID)]
	mu.RUnlock()

	if !ok {
		return C.CString(`{"error":"database not found"}`)
	}

	lsn, err := db.LatestCommitLSN(context.Background())
	if err != nil {
		errBytes, _ := apexjson.Marshal(map[string]string{"error": err.Error()})
		return C.CString(string(errBytes))
	}
	// Keep the value as a decimal string in the C ABI. JSON numbers are not
	// exact for all uint64 values in JavaScript, while the SDK wrappers convert
	// this one representation to Python int, Rust u64, or TypeScript bigint.
	result, _ := apexjson.Marshal(map[string]string{"lsn": strconv.FormatUint(lsn, 10)})
	return C.CString(string(result))
}

func main() {
	// Required for c-shared build mode, but ignored
}

//export DatabaseSessionAddOutgoingEdges
func DatabaseSessionAddOutgoingEdges(sessionID C.int, payload *C.char) *C.char {
	mu.RLock()
	handle, ok := sessions[int(sessionID)]
	mu.RUnlock()
	if !ok || handle.session == nil {
		return C.CString(sqlErrorJSON(fmt.Errorf("SQL session not found")))
	}
	var batch struct {
		SourceTable string   `json:"source_table"`
		Source      string   `json:"source"`
		Kind        string   `json:"kind"`
		TargetTable string   `json:"target_table"`
		Targets     []string `json:"targets"`
	}
	if payload == nil {
		return C.CString(sqlErrorJSON(fmt.Errorf("missing edge batch")))
	}
	if err := apexjson.Unmarshal([]byte(C.GoString(payload)), &batch); err != nil {
		return C.CString(sqlErrorJSON(err))
	}
	if err := handle.session.AddOutgoingEdges(batch.SourceTable, batch.Source, batch.Kind, batch.TargetTable, batch.Targets); err != nil {
		return C.CString(sqlErrorJSON(err))
	}
	return nil
}

//export DatabaseSessionUpsertRows
func DatabaseSessionUpsertRows(sessionID C.int, table, payload *C.char) *C.char {
	mu.RLock()
	handle, ok := sessions[int(sessionID)]
	mu.RUnlock()
	if !ok || handle.session == nil || table == nil || payload == nil {
		return C.CString(sqlErrorJSON(fmt.Errorf("invalid row batch or session")))
	}
	// Borrow only for this call. UpsertRowsJSON copies retained fields and
	// resets the session decoder before returning to the caller.
	data := unsafe.Slice((*byte)(unsafe.Pointer(payload)), int(C.strlen(payload)))
	if err := handle.session.UpsertRowsJSON(C.GoString(table), data); err != nil {
		return C.CString(sqlErrorJSON(err))
	}
	return nil
}
