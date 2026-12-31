import koffi from 'koffi';
import * as os from 'os';
import * as path from 'path';

import * as fs from 'fs';

let ext = '.so';
if (os.platform() === 'darwin') {
    ext = '.dylib';
} else if (os.platform() === 'win32') {
    ext = '.dll';
}

let libPath = path.resolve(__dirname, '../ext/libravdb' + ext);
if (!fs.existsSync(libPath)) {
    // Fallback for local development
    libPath = path.resolve(__dirname, '../../cgo/libravdb' + ext);
}

const lib = koffi.load(libPath);

const CString = 'void *';
const CFloatArray = koffi.pointer('float');
const CStringArray = koffi.pointer('str');

// LibraEdgeColumn is passed by value. The packed UTF-8 buffers are borrowed
// for one synchronous call, including on platforms with 64-bit size_t.
const edgeColumn = koffi.struct({
    data: CString, count: 'size_t', packed: CString, bytes: 'size_t',
});

export const _lib = {
    OpenDB: lib.func('OpenDB', 'int', ['str']),
    CloseDB: lib.func('CloseDB', 'int', ['int']),
    CreateCollection: lib.func('CreateCollection', 'int', ['int', 'str', 'int']),
    GetCollection: lib.func('GetCollection', 'int', ['int', 'str']),
    InsertVector: lib.func('InsertVector', CString, ['int', 'str', CFloatArray, 'int', 'str']),
    UpsertVector: lib.func('UpsertVector', CString, ['int', 'str', CFloatArray, 'int', 'str']),
    UpdateVector: lib.func('UpdateVector', CString, ['int', 'str', CFloatArray, 'int', 'str']),
    DeleteVector: lib.func('DeleteVector', CString, ['int', 'str']),
    QueryVector: lib.func('QueryVector', CString, ['int', CFloatArray, 'int', 'int', 'str']),
    GetCollectionStats: lib.func('GetCollectionStats', CString, ['int']),
    OptimizeCollection: lib.func('OptimizeCollection', CString, ['int', 'str']),
    ListCollections: lib.func('ListCollections', CString, ['int']),
    DeleteCollection: lib.func('DeleteCollection', CString, ['int', 'str']),
    Vacuum: lib.func('Vacuum', CString, ['int']),
    Backup: lib.func('Backup', CString, ['int', 'str']),
    DropDatabase: lib.func('DropDatabase', CString, ['int']),
    SetGlobalMemoryLimit: lib.func('SetGlobalMemoryLimit', CString, ['int', 'longlong']),
    GetGlobalMemoryUsage: lib.func('GetGlobalMemoryUsage', CString, ['int']),
    TriggerGlobalGC: lib.func('TriggerGlobalGC', CString, ['int']),
    Ping: lib.func('Ping', CString, ['int']),
    GetDatabaseHealth: lib.func('GetDatabaseHealth', CString, ['int']),
    GetDatabaseStats: lib.func('GetDatabaseStats', CString, ['int']),
    InsertBatch: lib.func('InsertBatch', CString, ['int', CStringArray, CFloatArray, 'int', 'int', CStringArray]),
    DeleteBatch: lib.func('DeleteBatch', CString, ['int', CStringArray, 'int']),
    ScanCollection: lib.func('ScanCollection', CString, ['int', 'int', 'int']),

    GetVector: lib.func('GetVector', CString, ['int', 'str']),
    GetCollectionCount: lib.func('GetCollectionCount', 'longlong', ['int']),
    UpdateVectorIfVersion: lib.func('UpdateVectorIfVersion', CString, ['int', 'str', CFloatArray, 'int', 'str', 'uint64']),
    DeleteVectorIfVersion: lib.func('DeleteVectorIfVersion', CString, ['int', 'str', 'uint64']),
    SetCollectionMemoryLimit: lib.func('SetCollectionMemoryLimit', CString, ['int', 'longlong']),
    GetCollectionMemoryUsage: lib.func('GetCollectionMemoryUsage', CString, ['int']),
    TriggerCollectionGC: lib.func('TriggerCollectionGC', CString, ['int']),
    EnableMemoryMapping: lib.func('EnableMemoryMapping', CString, ['int', 'str']),
    DisableMemoryMapping: lib.func('DisableMemoryMapping', CString, ['int']),
    SaveIndex: lib.func('SaveIndex', CString, ['int', 'str']),
    LoadIndex: lib.func('LoadIndex', CString, ['int', 'str']),

    DatabaseQuery: lib.func('DatabaseQuery', CString, ['int', 'str']),
    DatabaseQueryWithParams: lib.func('DatabaseQueryWithParams', CString, ['int', 'str', 'str']),
    DatabaseOpenCursor: lib.func('DatabaseOpenCursor', CString, ['int', 'str', 'str', 'int']),
    DatabaseCursorNext: lib.func('DatabaseCursorNext', CString, ['int']),
    DatabaseCancelCursor: lib.func('DatabaseCancelCursor', 'void', ['int']),
    DatabaseCloseCursor: lib.func('DatabaseCloseCursor', 'void', ['int']),
    DatabasePrepare: lib.func('DatabasePrepare', CString, ['int', 'str']),
    DatabaseExecutePrepared: lib.func('DatabaseExecutePrepared', CString, ['int', 'str']),
    DatabaseFinalize: lib.func('DatabaseFinalize', CString, ['int']),
    DatabaseOpenSQLSession: lib.func('DatabaseOpenSQLSession', CString, ['int']),
    DatabaseSessionPrepare: lib.func('DatabaseSessionPrepare', CString, ['int', 'str']),
    DatabaseSessionExecutePrepared: lib.func('DatabaseSessionExecutePrepared', CString, ['int', 'int', 'str']),
    DatabaseSessionFinalize: lib.func('DatabaseSessionFinalize', 'void', ['int', 'int']),
    DatabaseSessionQuery: lib.func('DatabaseSessionQuery', CString, ['int', 'str', 'str']),
    DatabaseCloseSQLSession: lib.func('DatabaseCloseSQLSession', CString, ['int']),
    DatabaseSessionUpsertRows: lib.func('DatabaseSessionUpsertRows', CString, ['int', 'str', 'str']),
    DatabaseSessionAddOutgoingEdges: lib.func('DatabaseSessionAddOutgoingEdges', CString, ['int', 'str']),
    DatabaseSessionAddGraphEdges: lib.func('DatabaseSessionAddGraphEdges', CString, [
        'int', edgeColumn, edgeColumn, edgeColumn, edgeColumn, edgeColumn, edgeColumn,
    ]),
    DatabaseLatestCommitLSN: lib.func('DatabaseLatestCommitLSN', CString, ['int']),

    FreeString: lib.func('FreeString', 'void', [CString]),
};

export function _from_c_string(ptr: any): string | null {
    if (!ptr || koffi.address(ptr) === 0n) return null;
    try {
        return koffi.decode(ptr, 'char', -1);
    } finally {
        _lib.FreeString(ptr);
    }
}
