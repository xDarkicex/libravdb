import json
from typing import List, Dict, Any, Optional

from .core import _EdgeColumn, _to_c_string, _from_c_string, _lib, c_float_p
from .filters import Filter
import ctypes


class SQLError(RuntimeError):
    """Structured SQL execution error returned by the native LibraVDB API."""

    def __init__(self, operation: str, message: str, code: str = "", sqlstate: str = ""):
        self.operation = operation
        self.code = code
        self.sqlstate = sqlstate
        super().__init__(f"{operation} failed [{code or sqlstate or 'sql.error'}]: {message}")


def _raise_query_error(res_json: str, operation: str):
    try:
        payload = json.loads(res_json)
    except json.JSONDecodeError:
        return
    if not isinstance(payload, dict) or "error" not in payload:
        return
    details = payload.get("error_details") or {}
    if not isinstance(details, dict):
        details = {}
    message = payload.get("error")
    if isinstance(message, dict):
        message = message.get("message", "SQL execution failed")
    raise SQLError(
        operation,
        str(message or details.get("message") or "SQL execution failed"),
        str(details.get("code") or ""),
        str(details.get("sqlstate") or ""),
    )


def _edge_column(values, properties=False):
    if values is None and properties:
        return _EdgeColumn()
    if isinstance(values, (str, bytes)):
        raise TypeError("expected an edge column, not a string")
    if properties:
        values = [_edge_property(value) for value in values]
    elif not isinstance(values, (list, tuple)):
        values = list(values)
    if not values:
        return _EdgeColumn(None, 0, b"", 0) if properties else _EdgeColumn()
    packed = ("\0".join(values) + "\0").encode("utf-8")
    if packed.count(b"\0") != len(values):
        raise ValueError("edge values must not contain NUL")
    return _EdgeColumn(None, len(values), packed, len(packed))


def _edge_property(value):
    if value is None:
        return ""
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    if not isinstance(value, str) or not value:
        raise ValueError("expected a JSON object or None")
    return value


class SQLCursor:
    """Iterator of SQL result batches. Use a with block for early exit."""

    def __init__(self, cursor_id: int):
        self._id = cursor_id

    def __iter__(self):
        return self

    def __next__(self):
        if not self._id:
            raise StopIteration
        try:
            text = _from_c_string(_lib.DatabaseCursorNext(self._id))
            page = json.loads(text)
            if "error" in page:
                _raise_query_error(text, "CursorNext")
            if page["results"]:
                return page
        except BaseException:
            self.close()
            raise
        self.close()
        raise StopIteration

    def cancel(self):
        if self._id:
            _lib.DatabaseCancelCursor(self._id)

    def close(self):
        if self._id:
            _lib.DatabaseCloseCursor(self._id)
            self._id = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class SessionStatement:
    """Prepared handle for a single active epoch."""

    def __init__(self, session_id: int, statement_id: int):
        self._session_id = session_id
        self._id = statement_id

    def execute(self, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if not self._id:
            raise RuntimeError("Session statement is closed")
        payload = json.dumps(params or {}, allow_nan=False)
        text = _from_c_string(_lib.DatabaseSessionExecutePrepared(
            self._session_id, self._id, _to_c_string(payload)))
        _raise_query_error(text, "SessionExecutePrepared")
        return json.loads(text)

    def close(self):
        if self._id:
            _lib.DatabaseSessionFinalize(self._session_id, self._id)
            self._id = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class SQLSession:
    """Connection-local SQL session, including epoch transactions."""

    def __init__(self, session_id: int):
        self._session_id = session_id
        self._closed = False

    def query(self, sql: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if self._closed:
            raise RuntimeError("SQL session is closed")
        params_str = json.dumps(params) if params else ""
        res_ptr = _lib.DatabaseSessionQuery(
            self._session_id,
            _to_c_string(sql),
            _to_c_string(params_str),
        )
        res_json = _from_c_string(res_ptr)
        if not res_json:
            return {}
        _raise_query_error(res_json, "SessionQuery")
        return json.loads(res_json)

    def prepare(self, sql: str) -> SessionStatement:
        if self._closed:
            raise RuntimeError("SQL session is closed")
        if not hasattr(_lib, "DatabaseSessionPrepare"):
            raise RuntimeError("Native library lacks session prepare support")
        if "\x00" in sql:
            raise ValueError("Invalid SQL string")
        text = _from_c_string(_lib.DatabaseSessionPrepare(
            self._session_id, _to_c_string(sql)))
        _raise_query_error(text, "SessionPrepare")
        return SessionStatement(self._session_id, int(json.loads(text)["statement_id"]))

    def upsert_rows(self, table: str, rows: List[Dict[str, Any]]) -> None:
        """Stage uniform rows by string id in an epoch. None means SQL NULL.
        Supply JSON columns as Python values. Roll back on any error.
        """
        if self._closed:
            raise RuntimeError("SQL session is closed")
        if not hasattr(_lib, "DatabaseSessionUpsertRows"):
            raise NotImplementedError("Native library lacks row batches")
        if not table or "\x00" in table:
            raise ValueError("Invalid table name")
        payload = json.dumps(rows, ensure_ascii=False, allow_nan=False)
        result = _lib.DatabaseSessionUpsertRows(
            self._session_id, _to_c_string(table), _to_c_string(payload))
        if result:
            _raise_query_error(_from_c_string(result), "UpsertRows")

    def add_graph_edges(self, source_tables, sources, kinds, target_tables, targets,
                        properties=None) -> None:
        """Stage parallel columns in order. Each property is a dict, JSON string or None."""
        if self._closed:
            raise RuntimeError("SQL session is closed")
        if not hasattr(_lib, "DatabaseSessionAddGraphEdges"):
            raise NotImplementedError("Native library lacks columnar graph batches")
        columns = [_edge_column(c) for c in
                   (source_tables, sources, kinds, target_tables, targets)]
        columns.append(_edge_column(properties, properties=True))
        result = _lib.DatabaseSessionAddGraphEdges(self._session_id, *columns)
        if result:
            _raise_query_error(_from_c_string(result), "AddGraphEdges")

    def add_outgoing_edges(self, source_table: str, source: str, kind: str,
                           target_table: str, targets: List[str]) -> None:
        """Stage ordered edges in the current epoch, with one native call."""
        if self._closed:
            raise RuntimeError("SQL session is closed")
        if not hasattr(_lib, "DatabaseSessionAddOutgoingEdges"):
            raise NotImplementedError("Native library lacks edge batches")
        payload = json.dumps(dict(source_table=source_table, source=source, kind=kind,
                                  target_table=target_table, targets=targets), ensure_ascii=False)
        result = _lib.DatabaseSessionAddOutgoingEdges(self._session_id, _to_c_string(payload))
        if result:
            _raise_query_error(_from_c_string(result), "AddOutgoingEdges")

    def close(self):
        if self._closed:
            return
        err_ptr = _lib.DatabaseCloseSQLSession(self._session_id)
        err_json = _from_c_string(err_ptr)
        if err_json:
            _raise_query_error(err_json, "SessionClose")
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is None:
                self.query("COMMIT")
            else:
                self.query("ROLLBACK")
        finally:
            # Closing an active session also rolls back in the native engine;
            # always release the bridge handle even if COMMIT/ROLLBACK fails.
            self.close()
        return False

class Collection:
    def __init__(self, handle: int, dim: int):
        self._handle = handle
        self._dim = dim

    def insert(self, id: str, vector: List[float], metadata: Dict[str, Any] = None):
        if len(vector) != self._dim:
            raise ValueError(f"Vector dimension must be {self._dim}, got {len(vector)}")

        # Convert python list to C float array
        float_array = (ctypes.c_float * self._dim)(*vector)
        
        meta_str = json.dumps(metadata) if metadata else ""

        err_ptr = _lib.InsertVector(
            self._handle,
            _to_c_string(id),
            float_array,
            self._dim,
            _to_c_string(meta_str)
        )
        
        err_msg = _from_c_string(err_ptr)
        if err_msg is not None:
            raise RuntimeError(f"Insert failed: {err_msg}")

    def upsert(self, id: str, vector: List[float], metadata: Dict[str, Any] = None):
        if len(vector) != self._dim:
            raise ValueError(f"Vector dimension must be {self._dim}, got {len(vector)}")

        float_array = (ctypes.c_float * self._dim)(*vector)
        meta_str = json.dumps(metadata) if metadata else ""

        err_ptr = _lib.UpsertVector(
            self._handle,
            _to_c_string(id),
            float_array,
            self._dim,
            _to_c_string(meta_str)
        )
        
        err_msg = _from_c_string(err_ptr)
        if err_msg is not None:
            raise RuntimeError(f"Upsert failed: {err_msg}")

    def delete(self, id: str):
        err_ptr = _lib.DeleteVector(self._handle, _to_c_string(id))
        err_msg = _from_c_string(err_ptr)
        if err_msg is not None:
            raise RuntimeError(f"Delete failed: {err_msg}")
            
    def stats(self) -> Dict[str, Any]:
        res_ptr = _lib.GetCollectionStats(self._handle)
        res_json = _from_c_string(res_ptr)
        if not res_json:
            return {}
        if res_json.startswith('{"error"'):
            err = json.loads(res_json)
            raise RuntimeError(f"Stats failed: {err.get('error')}")
        return json.loads(res_json)

    def search(self, vector: List[float], k: int = 10, filter: Optional[Filter] = None) -> List[Dict[str, Any]]:
        if len(vector) != self._dim:
            raise ValueError(f"Vector dimension must be {self._dim}, got {len(vector)}")

        float_array = (ctypes.c_float * self._dim)(*vector)
        
        filter_str = json.dumps(filter.to_json()) if filter else ""
        
        res_ptr = _lib.QueryVector(
            self._handle,
            float_array,
            self._dim,
            k,
            _to_c_string(filter_str)
        )
        
        res_json = _from_c_string(res_ptr)
        if not res_json:
            return []
            
        if res_json.startswith('{"error"'):
            err = json.loads(res_json)
            raise RuntimeError(f"Search failed: {err.get('error')}")
            
        return json.loads(res_json)

    def scan(self, offset: int = 0, limit: int = 100) -> List[Dict[str, Any]]:
        res_ptr = _lib.ScanCollection(self._handle, offset, limit)
        res_json = _from_c_string(res_ptr)
        if not res_json:
            return []
        if res_json.startswith('{"error"'):
            err = json.loads(res_json)
            raise RuntimeError(f"Scan failed: {err.get('error')}")
        return json.loads(res_json)

    def update(self, id: str, vector: List[float], metadata: Dict[str, Any] = None):
        if len(vector) != self._dim:
            raise ValueError(f"Vector dimension must be {self._dim}, got {len(vector)}")

        float_array = (ctypes.c_float * self._dim)(*vector)
        meta_str = json.dumps(metadata) if metadata else ""

        err_ptr = _lib.UpdateVector(
            self._handle,
            _to_c_string(id),
            float_array,
            self._dim,
            _to_c_string(meta_str)
        )
        
        err_msg = _from_c_string(err_ptr)
        if err_msg is not None:
            raise RuntimeError(f"Update failed: {err_msg}")

    def insert_batch(self, ids: List[str], vectors: List[List[float]], metadata: List[Dict[str, Any]] = None):
        count = len(ids)
        if len(vectors) != count:
            raise ValueError("ids and vectors must have the same length")
        if metadata and len(metadata) != count:
            raise ValueError("ids and metadata must have the same length")
        
        flat_vectors = []
        for v in vectors:
            if len(v) != self._dim:
                raise ValueError(f"All vectors must have dimension {self._dim}")
            flat_vectors.extend(v)
            
        float_array = (ctypes.c_float * len(flat_vectors))(*flat_vectors)
        
        str_array_type = ctypes.c_char_p * count
        ids_array = str_array_type(*[_to_c_string(i) for i in ids])
        
        metas_array = None
        if metadata:
            metas_array = str_array_type(*[_to_c_string(json.dumps(m)) if m else None for m in metadata])

        err_ptr = _lib.InsertBatch(
            self._handle,
            ids_array,
            float_array,
            count,
            self._dim,
            metas_array
        )
        err_msg = _from_c_string(err_ptr)
        if err_msg is not None:
            raise RuntimeError(f"InsertBatch failed: {err_msg}")

    def delete_batch(self, ids: List[str]):
        count = len(ids)
        str_array_type = ctypes.c_char_p * count
        ids_array = str_array_type(*[_to_c_string(i) for i in ids])

        err_ptr = _lib.DeleteBatch(self._handle, ids_array, count)
        err_msg = _from_c_string(err_ptr)
        if err_msg is not None:
            raise RuntimeError(f"DeleteBatch failed: {err_msg}")

    def get(self, id: str) -> Dict[str, Any]:
        res_ptr = _lib.GetVector(self._handle, _to_c_string(id))
        res_json = _from_c_string(res_ptr)
        if not res_json:
            raise RuntimeError(f"Failed to get vector {id}")
        if res_json.startswith('{"error"'):
            err = json.loads(res_json)
            raise RuntimeError(f"Get failed: {err.get('error')}")
        return json.loads(res_json)

    def count(self) -> int:
        c = _lib.GetCollectionCount(self._handle)
        if c < 0:
            raise RuntimeError("Failed to get collection count")
        return c

    def update_if_version(self, id: str, vector: List[float], expected_version: int, metadata: Dict[str, Any] = None):
        if len(vector) != self._dim:
            raise ValueError(f"Vector dimension must be {self._dim}, got {len(vector)}")

        float_array = (ctypes.c_float * self._dim)(*vector)
        meta_str = json.dumps(metadata) if metadata else ""

        err_ptr = _lib.UpdateVectorIfVersion(
            self._handle,
            _to_c_string(id),
            float_array,
            self._dim,
            _to_c_string(meta_str),
            expected_version
        )
        
        err_msg = _from_c_string(err_ptr)
        if err_msg is not None:
            raise RuntimeError(f"UpdateIfVersion failed: {err_msg}")

    def delete_if_version(self, id: str, expected_version: int):
        err_ptr = _lib.DeleteVectorIfVersion(self._handle, _to_c_string(id), expected_version)
        err_msg = _from_c_string(err_ptr)
        if err_msg is not None:
            raise RuntimeError(f"DeleteIfVersion failed: {err_msg}")

    def set_memory_limit(self, limit: int):
        err_ptr = _lib.SetCollectionMemoryLimit(self._handle, limit)
        err_msg = _from_c_string(err_ptr)
        if err_msg is not None:
            raise RuntimeError(f"SetMemoryLimit failed: {err_msg}")

    def memory_usage(self) -> Dict[str, Any]:
        res_ptr = _lib.GetCollectionMemoryUsage(self._handle)
        res_json = _from_c_string(res_ptr)
        if not res_json:
            return {}
        if res_json.startswith('{"error"'):
            err = json.loads(res_json)
            raise RuntimeError(f"Memory usage failed: {err.get('error')}")
        return json.loads(res_json)

    def trigger_gc(self):
        err_ptr = _lib.TriggerCollectionGC(self._handle)
        err_msg = _from_c_string(err_ptr)
        if err_msg is not None:
            raise RuntimeError(f"TriggerGC failed: {err_msg}")

    def enable_memory_mapping(self, path: str):
        err_ptr = _lib.EnableMemoryMapping(self._handle, _to_c_string(path))
        err_msg = _from_c_string(err_ptr)
        if err_msg is not None:
            raise RuntimeError(f"EnableMemoryMapping failed: {err_msg}")

    def disable_memory_mapping(self):
        err_ptr = _lib.DisableMemoryMapping(self._handle)
        err_msg = _from_c_string(err_ptr)
        if err_msg is not None:
            raise RuntimeError(f"DisableMemoryMapping failed: {err_msg}")

    def save_index(self, path: str):
        err_ptr = _lib.SaveIndex(self._handle, _to_c_string(path))
        err_msg = _from_c_string(err_ptr)
        if err_msg is not None:
            raise RuntimeError(f"SaveIndex failed: {err_msg}")

    def load_index(self, path: str):
        err_ptr = _lib.LoadIndex(self._handle, _to_c_string(path))
        err_msg = _from_c_string(err_ptr)
        if err_msg is not None:
            raise RuntimeError(f"LoadIndex failed: {err_msg}")


class LibraVDB:
    def __init__(self, path: str):
        self._handle = _lib.OpenDB(_to_c_string(path))
        if self._handle < 0:
            raise RuntimeError(f"Failed to open database at {path}")
            

    def close(self):
        if self._handle >= 0:
            _lib.CloseDB(self._handle)
            self._handle = -1

    def create_collection(self, name: str, dimension: int) -> Collection:
        col_handle = _lib.CreateCollection(self._handle, _to_c_string(name), dimension)
        if col_handle < 0:
            raise RuntimeError(f"Failed to create collection {name}")
        return Collection(col_handle, dimension)
        
    def get_collection(self, name: str, dimension: int) -> Collection:
        col_handle = _lib.GetCollection(self._handle, _to_c_string(name))
        if col_handle < 0:
            raise RuntimeError(f"Failed to get collection {name}")
        return Collection(col_handle, dimension)

    def optimize_collection(self, name: str):
        err_ptr = _lib.OptimizeCollection(self._handle, _to_c_string(name))
        err_msg = _from_c_string(err_ptr)
        if err_msg is not None:
            raise RuntimeError(f"Optimize failed: {err_msg}")

    def list_collections(self) -> List[str]:
        res_ptr = _lib.ListCollections(self._handle)
        res_json = _from_c_string(res_ptr)
        if not res_json:
            return []
        if res_json.startswith('{"error"'):
            err = json.loads(res_json)
            raise RuntimeError(f"List collections failed: {err.get('error')}")
        return json.loads(res_json)

    def delete_collection(self, name: str):
        err_ptr = _lib.DeleteCollection(self._handle, _to_c_string(name))
        err_msg = _from_c_string(err_ptr)
        if err_msg is not None:
            raise RuntimeError(f"Delete collection failed: {err_msg}")

    def vacuum(self):
        err_ptr = _lib.Vacuum(self._handle)
        err_msg = _from_c_string(err_ptr)
        if err_msg is not None:
            raise RuntimeError(f"Vacuum failed: {err_msg}")

    def backup(self, dest: str):
        err_ptr = _lib.Backup(self._handle, _to_c_string(dest))
        err_msg = _from_c_string(err_ptr)
        if err_msg is not None:
            raise RuntimeError(f"Backup failed: {err_msg}")

    def drop(self):
        err_ptr = _lib.DropDatabase(self._handle)
        err_msg = _from_c_string(err_ptr)
        if err_msg is not None:
            raise RuntimeError(f"Drop database failed: {err_msg}")

    def set_memory_limit(self, limit: int):
        err_ptr = _lib.SetGlobalMemoryLimit(self._handle, limit)
        err_msg = _from_c_string(err_ptr)
        if err_msg is not None:
            raise RuntimeError(f"Set memory limit failed: {err_msg}")

    def memory_usage(self) -> Dict[str, Any]:
        res_ptr = _lib.GetGlobalMemoryUsage(self._handle)
        res_json = _from_c_string(res_ptr)
        if not res_json:
            return {}
        if res_json.startswith('{"error"'):
            err = json.loads(res_json)
            raise RuntimeError(f"Memory usage failed: {err.get('error')}")
        return json.loads(res_json)

    def trigger_gc(self):
        err_ptr = _lib.TriggerGlobalGC(self._handle)
        err_msg = _from_c_string(err_ptr)
        if err_msg is not None:
            raise RuntimeError(f"Trigger GC failed: {err_msg}")

    def ping(self):
        err_ptr = _lib.Ping(self._handle)
        err_msg = _from_c_string(err_ptr)
        if err_msg is not None:
            raise RuntimeError(f"Ping failed: {err_msg}")

    def health(self) -> Dict[str, Any]:
        res_ptr = _lib.GetDatabaseHealth(self._handle)
        res_json = _from_c_string(res_ptr)
        if not res_json:
            return {}
        if res_json.startswith('{"error"'):
            err = json.loads(res_json)
            raise RuntimeError(f"Health failed: {err.get('error')}")
        return json.loads(res_json)

    def stats(self) -> Dict[str, Any]:
        res_ptr = _lib.GetDatabaseStats(self._handle)
        res_json = _from_c_string(res_ptr)
        if not res_json:
            return {}
        if res_json.startswith('{"error"'):
            err = json.loads(res_json)
            raise RuntimeError(f"Database Stats failed: {err.get('error')}")
        return json.loads(res_json)

    def query(self, sql: str) -> Dict[str, Any]:
        res_ptr = _lib.DatabaseQuery(self._handle, _to_c_string(sql))
        res_json = _from_c_string(res_ptr)
        if not res_json:
            return {}
        _raise_query_error(res_json, "Query")
        return json.loads(res_json)

    def query_with_params(self, sql: str, params: Dict[str, Any]) -> Dict[str, Any]:
        params_str = json.dumps(params) if params else ""
        res_ptr = _lib.DatabaseQueryWithParams(
            self._handle,
            _to_c_string(sql),
            _to_c_string(params_str)
        )
        res_json = _from_c_string(res_ptr)
        if not res_json:
            return {}
        _raise_query_error(res_json, "QueryWithParams")
        return json.loads(res_json)

    def cursor(self, sql: str, params: Optional[Dict[str, Any]] = None,
               batch_size: int = 256) -> SQLCursor:
        if not hasattr(_lib, "DatabaseOpenCursor"):
            raise RuntimeError("Native library lacks cursor support")
        if type(batch_size) is not int or not 1 <= batch_size <= 65536:
            raise ValueError("Cursor batch size must be between 1 and 65536")
        if "\x00" in sql:
            raise ValueError("Invalid SQL string")
        text = _from_c_string(_lib.DatabaseOpenCursor(
            self._handle, _to_c_string(sql),
            _to_c_string(json.dumps(params or {}, allow_nan=False)), batch_size))
        _raise_query_error(text, "OpenCursor")
        return SQLCursor(json.loads(text)["cursor_id"])

    def open_session(self) -> SQLSession:
        res_ptr = _lib.DatabaseOpenSQLSession(self._handle)
        res_json = _from_c_string(res_ptr)
        if not res_json:
            raise RuntimeError("DatabaseOpenSQLSession returned no response")
        _raise_query_error(res_json, "SessionOpen")
        payload = json.loads(res_json)
        return SQLSession(int(payload["session_id"]))

    def begin_epoch(self) -> SQLSession:
        session = self.open_session()
        try:
            session.query("BEGIN EPOCH TRANSACTION")
        except SQLError:
            session.close()
            raise
        return session

    def latest_commit_lsn(self) -> int:
        """Return the exact latest durable commit LSN for this database."""
        res_ptr = _lib.DatabaseLatestCommitLSN(self._handle)
        res_json = _from_c_string(res_ptr)
        if not res_json:
            raise RuntimeError("LatestCommitLSN returned no response")
        response = json.loads(res_json)
        if "error" in response:
            raise RuntimeError(f"LatestCommitLSN failed: {response['error']}")
        return int(response["lsn"])

    def __del__(self):
        self.close()
