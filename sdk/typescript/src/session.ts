import { _lib, _from_c_string } from './core';

export type QueryParams = Record<string, unknown>;
export type BatchRow = { id: string } & Record<string, unknown>;
export type EdgeProperties = Record<string, unknown> | string | null;

export interface SQLResult {
    total: number;
    took: number;
    columns?: string[];
    column_types?: number[];
    results: {
        id: string;
        metadata?: Record<string, unknown>;
        version: number;
        score: number;
        vector?: number[];
        ordinal?: number;
    }[] | null;
}

export class SQLError extends Error {
    constructor(message: string, readonly code?: string, readonly sqlState?: string) {
        super(message);
        this.name = 'SQLError';
    }
}

// Each returned char* belongs to the caller, even on errors. Parse once
// and inspect the envelope independently of JSON field order.
export function sqlResponse<T>(ptr: unknown, operation: string): T {
    const text = _from_c_string(ptr);
    if (!text) throw new Error(operation + ' returned no response');
    const result = JSON.parse(text);
    if (result?.error) {
        const details = result.error_details;
        throw new SQLError(operation + ' failed: ' + result.error, details?.code, details?.sqlstate);
    }
    return result;
}

function checkStatus(ptr: unknown, operation: string): void {
    if (ptr) sqlResponse(ptr, operation);
}

export function cString(value: string): string {
    if (typeof value !== 'string' || value.includes('\0')) throw new TypeError('Expected a NUL-free string');
    return value;
}

// Ordinary JSON.stringify silently turns infinities into SQL NULL and
// drops undefined columns. Reject these before staging any batch rows.
function batchJSON(value: unknown): string {
    return JSON.stringify(value, (_, cell) => {
        if (typeof cell === 'number' && !Number.isFinite(cell)) throw new TypeError('Expected finite batch numbers');
        if (cell === undefined) throw new TypeError('Use null for SQL NULL or omit the field');
        return cell;
    });
}

function pack(values?: readonly string[]) {
    const packed = values?.length ? Buffer.from(values.join('\0') + '\0') : null;
    return { data: null, count: values?.length ?? 0, packed, bytes: packed?.length ?? 0 };
}

export class SQLSession {
    private closed = false;

    /** @internal Use LibraVDB.openSQLSession(). */
    constructor(private readonly id: number, private readonly ownerClosed: () => boolean) {}

    private get handle(): number {
        if (this.closed || this.ownerClosed()) throw new Error('SQL session is closed');
        return this.id;
    }

    query(sql: string, params?: QueryParams): SQLResult {
        return sqlResponse(_lib.DatabaseSessionQuery(this.handle, cString(sql),
            params ? JSON.stringify(params) : ''), 'Session query');
    }

    queryWithParams(sql: string, params: QueryParams): SQLResult {
        return this.query(sql, params);
    }

    /** Prepare a statement for this active transaction only. */
    prepare(sql: string): PreparedStatement {
        const session = this.handle;
        const { statement_id } = sqlResponse<{ statement_id: number }>(
            _lib.DatabaseSessionPrepare(session, cString(sql)), 'Session prepare');
        return new PreparedStatement(statement_id, () => this.closed || this.ownerClosed(), session);
    }

    begin(): void { this.query('BEGIN EPOCH TRANSACTION'); }
    commit(): void { this.query('COMMIT'); }
    rollback(): void { this.query('ROLLBACK'); }

    upsertRows(table: string, rows: readonly BatchRow[]): void {
        checkStatus(_lib.DatabaseSessionUpsertRows(this.handle, cString(table), batchJSON(rows)), 'Upsert rows');
    }

    addOutgoingEdges(sourceTable: string, source: string, kind: string,
                     targetTable: string, targets: readonly string[]): void {
        for (const value of [sourceTable, source, kind, targetTable]) cString(value);
        for (const target of targets) cString(target);
        const payload = { source_table: sourceTable, source, kind, target_table: targetTable, targets };
        checkStatus(_lib.DatabaseSessionAddOutgoingEdges(this.handle, JSON.stringify(payload)), 'Add outgoing edges');
    }

    addGraphEdges(sourceTables: readonly string[], sources: readonly string[], kinds: readonly string[],
                  targetTables: readonly string[], targets: readonly string[], properties?: readonly EdgeProperties[]): void {
        const columns = [sourceTables, sources, kinds, targetTables, targets];
        for (const column of columns) {
            if (!Array.isArray(column) || column.length !== sources.length) throw new RangeError('Edge column length mismatch');
            for (const cell of column) cString(cell);
        }
        if (properties !== undefined && (!Array.isArray(properties) || properties.length !== sources.length)) {
            throw new RangeError('Edge properties length mismatch');
        }
        const props = properties?.map(value => {
            if (value === null) return '';
            if (typeof value === 'string' && value.length) return cString(value);
            if (typeof value !== 'object' || Array.isArray(value)) throw new TypeError('Expected edge properties object');
            return batchJSON(value);
        });
        checkStatus(_lib.DatabaseSessionAddGraphEdges(this.handle, ...columns.map(pack), pack(props)), 'Add graph edges');
    }

    /** Closing an active native session rolls back its epoch. */
    close(): void {
        if (this.closed || this.ownerClosed()) return;
        this.closed = true;
        checkStatus(_lib.DatabaseCloseSQLSession(this.id), 'Close SQL session');
    }
}

export class PreparedStatement {
    private closed = false;

    /** @internal Use LibraVDB.prepare() or SQLSession.prepare(). */
    constructor(private readonly id: number, private readonly ownerClosed: () => boolean,
                private readonly session?: number) {}

    execute(params: QueryParams = {}): SQLResult {
        if (this.closed || this.ownerClosed()) throw new Error('Prepared statement is closed');
        const json = JSON.stringify(params);
        return sqlResponse(this.session === undefined
            ? _lib.DatabaseExecutePrepared(this.id, json)
            : _lib.DatabaseSessionExecutePrepared(this.session, this.id, json), 'Execute prepared');
    }

    finalize(): void {
        if (this.closed || this.ownerClosed()) return;
        if (this.session === undefined) checkStatus(_lib.DatabaseFinalize(this.id), 'Finalize');
        else _lib.DatabaseSessionFinalize(this.session, this.id);
        this.closed = true;
    }
}

/** Pull one SQL batch at a time. Breaking a for-await loop closes the handle. */
export class SQLCursor implements AsyncIterable<SQLResult> {
    private closed = false;
    private fetching = false;
    private readonly abort = () => this.cancel();

    /** @internal Use LibraVDB.cursor(). */
    constructor(private readonly id: number, private readonly signal?: AbortSignal) {
        signal?.addEventListener('abort', this.abort, { once: true });
    }

    async fetch(): Promise<SQLResult | null> {
        if (this.closed) return null;
        if (this.fetching) throw new Error('Cursor fetch already in progress');
        this.fetching = true;
        try {
            this.signal?.throwIfAborted();
            const ptr = await new Promise<unknown>((resolve, reject) => {
                _lib.DatabaseCursorNext.async(this.id, (err: Error | null, value: unknown) =>
                    err ? reject(err) : resolve(value));
            });
            const page = sqlResponse<SQLResult>(ptr, 'Cursor fetch');
            this.signal?.throwIfAborted();
            if (page.results?.length) return page;
            this.close();
            return null;
        } catch (err) {
            this.close();
            this.signal?.throwIfAborted();
            throw err;
        } finally {
            this.fetching = false;
        }
    }

    async *[Symbol.asyncIterator](): AsyncGenerator<SQLResult> {
        try {
            for (;;) {
                const page = await this.fetch();
                if (!page) return;
                yield page;
            }
        } finally {
            this.close();
        }
    }

    cancel(): void {
        if (!this.closed) _lib.DatabaseCancelCursor(this.id);
    }

    close(): void {
        if (this.closed) return;
        this.closed = true;
        this.signal?.removeEventListener('abort', this.abort);
        _lib.DatabaseCloseCursor(this.id);
    }
}
