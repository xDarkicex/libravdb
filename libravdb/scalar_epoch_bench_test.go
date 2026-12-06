package libravdb

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

const (
	relayPostingsSchema = `CREATE TABLE search_postings (
		id TEXT PRIMARY KEY,
		workspace_id TEXT NOT NULL,
		index_key TEXT NOT NULL,
		slot INT NOT NULL,
		seq INT NOT NULL,
		message_id TEXT NOT NULL,
		subject_tf INT NOT NULL,
		body_tf INT NOT NULL
	)`
	relayDocsSchema = `CREATE TABLE search_docs (
		id TEXT PRIMARY KEY,
		workspace_id TEXT NOT NULL,
		seq INT NOT NULL,
		thread_id TEXT NOT NULL,
		sender_agent_id TEXT NOT NULL,
		kind TEXT NOT NULL,
		created_at INT NOT NULL,
		recipients_json TEXT NOT NULL,
		deliveries_json TEXT NOT NULL,
		task_refs_json TEXT NOT NULL,
		edges_json TEXT NOT NULL,
		claim_id TEXT NOT NULL,
		subject_tokens INT NOT NULL,
		body_tokens INT NOT NULL
	)`
)

type relayPostingSpec struct {
	key       string
	subjectTF int
	bodyTF    int
}

func relaySendPostingSpecs(seq int) []relayPostingSpec {
	msgID := fmt.Sprintf("msg_0196f8c0000070008000%012d", seq)
	thrID := fmt.Sprintf("thr_0196f8c0000070008000%012d", seq)
	return []relayPostingSpec{
		{key: "all"},
		{key: "sender:agt_0196f8c0000070008000000000000001"},
		{key: "thread:" + thrID},
		{key: "kind:message"},
		{key: "recip:agt_0196f8c0000070008000000000000002"},
		{key: "edge_out:PART_OF"},
		{key: "edge_out_tgt:PART_OF:" + thrID},
		{key: "edge_out_any:" + thrID},
		{key: "tok:bench", subjectTF: 1},
		{key: fmt.Sprintf("tok:%d", seq), subjectTF: 1},
		{key: "tok:benchmark", bodyTF: 1},
		{key: "tok:direct", bodyTF: 1},
		{key: "tok:durable", bodyTF: 1},
		{key: "tok:payload", bodyTF: 1},
		{key: "tok:send", bodyTF: 1},
		{key: "in_edge:" + thrID + ":PART_OF"},
		{key: "in_edge_any:" + thrID},
		{key: "in_edge_src:" + thrID + ":PART_OF:" + msgID},
		{key: "in_edge_src_any:" + thrID + ":" + msgID},
	}
}

func openScalarEpochBenchDB(b *testing.B, seedPostings int) (*Database, string) {
	b.Helper()
	ctx := context.Background()
	dbPath := filepath.Join(b.TempDir(), "scalar_epoch.libravdb")
	db, err := Open(WithStoragePath(dbPath))
	if err != nil {
		b.Fatalf("Open: %v", err)
	}
	b.Cleanup(func() {
		if err := db.Close(); err != nil {
			b.Errorf("Close: %v", err)
		}
	})
	if _, err := db.Query(ctx, relayPostingsSchema); err != nil {
		b.Fatalf("create search_postings: %v", err)
	}
	if _, err := db.Query(ctx, relayDocsSchema); err != nil {
		b.Fatalf("create search_docs: %v", err)
	}
	col, err := db.GetCollection("search_postings")
	if err != nil {
		b.Fatalf("GetCollection: %v", err)
	}
	if col.config.IndexType != BTree {
		b.Fatalf("search_postings IndexType = %v, want BTree", col.config.IndexType)
	}
	seedScalarPostings(b, ctx, db, seedPostings)
	seedScalarDocs(b, ctx, db, (seedPostings+18)/19)
	return db, dbPath
}

func seedScalarPostings(b *testing.B, ctx context.Context, db *Database, seedPostings int) {
	b.Helper()
	const chunk = 500
	for start := 0; start < seedPostings; start += chunk {
		end := min(start+chunk, seedPostings)
		tx, err := db.BeginTx(ctx)
		if err != nil {
			b.Fatalf("seed BeginTx: %v", err)
		}
		for i := start; i < end; i++ {
			id, meta := postingRecord(i, i/19, fmt.Sprintf("tok:seed_%03d", i%19), i/19, 0, 1)
			if err := tx.Insert(ctx, "search_postings", id, nil, meta); err != nil {
				b.Fatalf("seed Insert(%d): %v", i, err)
			}
		}
		if err := tx.Commit(ctx); err != nil {
			b.Fatalf("seed Commit(%d..%d): %v", start, end, err)
		}
	}
}

func seedScalarDocs(b *testing.B, ctx context.Context, db *Database, seedDocs int) {
	b.Helper()
	if seedDocs <= 0 {
		return
	}
	tx, err := db.BeginTx(ctx)
	if err != nil {
		b.Fatalf("seed docs BeginTx: %v", err)
	}
	for i := 0; i < seedDocs; i++ {
		id, meta := docRecord(i)
		if err := tx.Insert(ctx, "search_docs", id, nil, meta); err != nil {
			b.Fatalf("seed doc Insert(%d): %v", i, err)
		}
	}
	if err := tx.Commit(ctx); err != nil {
		b.Fatalf("seed docs Commit: %v", err)
	}
}

func postingRecord(seq, slot int, indexKey string, msgNum, stf, btf int) (string, map[string]interface{}) {
	const ws = "ws_bench_send"
	id := ws + "|" + indexKey + "|" + strconv.Itoa(slot)
	msgID := fmt.Sprintf("msg_0196f8c0000070008000%012d", msgNum)
	return id, map[string]interface{}{
		"workspace_id": ws,
		"index_key":    indexKey,
		"slot":         int64(slot),
		"seq":          int64(seq),
		"message_id":   msgID,
		"subject_tf":   stf,
		"body_tf":      btf,
	}
}

func docRecord(seq int) (string, map[string]interface{}) {
	msgID := fmt.Sprintf("msg_0196f8c0000070008000%012d", seq)
	thrID := fmt.Sprintf("thr_0196f8c0000070008000%012d", seq)
	return msgID, map[string]interface{}{
		"workspace_id":    "ws_bench_send",
		"seq":             int64(seq),
		"thread_id":       thrID,
		"sender_agent_id": "agt_0196f8c0000070008000000000000001",
		"kind":            "message",
		"created_at":      int64(1765000000000000000 + seq),
		"recipients_json": `["agt_0196f8c0000070008000000000000002"]`,
		"deliveries_json": fmt.Sprintf(`[{"recipient_agent_id":"agt_0196f8c0000070008000000000000002","delivery_id":"dlv_%012d"}]`, seq),
		"task_refs_json":  `[]`,
		"edges_json":      fmt.Sprintf(`[{"type":"PART_OF","source_id":"%s","target_id":"%s"}]`, msgID, thrID),
		"claim_id":        "",
		"subject_tokens":  2,
		"body_tokens":     5,
	}
}

func buildPostingBatchSQL(seq int, specs []relayPostingSpec) (string, QueryParams) {
	var sb strings.Builder
	sb.WriteString(`INSERT INTO search_postings (id, workspace_id, index_key, slot, seq, message_id, subject_tf, body_tf) VALUES `)
	params := make(QueryParams, len(specs)*8)
	msgID := fmt.Sprintf("msg_0196f8c0000070008000%012d", seq)
	for i, sp := range specs {
		if i > 0 {
			sb.WriteByte(',')
		}
		sfx := strconv.Itoa(i)
		sb.WriteString(`($id` + sfx + `,$ws` + sfx + `,$k` + sfx + `,$sl` + sfx + `,$sq` + sfx + `,$m` + sfx + `,$st` + sfx + `,$bt` + sfx + `)`)
		params["id"+sfx] = "ws_bench_send|" + sp.key + "|" + strconv.Itoa(seq)
		params["ws"+sfx] = "ws_bench_send"
		params["k"+sfx] = sp.key
		params["sl"+sfx] = int64(seq)
		params["sq"+sfx] = int64(seq)
		params["m"+sfx] = msgID
		params["st"+sfx] = sp.subjectTF
		params["bt"+sfx] = sp.bodyTF
	}
	return sb.String(), params
}

func execRelayDocSQL(sess *SQLSession, seq int) error {
	id, meta := docRecord(seq)
	return sess.ExecWithParams(
		`INSERT INTO search_docs (
			id, workspace_id, seq, thread_id, sender_agent_id, kind, created_at,
			recipients_json, deliveries_json, task_refs_json, edges_json, claim_id,
			subject_tokens, body_tokens
		) VALUES (
			$id, $ws, $seq, $tid, $sender, $kind, $ts,
			$recips, $dels, $tasks, $edges, $cid, $stoks, $btoks
		)`,
		QueryParams{
			"id":     id,
			"ws":     meta["workspace_id"],
			"seq":    meta["seq"],
			"tid":    meta["thread_id"],
			"sender": meta["sender_agent_id"],
			"kind":   meta["kind"],
			"ts":     meta["created_at"],
			"recips": meta["recipients_json"],
			"dels":   meta["deliveries_json"],
			"tasks":  meta["task_refs_json"],
			"edges":  meta["edges_json"],
			"cid":    meta["claim_id"],
			"stoks":  meta["subject_tokens"],
			"btoks":  meta["body_tokens"],
		},
	)
}

func fileSizeOrZero(path string) int64 {
	st, err := os.Stat(path)
	if err != nil {
		return 0
	}
	return st.Size()
}

func runSQLScalarEpochBench(b *testing.B, seedPostings int, batch19 bool) {
	ctx := context.Background()
	db, dbPath := openScalarEpochBenchDB(b, seedPostings)
	sess, err := db.NewSQLSession(ctx)
	if err != nil {
		b.Fatalf("NewSQLSession: %v", err)
	}
	defer sess.Close()

	baseSeq := seedPostings + 1000
	beforeBytes := fileSizeOrZero(dbPath)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		seq := baseSeq + i
		if err := sess.Exec("BEGIN EPOCH TRANSACTION"); err != nil {
			b.Fatalf("BEGIN: %v", err)
		}
		specs := relaySendPostingSpecs(seq)
		if !batch19 {
			specs = specs[:1]
		}
		q, params := buildPostingBatchSQL(seq, specs)
		if err := sess.ExecWithParams(q, params); err != nil {
			b.Fatalf("INSERT postings: %v", err)
		}
		if batch19 {
			if err := execRelayDocSQL(sess, seq); err != nil {
				b.Fatalf("INSERT doc: %v", err)
			}
		}
		if err := sess.Exec("COMMIT"); err != nil {
			b.Fatalf("COMMIT: %v", err)
		}
	}
	b.StopTimer()
	afterBytes := fileSizeOrZero(dbPath)
	b.ReportMetric(float64(afterBytes-beforeBytes)/float64(b.N), "disk-B/op")
}

func runNativeScalarEpochBench(b *testing.B, seedPostings int, batch19 bool) {
	ctx := context.Background()
	db, dbPath := openScalarEpochBenchDB(b, seedPostings)
	baseSeq := seedPostings + 1000
	beforeBytes := fileSizeOrZero(dbPath)

	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		seq := baseSeq + i
		tx, err := db.BeginTx(ctx)
		if err != nil {
			b.Fatalf("BeginTx: %v", err)
		}
		specs := relaySendPostingSpecs(seq)
		if !batch19 {
			specs = specs[:1]
		}
		for _, sp := range specs {
			id, meta := postingRecord(seq, seq, sp.key, seq, sp.subjectTF, sp.bodyTF)
			if err := tx.Insert(ctx, "search_postings", id, nil, meta); err != nil {
				b.Fatalf("tx.Insert posting: %v", err)
			}
		}
		if batch19 {
			id, meta := docRecord(seq)
			if err := tx.Insert(ctx, "search_docs", id, nil, meta); err != nil {
				b.Fatalf("tx.Insert doc: %v", err)
			}
		}
		if err := tx.Commit(ctx); err != nil {
			b.Fatalf("tx.Commit: %v", err)
		}
	}
	b.StopTimer()
	afterBytes := fileSizeOrZero(dbPath)
	b.ReportMetric(float64(afterBytes-beforeBytes)/float64(b.N), "disk-B/op")
}

func BenchmarkScalarEpochCommit(b *testing.B) {
	seeds := []int{0, 1000, 10000}
	for _, seed := range seeds {
		b.Run(fmt.Sprintf("SQL_SingleRow/seed=%d", seed), func(b *testing.B) {
			runSQLScalarEpochBench(b, seed, false)
		})
		b.Run(fmt.Sprintf("SQL_RelayBatch19/seed=%d", seed), func(b *testing.B) {
			runSQLScalarEpochBench(b, seed, true)
		})
		b.Run(fmt.Sprintf("Native_SingleRow/seed=%d", seed), func(b *testing.B) {
			runNativeScalarEpochBench(b, seed, false)
		})
		b.Run(fmt.Sprintf("Native_RelayBatch19/seed=%d", seed), func(b *testing.B) {
			runNativeScalarEpochBench(b, seed, true)
		})
	}
}
