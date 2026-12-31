package btree

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"sort"
	"sync"
	"sync/atomic"
	"testing"
)

func collectForwardKeys(t *BTree) []string {
	var keys []string
	c := t.SeekFirst()
	defer c.Close()
	for c.Valid() {
		keys = append(keys, string(c.Key()))
		c.Next()
	}
	return keys
}

func collectReverseKeys(t *BTree) []string {
	var keys []string
	c := t.SeekLast()
	defer c.Close()
	for c.Valid() {
		keys = append(keys, string(c.Key()))
		c.Prev()
	}
	return keys
}

func assertTreeMatchesMap(tb *testing.T, tree *BTree, want map[string][]byte) {
	tb.Helper()
	ctx := context.Background()
	if tree.Len() != len(want) {
		tb.Fatalf("tree.Len() = %d, want %d", tree.Len(), len(want))
	}
	expected := make([]string, 0, len(want))
	for k, v := range want {
		expected = append(expected, k)
		got, err := tree.Search(ctx, []byte(k))
		if err != nil {
			tb.Fatalf("Search(%q): %v", k, err)
		}
		if !bytes.Equal(got, v) {
			tb.Fatalf("Search(%q) = %x, want %x", k, got, v)
		}
	}
	sort.Strings(expected)
	assertOrderMatches(tb, "forward", collectForwardKeys(tree), expected)
	revWant := make([]string, len(expected))
	for i := range expected {
		revWant[i] = expected[len(expected)-1-i]
	}
	assertOrderMatches(tb, "reverse", collectReverseKeys(tree), revWant)
}

func assertOrderMatches(tb *testing.T, label string, got, want []string) {
	tb.Helper()
	if len(got) != len(want) {
		tb.Fatalf("%s len = %d, want %d", label, len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			tb.Fatalf("%s[%d] = %q, want %q", label, i, got[i], want[i])
		}
	}
}

func commitDelta(tb *testing.T, tree *BTree, puts []KVPair, deletes [][]byte) {
	tb.Helper()
	prepared, err := tree.PrepareMutations(context.Background(), puts, deletes)
	if err != nil {
		tb.Fatalf("PrepareMutations: %v", err)
	}
	if err := prepared.Commit(); err != nil {
		_ = prepared.Abort()
		tb.Fatalf("Commit: %v", err)
	}
	if err := prepared.Abort(); err != nil {
		tb.Fatalf("Abort after Commit: %v", err)
	}
}

func TestPreparedMutationUpsertAndDeleteSortedOrder(t *testing.T) {
	tree, err := New(DefaultConfig())
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	defer tree.Close()

	want := make(map[string][]byte)
	puts := make([]KVPair, 0, 450)
	for i := 0; i < 450; i++ {
		k := fmt.Sprintf("key-%04d", i)
		v := EncodeValue(uint32(i), 1, uint64(i+100))
		want[k] = v
		puts = append(puts, KVPair{Key: []byte(k), Value: v})
	}
	commitDelta(t, tree, puts, nil)
	assertTreeMatchesMap(t, tree, want)

	// Overwrite every 3rd key (including branch separator keys) with same-size
	// values, delete every 5th key plus absent keys, and insert new keys.
	var updatePuts []KVPair
	var deletes [][]byte
	for i := 0; i < 450; i++ {
		k := fmt.Sprintf("key-%04d", i)
		if i%5 == 0 {
			deletes = append(deletes, []byte(k))
			delete(want, k)
			continue
		}
		if i%3 == 0 {
			v := EncodeValue(uint32(i+1000), 2, uint64(i+2000))
			want[k] = v
			updatePuts = append(updatePuts, KVPair{Key: []byte(k), Value: v})
		}
	}
	deletes = append(deletes, []byte("absent-a"), []byte("absent-z"))
	for i := 450; i < 520; i++ {
		k := fmt.Sprintf("key-%04d", i)
		v := EncodeValue(uint32(i), 1, uint64(i))
		want[k] = v
		updatePuts = append(updatePuts, KVPair{Key: []byte(k), Value: v})
	}
	commitDelta(t, tree, updatePuts, deletes)
	assertTreeMatchesMap(t, tree, want)

	// Verify variable-length value replacement triggers compaction and splits safely.
	var varPuts []KVPair
	for i := 1; i < 60; i++ {
		k := fmt.Sprintf("key-%04d", i)
		if _, ok := want[k]; !ok {
			continue
		}
		v := bytes.Repeat([]byte{byte('a' + i%26)}, 180)
		want[k] = v
		varPuts = append(varPuts, KVPair{Key: []byte(k), Value: v})
	}
	commitDelta(t, tree, varPuts, nil)
	assertTreeMatchesMap(t, tree, want)
}

func TestPreparedMutationDeleteToEmptyAndReinsert(t *testing.T) {
	tree := newTestTree(t)
	keys, puts := makeSequentialPairs("k", 320, 1)
	commitDelta(t, tree, puts, nil)

	// Delete in middle-out order to exercise branch pruning, sibling unlinking,
	// and root collapse down to an empty root leaf.
	commitDelta(t, tree, nil, keys[100:250])
	commitDelta(t, tree, nil, keys[:100])
	commitDelta(t, tree, nil, keys[250:])
	assertTreeEmpty(t, tree, keys[0])

	// Re-insert into emptied tree and verify round-trip serialization.
	_, reputs := makeSequentialPairs("re", 40, 3)
	want := pairsToMap(reputs)
	commitDelta(t, tree, reputs, nil)
	assertTreeMatchesMap(t, tree, want)
	assertRoundTripMatches(t, tree, want)
}

func newTestTree(t *testing.T) *BTree {
	t.Helper()
	tree, err := New(DefaultConfig())
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	t.Cleanup(func() { _ = tree.Close() })
	return tree
}

func makeSequentialPairs(prefix string, count int, version uint32) ([][]byte, []KVPair) {
	keys := make([][]byte, count)
	puts := make([]KVPair, count)
	for i := 0; i < count; i++ {
		keys[i] = []byte(fmt.Sprintf("%s-%04d", prefix, i))
		puts[i] = KVPair{Key: keys[i], Value: EncodeValue(uint32(i), version, uint64(i))}
	}
	return keys, puts
}

func pairsToMap(pairs []KVPair) map[string][]byte {
	want := make(map[string][]byte, len(pairs))
	for _, p := range pairs {
		want[string(p.Key)] = p.Value
	}
	return want
}

func assertTreeEmpty(t *testing.T, tree *BTree, probeKey []byte) {
	t.Helper()
	if tree.Len() != 0 {
		t.Fatalf("Len after deleting all keys = %d, want 0", tree.Len())
	}
	if _, err := tree.Search(context.Background(), probeKey); !errors.Is(err, errKeyNotFound) {
		t.Fatalf("Search on empty tree err = %v, want errKeyNotFound", err)
	}
	if len(collectForwardKeys(tree)) != 0 || len(collectReverseKeys(tree)) != 0 {
		t.Fatal("cursors on empty tree returned keys")
	}
}

func assertRoundTripMatches(t *testing.T, tree *BTree, want map[string][]byte) {
	t.Helper()
	blob, err := tree.SerializeToBytes()
	if err != nil {
		t.Fatalf("SerializeToBytes: %v", err)
	}
	restored := newTestTree(t)
	if err := restored.DeserializeFromBytes(context.Background(), blob); err != nil {
		t.Fatalf("DeserializeFromBytes: %v", err)
	}
	assertTreeMatchesMap(t, restored, want)
}

func TestPreparedMutationAbortAndCheckpointIsolation(t *testing.T) {
	tree := newTestTree(t)
	_, seed := makeSequentialPairs("base", 200, 1)
	want := pairsToMap(seed)
	commitDelta(t, tree, seed, nil)

	beforeBlob := mustSerializeTree(t, tree)

	// Prepare a large mutation (splits + updates + deletes) without committing.
	_, puts := makeSequentialPairs("stage", 200, 9)
	deletes := [][]byte{[]byte("base-0000"), []byte("base-0050"), []byte("base-0199")}
	prepared, err := tree.PrepareMutations(context.Background(), puts, deletes)
	if err != nil {
		t.Fatalf("PrepareMutations: %v", err)
	}

	// While prepared is unpublished, SerializeToBytes (called by checkpoint during
	// CommitTx) must not deadlock and must capture ONLY the committed tree.
	if !bytes.Equal(beforeBlob, mustSerializeTree(t, tree)) {
		t.Fatal("SerializeToBytes observed unpublished prepared pages")
	}
	assertTreeMatchesMap(t, tree, want)
	assertAbortIdempotentAndClosed(t, prepared)

	if !bytes.Equal(beforeBlob, mustSerializeTree(t, tree)) {
		t.Fatal("tree changed after Abort")
	}
	assertTreeMatchesMap(t, tree, want)
}

func mustSerializeTree(t *testing.T, tree *BTree) []byte {
	t.Helper()
	blob, err := tree.SerializeToBytes()
	if err != nil {
		t.Fatalf("SerializeToBytes: %v", err)
	}
	return blob
}

func assertAbortIdempotentAndClosed(t *testing.T, prepared *PreparedMutation) {
	t.Helper()
	if err := prepared.Abort(); err != nil {
		t.Fatalf("Abort: %v", err)
	}
	if err := prepared.Abort(); err != nil {
		t.Fatalf("second Abort: %v", err)
	}
	if err := prepared.Commit(); !errors.Is(err, errPreparedClosed) {
		t.Fatalf("Commit after Abort = %v, want errPreparedClosed", err)
	}
}

func TestPreparedMutationGenerationConflict(t *testing.T) {
	tree, err := New(DefaultConfig())
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	defer tree.Close()

	p1, err := tree.PrepareMutations(context.Background(), []KVPair{{Key: []byte("k1"), Value: EncodeValue(1, 1, 0)}}, nil)
	if err != nil {
		t.Fatalf("prepare p1: %v", err)
	}
	p2, err := tree.PrepareMutations(context.Background(), []KVPair{{Key: []byte("k2"), Value: EncodeValue(2, 1, 0)}}, nil)
	if err != nil {
		t.Fatalf("prepare p2: %v", err)
	}
	if err := p1.Commit(); err != nil {
		t.Fatalf("commit p1: %v", err)
	}
	if err := p2.Commit(); !errors.Is(err, ErrGenerationChanged) {
		t.Fatalf("commit p2 = %v, want ErrGenerationChanged", err)
	}
	if err := p2.Abort(); err != nil {
		t.Fatalf("abort p2: %v", err)
	}

	assertTreeMatchesMap(t, tree, map[string][]byte{"k1": EncodeValue(1, 1, 0)})
}

func TestPreparedMutationConcurrentReadersAndWritersRace(t *testing.T) {
	tree := newTestTree(t)
	_, seed := makeSequentialPairs("k", 200, 1)
	commitDelta(t, tree, seed, nil)

	var stop atomic.Bool
	var wg sync.WaitGroup
	errCh := make(chan error, 8)
	for r := 0; r < 4; r++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			runConcurrentReader(tree, id, &stop, errCh)
		}(r)
	}

	runConcurrentWriteRounds(t, tree, 60)

	stop.Store(true)
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatal(err)
	}
}

func runConcurrentWriteRounds(t *testing.T, tree *BTree, rounds int) {
	t.Helper()
	for round := 0; round < rounds; round++ {
		puts := make([]KVPair, 12)
		for j := 0; j < 12; j++ {
			idx := (round*7 + j*13) % 350
			puts[j] = KVPair{
				Key:   []byte(fmt.Sprintf("k-%04d", idx)),
				Value: EncodeValue(uint32(idx), uint32(round+2), uint64(round)),
			}
		}
		var deletes [][]byte
		if round%3 == 0 {
			deletes = append(deletes, []byte(fmt.Sprintf("k-%04d", (round*11)%200)))
		}
		applyWriterRound(t, tree, round, puts, deletes)
	}
}

func applyWriterRound(t *testing.T, tree *BTree, round int, puts []KVPair, deletes [][]byte) {
	t.Helper()
	prepared, err := tree.PrepareMutations(context.Background(), puts, deletes)
	if err != nil {
		t.Fatalf("round %d PrepareMutations: %v", round, err)
	}
	if round%5 == 0 {
		_ = prepared.Abort()
		return
	}
	if err := prepared.Commit(); err != nil {
		t.Fatalf("round %d Commit: %v", round, err)
	}
}

func runConcurrentReader(tree *BTree, readerID int, stop *atomic.Bool, errCh chan<- error) {
	ctx := context.Background()
	for i := 0; !stop.Load(); i++ {
		key := []byte(fmt.Sprintf("k-%04d", (readerID*31+i)%350))
		if _, err := tree.Search(ctx, key); err != nil && !errors.Is(err, errKeyNotFound) {
			sendFirstErr(errCh, fmt.Errorf("reader %d Search(%q): %w", readerID, key, err))
			return
		}
		if i%16 == 0 {
			if err := verifyMonotonicCursor(tree, readerID%2 == 0); err != nil {
				sendFirstErr(errCh, err)
				return
			}
		}
		if readerID == 0 && i%25 == 0 {
			if _, err := tree.SerializeToBytes(); err != nil {
				sendFirstErr(errCh, fmt.Errorf("SerializeToBytes: %w", err))
				return
			}
		}
	}
}

func verifyMonotonicCursor(tree *BTree, forward bool) error {
	var keys []string
	if forward {
		keys = collectForwardKeys(tree)
	} else {
		keys = collectReverseKeys(tree)
	}
	for i := 1; i < len(keys); i++ {
		if forward && keys[i-1] >= keys[i] {
			return fmt.Errorf("non-monotonic forward cursor: %q >= %q", keys[i-1], keys[i])
		}
		if !forward && keys[i-1] <= keys[i] {
			return fmt.Errorf("non-monotonic reverse cursor: %q <= %q", keys[i-1], keys[i])
		}
	}
	return nil
}

func sendFirstErr(ch chan<- error, err error) {
	select {
	case ch <- err:
	default:
	}
}

func TestPreparedMutationLargeValueSplitAndRejectOversized(t *testing.T) {
	tree := newTestTree(t)

	// Reject oversized single entry cleanly without mutating the tree.
	oversized := bytes.Repeat([]byte("x"), maxEntryPayload)
	if _, err := tree.PrepareMutations(context.Background(), []KVPair{{Key: []byte("big"), Value: oversized}}, nil); !errors.Is(err, errValueTooLarge) {
		t.Fatalf("oversized PrepareMutations err = %v, want errValueTooLarge", err)
	}

	// Fill a leaf with 16 small entries, then append a large valid entry near
	// maxEntryPayload so a midpoint count split would overflow rightPage unless
	// byte-aware splitting is used.
	want := make(map[string][]byte, 20)
	puts := make([]KVPair, 0, 17)
	for i := 0; i < 16; i++ {
		k := fmt.Sprintf("a-%02d", i)
		v := EncodeValue(uint32(i), 1, 0)
		want[k] = v
		puts = append(puts, KVPair{Key: []byte(k), Value: v})
	}
	largeVal := bytes.Repeat([]byte("L"), 1800)
	want["z-large-1"] = largeVal
	want["z-large-2"] = largeVal
	puts = append(puts,
		KVPair{Key: []byte("z-large-1"), Value: largeVal},
		KVPair{Key: []byte("z-large-2"), Value: largeVal},
	)
	commitDelta(t, tree, puts, nil)
	assertTreeMatchesMap(t, tree, want)
}

func TestPreparedMutationHeight3CollapsePreservesCursors(t *testing.T) {
	tree := newTestTree(t)

	// Use 240-byte keys + 600-byte values (~854B/entry, ~4 keys/leaf, ~15
	// separators/branch) so 120 keys reliably produce a height >= 3 tree.
	keys, puts := makeLargeKeyPairs(120, 240, 600)
	want := pairsToMap(puts)
	commitDelta(t, tree, puts, nil)
	if h := treeHeight(tree); h < 3 {
		t.Fatalf("expected height >= 3 tree, got height=%d", h)
	}

	// Delete the leftmost slice (emptying leaves under left child branch), then
	// delete everything past the small surviving window to force root collapse
	// through any 0-key intermediate branch.
	commitDelta(t, tree, nil, keys[:25])
	for _, k := range keys[:25] {
		delete(want, string(k))
	}
	commitDelta(t, tree, nil, keys[28:])
	for _, k := range keys[28:] {
		delete(want, string(k))
	}

	assertTreeMatchesMap(t, tree, want)
	root := tree.pageReg.get(tree.rootID.Load())
	if root == nil || (!root.IsLeaf() && root.Header.Count == 0) {
		t.Fatalf("root left as degenerate 0-key branch: %+v", root)
	}
}

func makeLargeKeyPairs(count, keyLen, valLen int) ([][]byte, []KVPair) {
	keys := make([][]byte, count)
	puts := make([]KVPair, count)
	padKey := bytes.Repeat([]byte("k"), keyLen-8)
	val := bytes.Repeat([]byte("v"), valLen)
	for i := 0; i < count; i++ {
		k := append([]byte(fmt.Sprintf("%08d", i)), padKey...)
		keys[i] = k
		puts[i] = KVPair{Key: k, Value: val}
	}
	return keys, puts
}

func treeHeight(tree *BTree) int {
	h := 0
	page := tree.pageReg.get(tree.rootID.Load())
	for page != nil {
		h++
		if page.IsLeaf() {
			break
		}
		page = tree.pageReg.get(page.Header.FirstChild)
	}
	return h
}

func TestPreparedMutationFragmentedRootReclaimsSpaceOnEmpty(t *testing.T) {
	tree := newTestTree(t)

	// Repeatedly insert and delete in a single root leaf to fragment Upper.
	val := bytes.Repeat([]byte("f"), 500)
	for i := 0; i < 12; i++ {
		k := []byte(fmt.Sprintf("frag-%03d", i))
		commitDelta(t, tree, []KVPair{{Key: k, Value: val}}, nil)
		commitDelta(t, tree, nil, [][]byte{k})
	}
	assertTreeEmpty(t, tree, []byte("frag-000"))

	// Inserting a large entry into the emptied root must succeed on the single
	// root leaf without triggering a degenerate 0-key leaf split.
	bigVal := bytes.Repeat([]byte("b"), 1500)
	commitDelta(t, tree, []KVPair{{Key: []byte("after-empty"), Value: bigVal}}, nil)
	assertTreeMatchesMap(t, tree, map[string][]byte{"after-empty": bigVal})

	root := tree.pageReg.get(tree.rootID.Load())
	if root == nil || !root.IsLeaf() || root.Header.Count != 1 {
		t.Fatalf("expected single leaf root with count=1, got %+v", root)
	}
}

func TestPreparedMutationConcurrentCommitAbortRace(t *testing.T) {
	tree := newTestTree(t)
	for i := 0; i < 20; i++ {
		key := []byte(fmt.Sprintf("race-%02d", i))
		prepared, err := tree.PrepareMutations(context.Background(), []KVPair{{Key: key, Value: EncodeValue(uint32(i), 1, 0)}}, nil)
		if err != nil {
			t.Fatalf("PrepareMutations: %v", err)
		}
		var wg sync.WaitGroup
		wg.Add(2)
		go func() {
			defer wg.Done()
			_ = prepared.Commit()
		}()
		go func() {
			defer wg.Done()
			_ = prepared.Abort()
		}()
		wg.Wait()
	}
}

func TestPreparedMutationAdjacentOverwriteIsolation(t *testing.T) {
	tree, err := New(DefaultConfig())
	if err != nil {
		t.Fatal(err)
	}
	defer tree.Close()
	const count = 800
	before := make(map[string][]byte, count)
	after := make(map[string][]byte, count)
	var initial, changes []KVPair
	for i := range count {
		key := fmt.Sprintf("row-%04d", i)
		before[key] = EncodeValue(uint32(i), 1, uint64(i+1))
		initial = append(initial, KVPair{Key: []byte(key), Value: before[key]})
		after[key] = EncodeValue(uint32(i), 2, uint64(i+1))
		changes = append(changes, KVPair{Key: []byte(key), Value: after[key]})
		if i == 30 {
			// Break the run with an insert, then overwrite the previous key.
			after[key+"a"] = []byte("extra")
			changes = append(changes, KVPair{Key: []byte(key + "a"), Value: after[key+"a"]})
			after[key] = []byte("replacement")
			changes = append(changes, KVPair{Key: []byte(key), Value: after[key]})
		}
	}
	commitDelta(t, tree, initial, nil)
	prepared, err := tree.PrepareMutations(context.Background(), changes, nil)
	if err != nil {
		t.Fatal(err)
	}
	assertTreeMatchesMap(t, tree, before)
	if err := prepared.Abort(); err != nil {
		t.Fatal(err)
	}
	assertTreeMatchesMap(t, tree, before)
	commitDelta(t, tree, changes, nil)
	assertTreeMatchesMap(t, tree, after)
}

func TestOrdinalInsertsScratch(t *testing.T) {
	tree := newTestTree(t)
	const n = 4097
	want := make(map[string][]byte, n)
	at := func(i int) (string, uint32) {
		return fmt.Sprintf("ordinal-%07d", i), uint32(13 + i*7)
	}
	for i := range n {
		id, ord := at(i)
		want[id] = EncodeValue(ord, 0, 0)
	}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	if _, err := tree.PrepareOrdinalInserts(ctx, n, func(i int) (string, uint32) {
		if i == 1024 {
			cancel()
		}
		return at(i)
	}); !errors.Is(err, context.Canceled) || tree.Len() != 0 {
		t.Fatalf("cancel: %v, len %d", err, tree.Len())
	}
	d, err := tree.PrepareOrdinalInserts(t.Context(), n, at)
	if err != nil {
		t.Fatal(err)
	}
	if tree.Len() != 0 {
		t.Fatal("published before commit")
	}
	if err = d.Commit(); err != nil {
		t.Fatal(err)
	}
	assertTreeMatchesMap(t, tree, want)
}
