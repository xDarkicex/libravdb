package singlefile

import (
	"fmt"
	"math"
	"strings"

	"github.com/xDarkicex/libravdb/internal/util"
)

// Compact references survive physical compaction independently of record history.
func encodeChanges(state *persistedState, enc *util.BinaryEncoder) error {
	return encodeChangesTo(state, enc, nil)
}
func encodeChangesTo(state *persistedState, enc *util.BinaryEncoder, out *snapshotImage) error {
	if len(state.ChangeCommits) > math.MaxUint32 {
		return fmt.Errorf("too many change transactions")
	}
	enc.WriteUint64(state.ChangeStartLSN)
	enc.WriteUint32(uint32(len(state.ChangeCommits)))
	for _, commit := range state.ChangeCommits {
		if err := encodeChangeCommitTo(commit, state.ChangeRows, enc, out); err != nil {
			return err
		}
	}
	return nil
}

func encodeChangeCommit(commit changeCommit, slab changeColumns, enc *util.BinaryEncoder) error {
	return encodeChangeCommitTo(commit, slab, enc, nil)
}
func encodeChangeCommitTo(commit changeCommit, slab changeColumns, enc *util.BinaryEncoder, out *snapshotImage) error {
	slabLen := uint64(slab.count())
	if commit.RowStart > slabLen || uint64(commit.RowCount) > slabLen-commit.RowStart {
		return fmt.Errorf("invalid change row bounds")
	}
	enc.WriteUint64(commit.LSN)
	enc.WriteBytes(commit.Nonce[:])
	enc.WriteUint32(commit.RowCount)
	if err := out.flush(enc); err != nil {
		return err
	}
	if out == nil && slab.frozen.copyRows(enc, commit.RowStart, commit.RowCount) {
		return nil
	}
	base := uint64(slab.prefixCount() + len(slab.Operations))
	for i := uint32(0); i < commit.RowCount; i++ {
		pos := commit.RowStart + uint64(i)
		if pos >= base && slab.blocks[(pos-base)/changeBlockRows].run != nil {
			block := slab.blocks[(pos-base)/changeBlockRows]
			block.run.encode(enc, block.start+int((pos-base)%changeBlockRows))
		} else {
			encodeChangeReference(enc, slab.at(pos))
		}
		if err := out.flush(enc); err != nil {
			return err
		}
	}
	return nil
}

func decodeChanges(state *persistedState, dec *util.BinaryDecoder) error {
	start, err := dec.ReadUint64()
	if err != nil {
		return err
	}
	count, err := dec.ReadUint32()
	if err != nil {
		return err
	}
	if uint64(count) > uint64(len(dec.Data)-dec.Off)/32 {
		return fmt.Errorf("invalid change transaction count")
	}
	state.ChangeStartLSN = start
	state.ChangeFeedVersion = 1
	if count == 0 {
		return nil
	}
	startOff := dec.Off
	totalRows, idArena, err := scanChangeFeed(dec, start, count)
	if err != nil {
		return err
	}
	dec.Off = startOff
	return populateChangeFeed(state, dec, start, count, totalRows, idArena)
}

func scanChangeFeed(dec *util.BinaryDecoder, prevLSN uint64, count uint32) (int, string, error) {
	var idArena strings.Builder
	if remaining := len(dec.Data) - dec.Off; remaining > 0 {
		idArena.Grow(min(remaining/4, 64*1024))
	}
	var totalRows uint64
	for i := uint32(0); i < count; i++ {
		nextLSN, rows, err := scanChangeCommit(dec, prevLSN, totalRows, &idArena)
		if err != nil {
			return 0, "", err
		}
		prevLSN = nextLSN
		totalRows += uint64(rows)
	}
	if idArena.Len() == 0 {
		return int(totalRows), "", nil
	}
	return int(totalRows), idArena.String(), nil
}

func scanChangeCommit(dec *util.BinaryDecoder, prevLSN, totalRows uint64, idArena *strings.Builder) (uint64, uint32, error) {
	lsn, err := dec.ReadUint64()
	if err != nil {
		return 0, 0, err
	}
	if lsn <= prevLSN {
		return 0, 0, fmt.Errorf("unordered change transaction")
	}
	if err := readChangeNonce(dec, nil); err != nil {
		return 0, 0, err
	}
	rowCount, err := readChangeRowCount(dec, totalRows)
	if err != nil {
		return 0, 0, err
	}
	for i := uint32(0); i < rowCount; i++ {
		if err := scanChangeReference(dec, idArena); err != nil {
			return 0, 0, err
		}
	}
	return lsn, rowCount, nil
}

func readChangeRowCount(dec *util.BinaryDecoder, totalRows uint64) (uint32, error) {
	rowCount, err := dec.ReadUint32()
	if err != nil {
		return 0, err
	}
	if uint64(rowCount) > uint64(len(dec.Data)-dec.Off)/18 {
		return 0, fmt.Errorf("invalid mutation count")
	}
	if totalRows > uint64(math.MaxInt)-uint64(rowCount) {
		return 0, fmt.Errorf("too many change mutations")
	}
	return rowCount, nil
}

func scanChangeReference(dec *util.BinaryDecoder, idArena *strings.Builder) error {
	if _, err := dec.ReadUint64(); err != nil {
		return err
	}
	code, err := dec.ReadByte()
	if err != nil {
		return err
	}
	if int(code) >= len(changeOperations) {
		return fmt.Errorf("invalid change operation")
	}
	if _, err := readBytesView(dec); err != nil {
		return err
	}
	rawID, err := readBytesView(dec)
	if err != nil {
		return err
	}
	if idArena != nil && len(rawID) > 0 {
		// strings.Builder.Write always returns a nil error.
		_, _ = idArena.Write(rawID)
	}
	return skipChangeScalars(dec)
}

func skipChangeScalars(dec *util.BinaryDecoder) error {
	flags, err := dec.ReadByte()
	if err != nil {
		return err
	}
	if flags&^byte(7) != 0 {
		return fmt.Errorf("invalid change flags")
	}
	skip := 0
	if flags&1 != 0 {
		skip += 8
	}
	if flags&2 != 0 {
		skip += 8
	}
	if flags&4 != 0 {
		skip++
	}
	if skip > len(dec.Data)-dec.Off {
		return fmt.Errorf("unexpected end of data")
	}
	dec.Off += skip
	return nil
}

func populateChangeFeed(state *persistedState, dec *util.BinaryDecoder, start uint64, count uint32, totalRows int, idArena string) error {
	state.ChangeCommits = make([]changeCommit, 0, count)
	var intern map[string]string
	if totalRows > 0 {
		state.ChangeRows = allocateChangeColumns(totalRows)
		intern = buildCollectionIntern(state.Collections)
	}
	idOff := 0
	for i := uint32(0); i < count; i++ {
		commit, nextIDOff, err := decodeChangeCommitInto(dec, &state.ChangeRows, intern, idArena, idOff)
		if err != nil {
			return err
		}
		commit.BeforeLSN = start
		state.ChangeCommits = append(state.ChangeCommits, commit)
		start = commit.LSN
		idOff = nextIDOff
	}
	return nil
}

func decodeChangeCommitInto(dec *util.BinaryDecoder, rows *changeColumns, intern map[string]string, idArena string, idOff int) (changeCommit, int, error) {
	var commit changeCommit
	var err error
	commit.LSN, err = dec.ReadUint64()
	if err != nil {
		return commit, idOff, err
	}
	if err := readChangeNonce(dec, &commit.Nonce); err != nil {
		return commit, idOff, err
	}
	rowCount, err := dec.ReadUint32()
	if err != nil {
		return commit, idOff, err
	}
	commit.RowStart = uint64(rows.count())
	commit.RowCount = rowCount
	for i := uint32(0); i < rowCount; i++ {
		var m changeMutation
		m, idOff, err = decodeChangeReferenceInto(dec, intern, idArena, idOff)
		if err != nil {
			return commit, idOff, err
		}
		rows.append(m)
	}
	return commit, idOff, nil
}

func decodeChangeReferenceInto(dec *util.BinaryDecoder, intern map[string]string, idArena string, idOff int) (changeMutation, int, error) {
	var m changeMutation
	var err error
	m.LSN, err = dec.ReadUint64()
	if err != nil {
		return m, idOff, err
	}
	code, err := dec.ReadByte()
	if err != nil {
		return m, idOff, err
	}
	if int(code) >= len(changeOperations) {
		return m, idOff, fmt.Errorf("invalid change operation")
	}
	m.Operation = changeOperations[code]
	rawColl, err := readBytesView(dec)
	if err != nil {
		return m, idOff, err
	}
	m.Collection = internBytes(rawColl, intern)
	rawID, err := readBytesView(dec)
	if err != nil {
		return m, idOff, err
	}
	if len(rawID) > 0 {
		if idOff+len(rawID) > len(idArena) {
			return m, idOff, fmt.Errorf("unexpected end of data")
		}
		m.ID = idArena[idOff : idOff+len(rawID)]
		idOff += len(rawID)
	}
	err = decodeChangeScalars(dec, &m)
	return m, idOff, err
}

func readChangeNonce(dec *util.BinaryDecoder, dst *[16]byte) error {
	raw, err := readBytesView(dec)
	if err != nil {
		return err
	}
	if len(raw) != 16 {
		return fmt.Errorf("invalid change nonce")
	}
	if dst != nil {
		copy(dst[:], raw)
	}
	return nil
}

func readBytesView(dec *util.BinaryDecoder) ([]byte, error) {
	size, err := dec.ReadUint32()
	if err != nil {
		return nil, err
	}
	if size > util.MaxStringLen {
		return nil, fmt.Errorf("string/bytes size %d exceeds limit %d", size, util.MaxStringLen)
	}
	if int(size) > len(dec.Data)-dec.Off {
		return nil, fmt.Errorf("unexpected end of data")
	}
	value := dec.Data[dec.Off : dec.Off+int(size)]
	dec.Off += int(size)
	return value, nil
}

func readOwnedString(dec *util.BinaryDecoder) (string, error) {
	raw, err := readBytesView(dec)
	if err != nil {
		return "", err
	}
	if len(raw) == 0 {
		return "", nil
	}
	return string(raw), nil
}

func buildCollectionIntern(collections map[string]*persistedCollection) map[string]string {
	intern := make(map[string]string, len(collections))
	for name := range collections {
		intern[name] = name
	}
	return intern
}

func internBytes(raw []byte, intern map[string]string) string {
	if len(raw) == 0 {
		return ""
	}
	if s, ok := intern[string(raw)]; ok {
		return s
	}
	s := string(raw)
	if intern != nil {
		intern[s] = s
	}
	return s
}

var changeOperations = [...]string{"record_put", "record_delete", "edge_add", "edge_remove", "node_drop", "vertex_label", "collection_create", "collection_delete", "collection_config", "collection_stats", "edge_kind"}

func encodeChangeReference(enc *util.BinaryEncoder, m changeMutation) {
	enc.WriteUint64(m.LSN)
	enc.AppendByte(changeOperationCode(m.Operation))
	enc.WriteString(m.Collection)
	enc.WriteString(m.ID)
	var flags byte
	if m.Source != 0 {
		flags |= 1
	}
	if m.Target != 0 {
		flags |= 2
	}
	if m.Kind != 0 {
		flags |= 4
	}
	enc.AppendByte(flags)
	if flags&1 != 0 {
		enc.WriteUint64(m.Source)
	}
	if flags&2 != 0 {
		enc.WriteUint64(m.Target)
	}
	if flags&4 != 0 {
		enc.AppendByte(m.Kind)
	}
}
func changeOperationCode(operation string) byte {
	for i, name := range changeOperations {
		if operation == name {
			return byte(i)
		}
	}
	return 255
}
func decodeChangeScalars(dec *util.BinaryDecoder, m *changeMutation) error {
	flags, err := dec.ReadByte()
	if err != nil {
		return err
	}
	if flags&^byte(7) != 0 {
		return fmt.Errorf("invalid change flags")
	}
	if flags&1 != 0 {
		m.Source, err = dec.ReadUint64()
		if err != nil {
			return err
		}
	}
	if flags&2 != 0 {
		m.Target, err = dec.ReadUint64()
		if err != nil {
			return err
		}
	}
	if flags&4 != 0 {
		m.Kind, err = dec.ReadByte()
	}
	return err
}
