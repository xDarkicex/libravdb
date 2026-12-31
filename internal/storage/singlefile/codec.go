package singlefile

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"sort"
	"strings"

	"github.com/xDarkicex/libravdb/internal/bm25"
	"github.com/xDarkicex/libravdb/internal/storage"
	"github.com/xDarkicex/libravdb/internal/util"
)

const (
	codecVersion byte = 3 // Binary payload encoding (snapshot state, WAL frames, collection records)
)

const indexOptionsMagic uint32 = 0x49445801 // IDX, version 1

const snapshotCodecVersion byte = 9 // v4: historical versions; v5: graph tombstones; v6: temporal catalog; v7: edge kinds; v8: edge directionality; v9: change feed

var graphConfigFieldMagic = []byte{'G', 'R', 'P', 'H', 1}

type encodedPayload struct {
	encoder *util.BinaryEncoder
	bytes   []byte
}

type collectionStatsPayload struct {
	Name  string
	Stats []byte
}

func emptyPayload() encodedPayload {
	return encodedPayload{}
}

func detachPayload(enc *util.BinaryEncoder) encodedPayload {
	buf := enc.DetachBytes()
	return encodedPayload{
		bytes:   buf,
		encoder: enc,
	}
}

func encodeStateBinary(state *persistedState) ([]byte, error) {
	return encodeStateSized(state, estimateStateSize(state))
}

func encodeStateSized(state *persistedState, size int) ([]byte, error) {
	return encodeIndexedSized(state, size, nil)
}

func encodeIndexedSized(state *persistedState, size int, layout snapshotLayout) ([]byte, error) {
	enc := util.AcquireBinaryEncoder(size)
	defer util.ReleaseBinaryEncoder(enc)
	return encodeIndexedState(state, enc, layout)
}

func encodeStateInto(state *persistedState, enc *util.BinaryEncoder) ([]byte, error) {
	return encodeIndexedState(state, enc, nil)
}

func encodeIndexedState(state *persistedState, enc *util.BinaryEncoder, layout snapshotLayout) ([]byte, error) {
	if usePageCodec(state) {
		return encodePagedState(state, enc, layout)
	}
	return encodeDirectory(state, enc, nil)
}

func usePageCodec(state *persistedState) bool {
	for _, c := range state.Collections {
		if c.recordCount() >= 4096 {
			return true
		}
	}
	return false
}

func encodeDirectory(state *persistedState, enc *util.BinaryEncoder, pages *pageWriter) ([]byte, error) {
	return encodeDirectoryTo(state, enc, pages, nil)
}

func encodeDirectoryTo(state *persistedState, enc *util.BinaryEncoder, pages *pageWriter, out *snapshotImage) ([]byte, error) {
	if pages == nil {
		enc.AppendByte(snapshotCodecVersion)
	}
	if err := writeDirectoryHeader(state, enc, out); err != nil {
		return nil, err
	}
	names := make([]string, 0, len(state.Collections))
	for name := range state.Collections {
		names = append(names, name)
	}
	sort.Strings(names)
	enc.WriteUint32(uint32(len(names)))
	for _, name := range names {
		collection := state.Collections[name]
		enc.WriteString(name)
		if err := writeCollection(enc, collection, pages, out); err != nil {
			return nil, err
		}
	}
	if err := encodeChangesTo(state, enc, out); err != nil {
		return nil, err
	}
	// Optional v9 tail. Legacy v9 readers stop after the change feed.
	if len(state.SQLCatalogData) > 0 {
		enc.WriteUint64(state.SQLCatalogLSN)
		enc.WriteBytes(state.SQLCatalogData)
		writeSQLCatalogFooter(enc, state.SQLCatalogData)
	}
	return enc.DetachBytes(), nil
}

func decodeStateBinary(data []byte) (*persistedState, error) { return decodeSnapshot(data, false) }

func decodeSnapshot(data []byte, lazy bool) (*persistedState, error) {
	return decodeRegion(data, lazy, nil)
}

func decodeRegion(data []byte, lazy bool, region *pageRegion) (*persistedState, error) {
	if len(data) > 0 && data[0] == pageCodec {
		root, pages, err := splitPages(data, region)
		if err != nil {
			return nil, err
		}
		return decodePageDirectory(root, pages, lazy)
	}
	return decodeDirectory(data, lazy, nil)
}

func decodeDirectory(data []byte, lazy bool, pages *pageReader) (*persistedState, error) {
	dec := &util.BinaryDecoder{Data: data}
	version, err := directoryVersion(dec, pages)
	if err != nil {
		return nil, err
	}
	state := new(persistedState)
	for _, read := range []func(*util.BinaryDecoder, byte, *persistedState) error{readDirectoryIDs, readTombstones, readCommitCatalog, readSnapshotKinds} {
		if err := read(dec, version, state); err != nil {
			return nil, err
		}
	}
	if err := readDirectoryCollections(dec, version, state, lazy, pages); err != nil {
		return nil, err
	}
	if err := readDirectoryTail(dec, version, state, lazy, pages); err != nil {
		return nil, err
	}
	return state, nil
}

func directoryVersion(dec *util.BinaryDecoder, pages *pageReader) (byte, error) {
	version := snapshotCodecVersion
	var err error
	if pages == nil {
		version, err = dec.ReadByte()
	}
	if err != nil {
		return 0, err
	}
	if version < 1 || version > snapshotCodecVersion {
		return 0, fmt.Errorf("unsupported snapshot codec version %d (max %d)", version, snapshotCodecVersion)
	}
	return version, nil
}

func readDirectoryIDs(dec *util.BinaryDecoder, version byte, state *persistedState) error {
	nextCollectionID, err := dec.ReadUint64()
	if err != nil {
		return err
	}
	// NextGraphNodeID: present in v3+, absent in v1/v2 (legacy).
	nextGraphNodeID := uint64(1)
	if version >= 3 {
		nextGraphNodeID, err = dec.ReadUint64()
		if err != nil {
			return err
		}
	}
	state.NextCollectionID, state.NextGraphNodeID = nextCollectionID, nextGraphNodeID
	return nil
}

func readTombstones(dec *util.BinaryDecoder, version byte, state *persistedState) error {
	var tombstonedGraphNodeIDs []uint64
	if version >= 5 {
		count, err := dec.ReadUint32()
		if err != nil {
			return err
		}
		if uint64(count)*8 > uint64(len(dec.Data)-dec.Off) {
			return fmt.Errorf("invalid tombstone count")
		}
		tombstonedGraphNodeIDs = make([]uint64, count)
		for i := range tombstonedGraphNodeIDs {
			tombstonedGraphNodeIDs[i], err = dec.ReadUint64()
			if err != nil {
				return err
			}
		}
	}
	state.TombstonedGraphNodeIDs = tombstonedGraphNodeIDs
	return nil
}

func readCommitCatalog(dec *util.BinaryDecoder, version byte, state *persistedState) error {
	if version >= 6 {
		count, err := dec.ReadUint32()
		if err != nil {
			return err
		}
		if uint64(count)*16 > uint64(len(dec.Data)-dec.Off) {
			return fmt.Errorf("invalid commit count")
		}
		state.CommitCatalog = make([]commitEntry, count)
		for i := range state.CommitCatalog {
			state.CommitCatalog[i].LSN, err = dec.ReadUint64()
			if err != nil {
				return err
			}
			ts, readErr := dec.ReadUint64()
			if readErr != nil {
				return readErr
			}
			state.CommitCatalog[i].Timestamp = int64(ts)
		}
		state.OldestRetainedLSN, err = dec.ReadUint64()
		if err != nil {
			return err
		}
	}
	return nil
}

func readSnapshotKinds(dec *util.BinaryDecoder, version byte, state *persistedState) error {
	if version >= 7 {
		count, err := dec.ReadUint32()
		if err != nil {
			return err
		}
		if uint64(count)*5 > uint64(len(dec.Data)-dec.Off) {
			return fmt.Errorf("invalid edge kind count")
		}
		if count > 0 {
			state.EdgeKinds = make(map[string]uint8, count)
		}
		for i := uint32(0); i < count; i++ {
			name, err := dec.ReadString()
			if err != nil {
				return err
			}
			kind, err := dec.ReadByte()
			if err != nil {
				return err
			}
			state.EdgeKinds[name] = kind
			if err := readDirection(dec, version, state, name); err != nil {
				return err
			}
		}
	}
	return nil
}

func readDirection(dec *util.BinaryDecoder, version byte, state *persistedState, name string) error {
	if version < 8 {
		return nil
	}
	flag, err := dec.ReadByte()
	if err == nil && flag != 0 {
		if state.UndirectedEdgeKinds == nil {
			state.UndirectedEdgeKinds = make(map[string]bool)
		}
		state.UndirectedEdgeKinds[name] = true
	}
	return err
}

func readDirectoryCollections(dec *util.BinaryDecoder, version byte, state *persistedState, lazy bool, pages *pageReader) error {
	count, err := dec.ReadUint32()
	if err != nil {
		return err
	}
	if uint64(count)*4 > uint64(len(dec.Data)-dec.Off) {
		return fmt.Errorf("invalid collection count")
	}
	state.Collections = make(map[string]*persistedCollection, count)
	for i := uint32(0); i < count; i++ {
		name, err := dec.ReadString()
		if err != nil {
			return err
		}
		collection, err := readCollection(dec, version, lazy, pages)
		if err != nil {
			return err
		}
		state.Collections[name] = collection
	}
	return nil
}

func readDirectoryTail(dec *util.BinaryDecoder, version byte, state *persistedState, lazy bool, pages *pageReader) error {
	if version >= 9 {
		if !lazy {
			pages = nil
		}
		if err := decodePageChanges(state, dec, pages); err != nil {
			return err
		}
		if dec.Off < len(dec.Data) {
			if err := readSnapshotSQLCatalog(state, dec); err != nil {
				return err
			}
		}
	}
	return nil
}

func readSnapshotSQLCatalog(state *persistedState, dec *util.BinaryDecoder) error {
	lsn, err := dec.ReadUint64()
	if err != nil {
		return fmt.Errorf("read SQL catalog LSN: %w", err)
	}
	data, err := dec.ReadBytes()
	if err != nil {
		return fmt.Errorf("read SQL catalog: %w", err)
	}
	state.SQLCatalogLSN = lsn
	state.SQLCatalogData = bytes.Clone(data)
	return nil
}

func encodeCollectionCreatePayloadBinary(payload collectionCreatePayload) (encodedPayload, error) {
	enc := util.AcquireBinaryEncoder(estimateCollectionCreatePayloadSize(payload))
	enc.AppendByte(codecVersion)
	enc.WriteString(payload.Name)
	if err := writeCollectionConfig(enc, payload.Config); err != nil {
		util.ReleaseBinaryEncoder(enc)
		return encodedPayload{}, err
	}
	return detachPayload(enc), nil
}

func decodeCollectionCreatePayloadBinary(data []byte) (collectionCreatePayload, error) {
	dec := &util.BinaryDecoder{Data: data}
	if err := dec.ExpectVersion(); err != nil {
		return collectionCreatePayload{}, err
	}
	name, err := dec.ReadString()
	if err != nil {
		return collectionCreatePayload{}, err
	}
	config, err := readCollectionConfig(dec)
	if err != nil {
		return collectionCreatePayload{}, err
	}
	return collectionCreatePayload{Name: name, Config: config}, nil
}

func encodeCollectionDeletePayloadBinary(payload collectionDeletePayload) (encodedPayload, error) {
	enc := util.AcquireBinaryEncoder(1 + 4 + len(payload.Name))
	enc.AppendByte(codecVersion)
	enc.WriteString(payload.Name)
	return detachPayload(enc), nil
}

func decodeCollectionDeletePayloadBinary(data []byte) (collectionDeletePayload, error) {
	dec := &util.BinaryDecoder{Data: data}
	if err := dec.ExpectVersion(); err != nil {
		return collectionDeletePayload{}, err
	}
	name, err := dec.ReadString()
	if err != nil {
		return collectionDeletePayload{}, err
	}
	return collectionDeletePayload{Name: name}, nil
}

func encodeCollectionStatsPayloadBinary(payload collectionStatsPayload) (encodedPayload, error) {
	enc := util.AcquireBinaryEncoder(1 + 4 + len(payload.Name) + 4 + len(payload.Stats))
	enc.AppendByte(codecVersion)
	enc.WriteString(payload.Name)
	enc.WriteBytes(payload.Stats)
	return detachPayload(enc), nil
}

func decodeCollectionStatsPayloadBinary(data []byte) (collectionStatsPayload, error) {
	dec := &util.BinaryDecoder{Data: data}
	if err := dec.ExpectVersion(); err != nil {
		return collectionStatsPayload{}, err
	}
	name, err := dec.ReadString()
	if err != nil {
		return collectionStatsPayload{}, err
	}
	stats, err := dec.ReadBytes()
	if err != nil {
		return collectionStatsPayload{}, err
	}
	return collectionStatsPayload{Name: name, Stats: stats}, nil
}

func encodeRecordPutPayloadBinary(payload recordPutPayload) (encodedPayload, error) {
	enc := util.AcquireBinaryEncoder(estimateRecordPutPayloadSize(payload))
	if err := writeRecordPut(enc, payload); err != nil {
		util.ReleaseBinaryEncoder(enc)
		return encodedPayload{}, err
	}
	return detachPayload(enc), nil
}

// A full put stores the snapshot payload after its codec byte, two
// length-prefixed keys, ordinal and node ID. Repeat frames use another codec.
func putPayloadSize(op *storage.TxOperation, frameSize int) uint32 {
	header := 1 + 4 + min(len(op.Collection), util.MaxStringLen) + 4 + min(len(op.ID), util.MaxStringLen) + 4 + 8
	return uint32(frameSize - header)
}

func writeRecordPut(enc *util.BinaryEncoder, payload recordPutPayload) error {
	enc.AppendByte(codecVersion)
	enc.WriteString(payload.Collection)
	enc.WriteString(payload.ID)
	enc.WriteUint32(payload.Ordinal)
	enc.WriteUint64(payload.GraphNodeID)
	enc.WriteVector(payload.Vector)
	if payload.Packed != nil {
		enc.Buf = append(enc.Buf, payload.Packed.MetadataBytes()...)
		return nil
	}
	return enc.WriteMetadata(payload.Metadata)
}

func decodeRecordPutPayloadBinary(data []byte) (recordPutPayload, error) {
	dec := &util.BinaryDecoder{Data: data}
	version, err := dec.ReadByte()
	if err != nil {
		return recordPutPayload{}, err
	}
	if version < 1 || version > codecVersion {
		return recordPutPayload{}, fmt.Errorf("unsupported record put codec version %d", version)
	}
	collection, err := dec.ReadString()
	if err != nil {
		return recordPutPayload{}, err
	}
	id, err := dec.ReadString()
	if err != nil {
		return recordPutPayload{}, err
	}
	ordinal, err := dec.ReadUint32()
	if err != nil {
		return recordPutPayload{}, err
	}
	// GraphNodeID is present in v3+ WAL payloads, absent in v1/v2.
	graphNodeID := uint64(0)
	if version >= 3 {
		graphNodeID, err = dec.ReadUint64()
		if err != nil {
			return recordPutPayload{}, err
		}
	}
	vector, err := dec.ReadVector()
	if err != nil {
		return recordPutPayload{}, err
	}
	metadata, err := dec.ReadMetadata()
	if err != nil {
		return recordPutPayload{}, err
	}
	return recordPutPayload{
		Collection:  collection,
		ID:          id,
		Ordinal:     ordinal,
		GraphNodeID: graphNodeID,
		Vector:      vector,
		Metadata:    metadata,
	}, nil
}

func encodeRecordDeletePayloadBinary(payload recordDeletePayload) (encodedPayload, error) {
	enc := util.AcquireBinaryEncoder(1 + 8 + len(payload.Collection) + len(payload.ID))
	enc.AppendByte(codecVersion)
	enc.WriteString(payload.Collection)
	enc.WriteString(payload.ID)
	return detachPayload(enc), nil
}

func decodeRecordDeletePayloadBinary(data []byte) (recordDeletePayload, error) {
	dec := &util.BinaryDecoder{Data: data}
	if err := dec.ExpectVersion(); err != nil {
		return recordDeletePayload{}, err
	}
	collection, err := dec.ReadString()
	if err != nil {
		return recordDeletePayload{}, err
	}
	id, err := dec.ReadString()
	if err != nil {
		return recordDeletePayload{}, err
	}
	return recordDeletePayload{Collection: collection, ID: id}, nil
}

// ── Graph edge WAL codec ──────────────────────────────────────────────────

type graphEdgeAddPayload struct {
	Collection string
	Src        uint64
	Tgt        uint64
	Weight     float32
	Kind       uint8
	Properties []byte
}

type graphEdgeRemovePayload struct {
	Collection string
	Src        uint64
	Tgt        uint64
	Kind       uint8
}

type graphNodeDropPayload struct {
	Collection string
	NodeID     uint64
}

type graphVertexLabelPayload struct {
	Collection string
	NodeID     uint64
	Label      string
}

type edgeKindCreatePayload struct {
	Name       string
	Kind       uint8
	Undirected bool
}

func encodeEdgeKindCreatePayload(p edgeKindCreatePayload) encodedPayload {
	enc := util.AcquireBinaryEncoder(1 + 4 + len(p.Name) + 2)
	enc.AppendByte(codecVersion)
	enc.WriteString(p.Name)
	enc.AppendByte(p.Kind)
	if p.Undirected {
		enc.AppendByte(1)
	} else {
		enc.AppendByte(0)
	}
	return detachPayload(enc)
}

func decodeEdgeKindCreatePayload(data []byte) (edgeKindCreatePayload, error) {
	dec := &util.BinaryDecoder{Data: data}
	if err := dec.ExpectVersion(); err != nil {
		return edgeKindCreatePayload{}, err
	}
	name, err := dec.ReadString()
	if err != nil {
		return edgeKindCreatePayload{}, err
	}
	kind, err := dec.ReadByte()
	if err != nil {
		return edgeKindCreatePayload{}, err
	}
	// The direction byte was added after the original edge-kind WAL format.
	// Old committed frames remain directed and continue to replay normally.
	undirected := false
	if dec.Off < len(dec.Data) {
		value, readErr := dec.ReadByte()
		if readErr != nil {
			return edgeKindCreatePayload{}, readErr
		}
		undirected = value != 0
	}
	return edgeKindCreatePayload{Name: name, Kind: kind, Undirected: undirected}, nil
}

func encodeGraphVertexLabelPayload(p graphVertexLabelPayload) encodedPayload {
	enc := util.AcquireBinaryEncoder(1 + 8 + 4 + len(p.Label) + 4 + len(p.Collection))
	enc.AppendByte(codecVersion)
	enc.WriteUint64(p.NodeID)
	enc.WriteString(p.Label)
	if p.Collection != "" {
		enc.WriteString(p.Collection)
	}
	return detachPayload(enc)
}

func decodeGraphVertexLabelPayload(data []byte) (graphVertexLabelPayload, error) {
	dec := &util.BinaryDecoder{Data: data}
	if err := dec.ExpectVersion(); err != nil {
		return graphVertexLabelPayload{}, err
	}
	nodeID, err := dec.ReadUint64()
	if err != nil {
		return graphVertexLabelPayload{}, err
	}
	label, err := dec.ReadString()
	if err != nil {
		return graphVertexLabelPayload{}, err
	}
	var collection string
	if dec.Off < len(data) {
		collection, err = dec.ReadString()
		if err != nil {
			return graphVertexLabelPayload{}, err
		}
	}
	return graphVertexLabelPayload{Collection: collection, NodeID: nodeID, Label: label}, nil
}

func encodeGraphEdgeAddPayload(p graphEdgeAddPayload) encodedPayload {
	enc := util.AcquireBinaryEncoder(1 + 4 + len(p.Collection) + 8 + 8 + 4 + 1 + 4 + len(p.Properties))
	enc.AppendByte(codecVersion)
	enc.WriteString(p.Collection)
	enc.WriteUint64(p.Src)
	enc.WriteUint64(p.Tgt)
	enc.WriteFloat32(p.Weight)
	enc.AppendByte(p.Kind)
	enc.WriteBytes(p.Properties)
	return detachPayload(enc)
}

func decodeGraphEdgeAddPayload(data []byte) (graphEdgeAddPayload, error) {
	dec := &util.BinaryDecoder{Data: data}
	if err := dec.ExpectVersion(); err != nil {
		return graphEdgeAddPayload{}, err
	}
	collection, err := dec.ReadString()
	if err != nil {
		return graphEdgeAddPayload{}, err
	}
	src, err := dec.ReadUint64()
	if err != nil {
		return graphEdgeAddPayload{}, err
	}
	tgt, err := dec.ReadUint64()
	if err != nil {
		return graphEdgeAddPayload{}, err
	}
	weight, err := dec.ReadFloat32()
	if err != nil {
		return graphEdgeAddPayload{}, err
	}
	kind, err := dec.ReadByte()
	if err != nil {
		return graphEdgeAddPayload{}, err
	}
	// Property bytes were added after the original graph-edge payload fields.
	// Older WAL frames end immediately after Kind and remain valid.
	var properties []byte
	if dec.Off < len(dec.Data) {
		properties, err = dec.ReadBytes()
		if err != nil {
			return graphEdgeAddPayload{}, err
		}
	}
	return graphEdgeAddPayload{Collection: collection, Src: src, Tgt: tgt, Weight: weight, Kind: kind, Properties: properties}, nil
}

func encodeGraphEdgeRemovePayload(p graphEdgeRemovePayload) encodedPayload {
	enc := util.AcquireBinaryEncoder(1 + 4 + len(p.Collection) + 8 + 8 + 1)
	enc.AppendByte(codecVersion)
	enc.WriteString(p.Collection)
	enc.WriteUint64(p.Src)
	enc.WriteUint64(p.Tgt)
	enc.AppendByte(p.Kind)
	return detachPayload(enc)
}

func decodeGraphEdgeRemovePayload(data []byte) (graphEdgeRemovePayload, error) {
	dec := &util.BinaryDecoder{Data: data}
	if err := dec.ExpectVersion(); err != nil {
		return graphEdgeRemovePayload{}, err
	}
	collection, err := dec.ReadString()
	if err != nil {
		return graphEdgeRemovePayload{}, err
	}
	src, err := dec.ReadUint64()
	if err != nil {
		return graphEdgeRemovePayload{}, err
	}
	tgt, err := dec.ReadUint64()
	if err != nil {
		return graphEdgeRemovePayload{}, err
	}
	kind, err := dec.ReadByte()
	if err != nil {
		return graphEdgeRemovePayload{}, err
	}
	return graphEdgeRemovePayload{Collection: collection, Src: src, Tgt: tgt, Kind: kind}, nil
}

func encodeGraphNodeDropPayload(p graphNodeDropPayload) encodedPayload {
	enc := util.AcquireBinaryEncoder(1 + 4 + len(p.Collection) + 8)
	enc.AppendByte(codecVersion)
	enc.WriteString(p.Collection)
	enc.WriteUint64(p.NodeID)
	return detachPayload(enc)
}

func decodeGraphNodeDropPayload(data []byte) (graphNodeDropPayload, error) {
	dec := &util.BinaryDecoder{Data: data}
	if err := dec.ExpectVersion(); err != nil {
		return graphNodeDropPayload{}, err
	}
	collection, err := dec.ReadString()
	if err != nil {
		return graphNodeDropPayload{}, err
	}
	nodeID, err := dec.ReadUint64()
	if err != nil {
		return graphNodeDropPayload{}, err
	}
	return graphNodeDropPayload{Collection: collection, NodeID: nodeID}, nil
}

// ── Commit timestamp catalog codec ────────────────────────────────────────

// txCommitPayload is embedded in every TxCommit WAL frame. Timestamp is UTC
// unix nano; 0 means pre-temporal (replayed from a database written before
// the commit catalog existed).
type txCommitPayload struct {
	Nonce     [16]byte
	Timestamp int64
}

func encodeTxCommitPayload(p txCommitPayload) encodedPayload {
	enc := util.AcquireBinaryEncoder(1 + 8 + 16)
	enc.AppendByte(codecVersion)
	enc.WriteUint64(uint64(p.Timestamp))
	for _, value := range p.Nonce {
		enc.AppendByte(value)
	}
	return detachPayload(enc)
}

func decodeTxCommitPayload(data []byte) (txCommitPayload, bool) {
	if len(data) == 0 {
		return txCommitPayload{}, false
	}
	dec := &util.BinaryDecoder{Data: data}
	version, err := dec.ReadByte()
	if err != nil {
		return txCommitPayload{}, false
	}
	if version != codecVersion {
		return txCommitPayload{}, false
	}
	ts, err := dec.ReadUint64()
	if err != nil {
		return txCommitPayload{}, false
	}
	result := txCommitPayload{Timestamp: int64(ts)}
	if len(data)-dec.Off >= 16 {
		copy(result.Nonce[:], data[dec.Off:dec.Off+16])
	}
	return result, true
}

func writeCollectionConfig(enc *util.BinaryEncoder, config storage.CollectionConfig) error {
	enc.WriteUint32(uint32(config.Dimension))
	enc.WriteUint32(uint32(config.Metric))
	enc.WriteUint32(uint32(config.IndexType))
	enc.WriteUint32(uint32(config.M))
	enc.WriteUint32(uint32(config.EfConstruction))
	enc.WriteUint32(uint32(config.EfSearch))
	enc.WriteFloat64(config.ML)
	enc.WriteUint32(uint32(config.Version))
	enc.WriteString(config.RawVectorStore)
	enc.WriteUint32(uint32(config.RawStoreCap))
	if config.Version >= 2 {
		// The optional block is length-prefixed so older readers can skip fields
		// they do not understand. CostModelStats is intentionally opaque to the
		// storage layer and is encoded as one length-prefixed optional field.
		// Collection declarations are appended as a second length-prefixed
		// optional field so readers of the previous layout can skip them.
		declarations := encodeCollectionDeclarations(config)
		optSize := uint32(4 + 4 + 4 + 4 + len(config.CostModelStats))
		if len(declarations) > 0 {
			optSize += uint32(4 + len(declarations))
		}
		if config.GraphEnabled {
			// A trailing length-prefixed optional field keeps older readers able
			// to skip this declaration using the existing optSize boundary.
			optSize += uint32(4 + len(graphConfigField(config.GraphNamespace)))
		}
		enc.WriteUint32(optSize + bm25OptionsSize(config))
	}
	enc.WriteUint32(uint32(config.NClusters))
	enc.WriteUint32(uint32(config.NProbes))
	if config.Version >= 2 {
		enc.WriteUint32(uint32(config.IDMapCapacity))
		enc.WriteBytes(config.CostModelStats)
		if declarations := encodeCollectionDeclarations(config); len(declarations) > 0 {
			enc.WriteBytes(declarations)
		}
		if config.GraphEnabled {
			enc.WriteBytes(graphConfigField(config.GraphNamespace))
		}
		writeBM25Options(enc, config)
	}
	return nil
}

// encodeCollectionDeclarations is deliberately a small, deterministic blob
// inside the existing optional config block. It carries declarations only;
// metadata posting lists remain derived from records and are rebuilt on load.
func encodeCollectionDeclarations(config storage.CollectionConfig) []byte {
	if len(config.MetadataSchema) == 0 && len(config.IndexedFields) == 0 && len(config.SQLIndexes) == 0 {
		return nil
	}

	fields := make([]string, 0, len(config.MetadataSchema))
	for field := range config.MetadataSchema {
		fields = append(fields, field)
	}
	sort.Strings(fields)

	enc := util.AcquireBinaryEncoder(estimateCollectionDeclarationsSize(config))
	enc.WriteUint32(uint32(len(fields)))
	for _, field := range fields {
		enc.WriteString(field)
		enc.AppendByte(config.MetadataSchema[field])
	}
	enc.WriteUint32(uint32(len(config.IndexedFields)))
	for _, field := range config.IndexedFields {
		enc.WriteString(field)
	}
	enc.WriteUint32(uint32(len(config.SQLIndexedFields)))
	for _, field := range config.SQLIndexedFields {
		enc.WriteString(field)
	}
	indexes := append([]storage.SQLIndexDefinition(nil), config.SQLIndexes...)
	sort.Slice(indexes, func(i, j int) bool {
		return strings.ToLower(indexes[i].Name) < strings.ToLower(indexes[j].Name)
	})
	enc.WriteUint32(uint32(len(indexes)))
	for _, index := range indexes {
		enc.WriteString(index.Name)
		enc.WriteBool(index.Unique)
		enc.WriteUint32(uint32(len(index.Columns)))
		for _, column := range index.Columns {
			enc.WriteString(column)
		}
	}
	// Optional extension in the same sorted index order as the base declarations.
	for i, idx := range indexes {
		if len(idx.Include) == 0 && idx.WhereColumn == "" {
			continue
		}
		enc.WriteUint32(indexOptionsMagic)
		enc.WriteUint32(uint32(i))
		enc.WriteString(idx.WhereColumn)
		enc.WriteString(idx.WhereTest)
		enc.WriteUint32(uint32(len(idx.Include)))
		for _, col := range idx.Include {
			enc.WriteString(col)
		}
	}
	data := append([]byte(nil), enc.Bytes()...)
	util.ReleaseBinaryEncoder(enc)
	return data
}

func estimateCollectionDeclarationsSize(config storage.CollectionConfig) int {
	size := 4 + 4
	for field := range config.MetadataSchema {
		size += 4 + len(field) + 1
	}
	for _, field := range config.IndexedFields {
		size += 4 + len(field)
	}
	size += 4
	for _, field := range config.SQLIndexedFields {
		size += 4 + len(field)
	}
	size += 4
	for _, index := range config.SQLIndexes {
		size += 4 + len(index.Name) + 1 + 4
		if len(index.Include) > 0 || index.WhereColumn != "" {
			size += 20 + len(index.WhereColumn) + len(index.WhereTest)
			for _, col := range index.Include {
				size += 4 + len(col)
			}
		}
		for _, column := range index.Columns {
			size += 4 + len(column)
		}
	}
	return size
}

func decodeCollectionDeclarations(data []byte) (map[string]uint8, []string, []storage.SQLIndexDefinition, []string, error) {
	if len(data) == 0 {
		return nil, nil, nil, nil, nil
	}
	dec := &util.BinaryDecoder{Data: data}
	schemaCount, err := dec.ReadUint32()
	if err != nil {
		return nil, nil, nil, nil, err
	}
	var schema map[string]uint8
	if schemaCount > 0 {
		schema = make(map[string]uint8, schemaCount)
	}
	for i := uint32(0); i < schemaCount; i++ {
		field, err := dec.ReadString()
		if err != nil {
			return nil, nil, nil, nil, err
		}
		fieldType, err := dec.ReadByte()
		if err != nil {
			return nil, nil, nil, nil, err
		}
		schema[field] = fieldType
	}
	indexedCount, err := dec.ReadUint32()
	if err != nil {
		return nil, nil, nil, nil, err
	}
	var indexed []string
	if indexedCount > 0 {
		indexed = make([]string, 0, indexedCount)
	}
	for i := uint32(0); i < indexedCount; i++ {
		field, err := dec.ReadString()
		if err != nil {
			return nil, nil, nil, nil, err
		}
		indexed = append(indexed, field)
	}
	var sqlIndexes []storage.SQLIndexDefinition
	var sqlIndexedFields []string
	// The SQL index section was appended after the original declaration
	// payload. Older snapshots end here and remain fully readable.
	if dec.Off < len(dec.Data) {
		sqlIndexedCount, readErr := dec.ReadUint32()
		if readErr != nil {
			return nil, nil, nil, nil, readErr
		}
		if sqlIndexedCount > 0 {
			sqlIndexedFields = make([]string, 0, sqlIndexedCount)
		}
		for i := uint32(0); i < sqlIndexedCount; i++ {
			field, readErr := dec.ReadString()
			if readErr != nil {
				return nil, nil, nil, nil, readErr
			}
			sqlIndexedFields = append(sqlIndexedFields, field)
		}
		indexCount, readErr := dec.ReadUint32()
		if readErr != nil {
			return nil, nil, nil, nil, readErr
		}
		if indexCount > 0 {
			sqlIndexes = make([]storage.SQLIndexDefinition, 0, indexCount)
		}
		for i := uint32(0); i < indexCount; i++ {
			name, readErr := dec.ReadString()
			if readErr != nil {
				return nil, nil, nil, nil, readErr
			}
			unique, readErr := dec.ReadBool()
			if readErr != nil {
				return nil, nil, nil, nil, readErr
			}
			columnCount, readErr := dec.ReadUint32()
			if readErr != nil {
				return nil, nil, nil, nil, readErr
			}
			definition := storage.SQLIndexDefinition{Name: name, Unique: unique}
			if columnCount > 0 {
				definition.Columns = make([]string, 0, columnCount)
			}
			for j := uint32(0); j < columnCount; j++ {
				column, readErr := dec.ReadString()
				if readErr != nil {
					return nil, nil, nil, nil, readErr
				}
				definition.Columns = append(definition.Columns, column)
			}
			sqlIndexes = append(sqlIndexes, definition)
		}
	}
	for dec.Off < len(dec.Data) {
		magic, e1 := dec.ReadUint32()
		pos, e2 := dec.ReadUint32()
		if e1 != nil || e2 != nil || magic != indexOptionsMagic || uint64(pos) >= uint64(len(sqlIndexes)) {
			return nil, nil, nil, nil, fmt.Errorf("invalid index extension")
		}
		idx := &sqlIndexes[pos]
		col, e1 := dec.ReadString()
		test, e2 := dec.ReadString()
		n, e3 := dec.ReadUint32()
		if e1 != nil || e2 != nil || e3 != nil || idx.Unique || idx.WhereColumn != "" || len(idx.Include) > 0 || (col == "") != (test == "") || col == "" && n == 0 {
			return nil, nil, nil, nil, fmt.Errorf("invalid index options")
		}
		idx.WhereColumn, idx.WhereTest = col, test
		for range n {
			name, err := dec.ReadString()
			if err != nil || name == "" {
				return nil, nil, nil, nil, fmt.Errorf("invalid included column")
			}
			idx.Include = append(idx.Include, name)
		}
	}
	return schema, indexed, sqlIndexes, sqlIndexedFields, nil
}

func sortedRecordIDs(collection *persistedCollection) []string {
	ids := make([]string, 0, collection.recordCount())
	for id := range collection.allRecords {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	return ids
}

func writeCollection(enc *util.BinaryEncoder, collection *persistedCollection, pages *pageWriter, out *snapshotImage) error {
	enc.WriteUint64(collection.ID)
	if err := writeCollectionConfig(enc, collection.Config); err != nil {
		return err
	}
	enc.WriteUint64(collection.CreatedLSN)
	enc.WriteUint64(collection.UpdatedLSN)
	enc.WriteBool(collection.Deleted)
	enc.WriteUint64(collection.LiveCount)
	enc.WriteUint32(collection.NextOrdinal)
	var ids []string
	if pages != nil {
		ids = pages.layout[collection].ids
	} else {
		ids = sortedRecordIDs(collection)
	}
	enc.WriteUint32(uint32(len(ids)))
	for _, id := range ids {
		record := collection.record(id, &recordValue{})
		enc.WriteString(id)
		enc.WriteUint64(record.Version)
		enc.WriteUint64(record.CreatedLSN)
		enc.WriteUint64(record.UpdatedLSN)
		enc.WriteBool(record.Deleted)
		enc.WriteUint32(record.Ordinal)
		enc.WriteUint64(record.GraphNodeID)
		if err := pages.write(enc, record); err != nil {
			return err
		}
		if err := out.flush(enc); err != nil {
			return err
		}
	}
	if pages != nil && pages.layout != nil {
		pages.layout[collection] = collectionLayout{ids: ids, history: len(enc.Buf) - pageHeader}
	}
	return writeSnapshotHistory(enc, collection, out)
}

func writeSnapshotHistory(enc *util.BinaryEncoder, collection *persistedCollection, out *snapshotImage) error {
	// Historical versions (snapshot codec v4+).
	numHistorical := uint32(len(collection.HistoricalVersions))
	enc.WriteUint32(numHistorical)
	if numHistorical > 0 {
		histIDs := make([]string, 0, len(collection.HistoricalVersions))
		for id := range collection.HistoricalVersions {
			histIDs = append(histIDs, id)
		}
		sort.Strings(histIDs)
		for _, id := range histIDs {
			versions := collection.HistoricalVersions[id]
			enc.WriteString(id)
			enc.WriteUint32(uint32(len(versions)))
			start := len(enc.Buf)
			span := collection.encodedHistory[id]
			enc.Buf = append(enc.Buf, span.data...)
			if err := out.flush(enc); err != nil {
				return err
			}
			for _, v := range versions[span.count:] {
				enc.WriteUint64(v.BeginLSN)
				enc.WriteUint64(v.EndLSN)
				enc.WriteUint32(v.Ordinal)
				enc.WriteVector(v.Vector)
				if err := enc.WriteMetadata(v.Metadata); err != nil {
					return err
				}
				if err := out.flush(enc); err != nil {
					return err
				}
			}
			if out == nil && collection.encodedHistory != nil {
				collection.encodedHistory[id] = historySpan{count: len(versions), data: enc.Buf[start:len(enc.Buf):len(enc.Buf)]}
			}
		}
	}
	return nil
}

func estimateStateSize(state *persistedState) int {
	size := 1 + 8 + 8 + 4 + len(state.TombstonedGraphNodeIDs)*8 + 4 + len(state.CommitCatalog)*16 + 8 // version + IDs + tombstones + catalog + collection count
	// Long record IDs and retained versions otherwise force repeated
	// growth and copying of the entire snapshot buffer during commit.
	size += 12 + len(state.ChangeCommits)*32 + (state.ChangeRows.count()-state.ChangeRows.prefixCount())*18
	if p := state.ChangeRows.frozen; p != nil {
		size += len(p.data) - 32*p.commits
	}
	for j, b := range state.ChangeRows.blocks {
		if b.run != nil {
			size += b.run.blockSize(b.start)
			continue
		}
		if r := b.edges; r != nil {
			size += changeBlockRows * (len(r.name) + 17)
			continue
		}
		if p := b.puts; p != nil {
			size += len(p.ids) + changeBlockRows*len(p.collection)
			continue
		}
		f := b.fields
		// A background snapshot may share the last block with an active
		// writer. Inspect only cells visible at capture time.
		for i := range min(changeBlockRows, state.ChangeRows.tail-j*changeBlockRows) {
			size += len(f.IDs[i]) + len(f.Collections[i])
			if f.Sources[i] != 0 {
				size += 8
			}
			if f.Targets[i] != 0 {
				size += 8
			}
			if f.Kinds[i] != 0 {
				size++
			}
		}
	}
	for _, id := range state.ChangeRows.IDs {
		size += len(id)
	}
	for _, name := range state.ChangeRows.Collections {
		size += len(name)
	}
	for _, src := range state.ChangeRows.Sources {
		if src != 0 {
			size += 8
		}
	}
	for _, dst := range state.ChangeRows.Targets {
		if dst != 0 {
			size += 8
		}
	}
	for _, kind := range state.ChangeRows.Kinds {
		if kind != 0 {
			size++
		}
	}
	for name := range state.EdgeKinds {
		size += 6 + len(name)
	}
	size += len(state.SQLCatalogData) + 128
	for name, collection := range state.Collections {
		size += 4 + len(name)
		size += estimateCollectionSize(collection)
	}
	return size
}

func estimateCollectionSize(collection *persistedCollection) int {
	if collection == nil {
		return 0
	}
	size := 8 + estimateCollectionConfigSize(collection.Config) + 8 + 8 + 1 + 8 + 4 + 4
	for id, record := range collection.allRecords {
		size += 4 + len(id)
		size += 8 + 8 + 8 + 1 + 4 + 8 // version, createdLSN, updatedLSN, deleted, ordinal, graphNodeID
		// Allow for the address, slot length and amortized page checksum.
		size += record.encodedSize() + 9
	}
	size += 4
	for id, versions := range collection.HistoricalVersions {
		size += 8 + len(id)
		span := collection.encodedHistory[id]
		size += len(span.data)
		for _, v := range versions[span.count:] {
			size += 24 + 4*len(v.Vector) + util.EstimateMetadataSize(v.Metadata)
		}
	}
	return size
}

func estimateCollectionConfigSize(config storage.CollectionConfig) int {
	size := 4 + 4 + 4 + 4 + 4 + 4 + 8 + 4 + 4 + len(config.RawVectorStore) + 4 + 4 + 4
	if config.Version >= 2 {
		size += int(bm25OptionsSize(config)) + 4 + 4 + len(config.CostModelStats) // block length + stats bytes length + payload
		if declarations := encodeCollectionDeclarations(config); len(declarations) > 0 {
			size += 4 + len(declarations)
		}
		if config.GraphEnabled {
			size += 4 + len(graphConfigField(config.GraphNamespace))
		}
	}
	return size
}

func estimateCollectionCreatePayloadSize(payload collectionCreatePayload) int {
	return 1 + 4 + len(payload.Name) + estimateCollectionConfigSize(payload.Config)
}

func estimateRecordPutPayloadSize(payload recordPutPayload) int {
	if payload.Packed != nil {
		return 25 + len(payload.Collection) + len(payload.ID) + len(payload.Packed.MetadataBytes())
	}
	return 1 + 4 + len(payload.Collection) + 4 + len(payload.ID) + 4 + 8 + 4 + len(payload.Vector)*4 + util.EstimateMetadataSize(payload.Metadata)
}

func readCollectionConfig(dec *util.BinaryDecoder) (storage.CollectionConfig, error) {
	dimension, err := dec.ReadUint32()
	if err != nil {
		return storage.CollectionConfig{}, err
	}
	metric, err := dec.ReadUint32()
	if err != nil {
		return storage.CollectionConfig{}, err
	}
	indexType, err := dec.ReadUint32()
	if err != nil {
		return storage.CollectionConfig{}, err
	}
	m, err := dec.ReadUint32()
	if err != nil {
		return storage.CollectionConfig{}, err
	}
	efConstruction, err := dec.ReadUint32()
	if err != nil {
		return storage.CollectionConfig{}, err
	}
	efSearch, err := dec.ReadUint32()
	if err != nil {
		return storage.CollectionConfig{}, err
	}
	ml, err := dec.ReadFloat64()
	if err != nil {
		return storage.CollectionConfig{}, err
	}
	version, err := dec.ReadUint32()
	if err != nil {
		return storage.CollectionConfig{}, err
	}
	rawVectorStore, err := dec.ReadString()
	if err != nil {
		return storage.CollectionConfig{}, err
	}
	rawStoreCap, err := dec.ReadUint32()
	if err != nil {
		return storage.CollectionConfig{}, err
	}

	var nClusters uint32
	var nProbes uint32
	var idMapCapacity uint32
	var costModelStats []byte
	var metadataSchema map[string]uint8
	var indexedFields []string
	var sqlIndexes []storage.SQLIndexDefinition
	var sqlIndexedFields []string
	var graphEnabled bool
	var graphNamespace string

	if version >= 2 {
		if dec.Off+4 <= len(dec.Data) {
			optSize, err := dec.ReadUint32()
			if err != nil {
				return storage.CollectionConfig{}, err
			}
			if optSize >= 4 && dec.Off+4 <= len(dec.Data) {
				nClusters, err = dec.ReadUint32()
				if err != nil {
					return storage.CollectionConfig{}, err
				}
			}
			if optSize >= 8 && dec.Off+4 <= len(dec.Data) {
				nProbes, err = dec.ReadUint32()
				if err != nil {
					return storage.CollectionConfig{}, err
				}
			}
			if optSize >= 12 && dec.Off+4 <= len(dec.Data) {
				idMapCapacity, err = dec.ReadUint32()
				if err != nil {
					return storage.CollectionConfig{}, err
				}
			}
			if optSize >= 16 && dec.Off+4 <= len(dec.Data) {
				costModelStats, err = dec.ReadBytes()
				if err != nil {
					return storage.CollectionConfig{}, err
				}
			}
			// Skip any trailing unknown optional fields based on the length prefix.
			consumed := 12
			if optSize >= 16 {
				consumed += 4 + len(costModelStats)
			}
			if !hasGraphConfigField(dec, optSize, consumed) && int(optSize) >= consumed+4 && dec.Off+4 <= len(dec.Data) {
				declarationBytes, readErr := dec.ReadBytes()
				if readErr != nil {
					return storage.CollectionConfig{}, readErr
				}
				metadataSchema, indexedFields, sqlIndexes, sqlIndexedFields, readErr = decodeCollectionDeclarations(declarationBytes)
				if readErr != nil {
					return storage.CollectionConfig{}, fmt.Errorf("decode collection declarations: %w", readErr)
				}
				consumed += 4 + len(declarationBytes)
			}
			if hasGraphConfigField(dec, optSize, consumed) {
				graphBytes, readErr := dec.ReadBytes()
				if readErr != nil {
					return storage.CollectionConfig{}, readErr
				}
				graphEnabled = bytes.HasPrefix(graphBytes, graphConfigFieldMagic)
				if graphEnabled && len(graphBytes) > len(graphConfigFieldMagic) {
					graphNamespace = string(graphBytes[len(graphConfigFieldMagic):])
				}
				consumed += 4 + len(graphBytes)
			}
			if int(optSize) > consumed {
				end := dec.Off + int(optSize) - consumed
				if end > len(dec.Data) {
					return storage.CollectionConfig{}, fmt.Errorf("truncated collection options")
				}
				if err := readBM25Options(dec.Data[dec.Off:end], sqlIndexes); err != nil {
					return storage.CollectionConfig{}, err
				}
				dec.Off = end
			}
		}
	} else {
		if dec.Off+4 <= len(dec.Data) {
			nClusters, err = dec.ReadUint32()
			if err != nil {
				return storage.CollectionConfig{}, err
			}
		}

		if dec.Off+4 <= len(dec.Data) {
			nProbes, err = dec.ReadUint32()
			if err != nil {
				return storage.CollectionConfig{}, err
			}
		}
	}

	return storage.CollectionConfig{
		Dimension:        int(dimension),
		Metric:           int(metric),
		IndexType:        int(indexType),
		M:                int(m),
		EfConstruction:   int(efConstruction),
		EfSearch:         int(efSearch),
		NClusters:        int(nClusters),
		NProbes:          int(nProbes),
		ML:               ml,
		Version:          int(version),
		RawVectorStore:   rawVectorStore,
		RawStoreCap:      int(rawStoreCap),
		IDMapCapacity:    int(idMapCapacity),
		CostModelStats:   costModelStats,
		MetadataSchema:   metadataSchema,
		IndexedFields:    indexedFields,
		SQLIndexes:       sqlIndexes,
		SQLIndexedFields: sqlIndexedFields,
		GraphEnabled:     graphEnabled,
		GraphNamespace:   graphNamespace,
	}, nil
}

func hasGraphConfigField(dec *util.BinaryDecoder, optSize uint32, consumed int) bool {
	if int(optSize) < consumed+4 || dec.Off+4 > len(dec.Data) {
		return false
	}
	length := binary.LittleEndian.Uint32(dec.Data[dec.Off : dec.Off+4])
	if length < uint32(len(graphConfigFieldMagic)) || dec.Off+4+int(length) > len(dec.Data) {
		return false
	}
	return bytes.HasPrefix(dec.Data[dec.Off+4:dec.Off+4+int(length)], graphConfigFieldMagic)
}

func graphConfigField(namespace string) []byte {
	if namespace == "" {
		return graphConfigFieldMagic
	}
	field := make([]byte, 0, len(graphConfigFieldMagic)+len(namespace))
	field = append(field, graphConfigFieldMagic...)
	field = append(field, namespace...)
	return field
}

func readCollection(dec *util.BinaryDecoder, snapshotVersion byte, lazy bool, pages *pageReader) (*persistedCollection, error) {
	collection, err := readCollectionHeader(dec)
	if err != nil {
		return nil, err
	}
	if err := readLiveRows(dec, snapshotVersion, lazy, pages, collection); err != nil {
		return nil, err
	}
	if snapshotVersion >= 4 {
		if err := readSnapshotHistory(dec, collection); err != nil {
			return nil, err
		}
	}
	return collection, nil
}

func readCollectionHeader(dec *util.BinaryDecoder) (*persistedCollection, error) {
	id, err := dec.ReadUint64()
	if err != nil {
		return nil, err
	}
	config, err := readCollectionConfig(dec)
	if err != nil {
		return nil, err
	}
	createdLSN, err := dec.ReadUint64()
	if err != nil {
		return nil, err
	}
	updatedLSN, err := dec.ReadUint64()
	if err != nil {
		return nil, err
	}
	deleted, err := dec.ReadBool()
	if err != nil {
		return nil, err
	}
	liveCount, err := dec.ReadUint64()
	if err != nil {
		return nil, err
	}
	nextOrdinal, err := dec.ReadUint32()
	if err != nil {
		return nil, err
	}
	collection := &persistedCollection{

		ID:          id,
		Config:      config,
		CreatedLSN:  createdLSN,
		UpdatedLSN:  updatedLSN,
		Deleted:     deleted,
		LiveCount:   liveCount,
		NextOrdinal: nextOrdinal,
	}

	return collection, nil
}

func readLiveRows(dec *util.BinaryDecoder, snapshotVersion byte, lazy bool, pages *pageReader, collection *persistedCollection) error {
	recordCount, err := dec.ReadUint32()
	if err != nil {
		return err
	}
	if uint64(recordCount)*29 > uint64(len(dec.Data)-dec.Off) {
		return fmt.Errorf("invalid snapshot record count")
	}
	var slab []recordValue
	records := make(map[string]*recordValue, recordCount)
	collection.Records = records
	collection.ordinalToID = make([]string, min(recordCount, collection.NextOrdinal))
	for i := uint32(0); i < recordCount; i++ {
		recordID, err := dec.ReadString()
		if err != nil {
			return err
		}
		if len(slab) == 0 {
			slab = make([]recordValue, min(512, recordCount-i))
		}
		row := &slab[0]
		slab = slab[1:]
		if err := readRowHeader(dec, snapshotVersion, row); err != nil {
			return err
		}
		if err := pages.load(row, dec, &collection.labels, lazy); err != nil {
			return err
		}
		publishDirectoryRow(collection, recordID, row)
	}
	return nil
}

func readRowHeader(dec *util.BinaryDecoder, snapshotVersion byte, row *recordValue) error {
	if len(dec.Data)-dec.Off < 29 {
		return fmt.Errorf("short record header")
	}
	row.Version, _ = dec.ReadUint64()
	row.CreatedLSN, _ = dec.ReadUint64()
	row.UpdatedLSN, _ = dec.ReadUint64()
	row.Deleted, _ = dec.ReadBool()
	row.Ordinal, _ = dec.ReadUint32()
	if snapshotVersion >= 3 {
		id, err := dec.ReadUint64()
		row.GraphNodeID = id
		return err
	}
	return nil
}

func readSnapshotHistory(dec *util.BinaryDecoder, collection *persistedCollection) error {
	n, err := dec.ReadUint32()
	if err != nil || n == 0 {
		return err
	}
	if uint64(n)*8 > uint64(len(dec.Data)-dec.Off) {
		return fmt.Errorf("invalid history count")
	}
	collection.HistoricalVersions = make(map[string][]recordVersion, n)
	for range n {
		id, err := dec.ReadString()
		if err != nil {
			return err
		}
		versions, err := readRecordVersions(dec)
		if err != nil {
			return err
		}
		collection.HistoricalVersions[id] = versions
	}
	return nil
}

func readRecordVersions(dec *util.BinaryDecoder) ([]recordVersion, error) {
	n, err := dec.ReadUint32()
	if err != nil {
		return nil, err
	}
	if uint64(n)*28 > uint64(len(dec.Data)-dec.Off) {
		return nil, fmt.Errorf("invalid version count")
	}
	versions := make([]recordVersion, n)
	for j := range versions {
		beginLSN, err := dec.ReadUint64()
		if err != nil {
			return nil, err
		}
		endLSN, err := dec.ReadUint64()
		if err != nil {
			return nil, err
		}
		ordinal, err := dec.ReadUint32()
		if err != nil {
			return nil, err
		}
		vector, err := dec.ReadVector()
		if err != nil {
			return nil, err
		}
		metadata, err := dec.ReadMetadata()
		if err != nil {
			return nil, err
		}
		versions[j] = recordVersion{
			BeginLSN: beginLSN, EndLSN: endLSN, Ordinal: ordinal,
			Vector: vector, Metadata: metadata,
		}
	}
	return versions, nil
}

func decodePageDirectory(root []byte, pages *pageReader, lazy bool) (*persistedState, error) {
	state, err := decodeDirectory(root, lazy, pages)
	if err == nil && int(pages.next) != len(pages.region.data) {
		return nil, fmt.Errorf("unreferenced page data")
	}
	return state, err
}

func writeDirectoryHeader(state *persistedState, enc *util.BinaryEncoder, out *snapshotImage) error {
	enc.WriteUint64(state.NextCollectionID)
	enc.WriteUint64(state.NextGraphNodeID)
	enc.WriteUint32(uint32(len(state.TombstonedGraphNodeIDs)))
	for _, id := range state.TombstonedGraphNodeIDs {
		enc.WriteUint64(id)
		if err := out.flush(enc); err != nil {
			return err
		}
	}
	if uint64(len(state.CommitCatalog)) > uint64(^uint32(0)) {
		return fmt.Errorf("commit catalog too large: %d", len(state.CommitCatalog))
	}
	enc.WriteUint32(uint32(len(state.CommitCatalog)))
	for _, entry := range state.CommitCatalog {
		enc.WriteUint64(entry.LSN)
		enc.WriteUint64(uint64(entry.Timestamp))
		if err := out.flush(enc); err != nil {
			return err
		}
	}
	enc.WriteUint64(state.OldestRetainedLSN)
	if uint64(len(state.EdgeKinds)) > uint64(^uint32(0)) {
		return fmt.Errorf("edge kind registry too large: %d", len(state.EdgeKinds))
	}
	edgeKindNames := make([]string, 0, len(state.EdgeKinds))
	for name := range state.EdgeKinds {
		edgeKindNames = append(edgeKindNames, name)
	}
	sort.Strings(edgeKindNames)
	enc.WriteUint32(uint32(len(edgeKindNames)))
	for _, name := range edgeKindNames {
		enc.WriteString(name)
		enc.AppendByte(state.EdgeKinds[name])
		if state.UndirectedEdgeKinds[name] {
			enc.AppendByte(1)
		} else {
			enc.AppendByte(0)
		}
	}
	return nil
}

func publishDirectoryRow(collection *persistedCollection, recordID string, row *recordValue) {
	collection.Records[recordID] = row
	if !row.Deleted {
		ensureOrdinalSlot(collection, row.Ordinal, recordID)
		collection.missingGraphIDs = collection.missingGraphIDs || row.GraphNodeID == 0
	}
}

// Optional extension follows the ordinary declarations and graph namespace.
// Match by name because the declaration encoder sorts SQL indexes.
const bm25Magic = 0x01354d42

func bm25OptionsSize(cfg storage.CollectionConfig) uint32 {
	var size uint32
	for _, idx := range cfg.SQLIndexes {
		if o := idx.BM25; o != nil {
			size += uint32(12 + len(idx.Name) + len(o.Tokenizer) + 8*len(o.Weights))
		}
	}
	if size != 0 {
		return 8 + size
	}
	return 0
}
func writeBM25Options(enc *util.BinaryEncoder, cfg storage.CollectionConfig) {
	size := bm25OptionsSize(cfg)
	if size == 0 {
		return
	}
	enc.WriteUint32(bm25Magic)
	enc.WriteUint32(size - 8)
	for _, idx := range cfg.SQLIndexes {
		if o := idx.BM25; o != nil {
			enc.WriteString(idx.Name)
			enc.WriteString(o.Tokenizer)
			enc.WriteUint32(uint32(len(o.Weights)))
			for _, v := range o.Weights {
				enc.WriteFloat64(v)
			}
		}
	}
}
func readBM25Options(data []byte, indexes []storage.SQLIndexDefinition) error {
	d := util.BinaryDecoder{Data: data}
	magic, err := d.ReadUint32()
	if err != nil || magic != bm25Magic {
		return nil
	}
	n, err := d.ReadUint32()
	if err != nil || int(n) > len(data)-d.Off {
		return fmt.Errorf("truncated BM25 options")
	}
	d.Data = data[:d.Off+int(n)]
	for d.Off < len(d.Data) {
		name, err := d.ReadString()
		if err != nil {
			return err
		}
		var idx *storage.SQLIndexDefinition
		for i := range indexes {
			if indexes[i].Name == name {
				idx = &indexes[i]
				break
			}
		}
		if idx == nil || idx.BM25 != nil || idx.Unique {
			return fmt.Errorf("invalid BM25 declaration %q", name)
		}
		tokenizer, err := d.ReadString()
		if err != nil {
			return err
		}
		count, err := d.ReadUint32()
		if err != nil || int(count) != len(idx.Columns) {
			return fmt.Errorf("invalid BM25 weights")
		}
		o := &bm25.Options{Tokenizer: tokenizer}
		for range count {
			v, err := d.ReadFloat64()
			if err != nil {
				return err
			}
			o.Weights = append(o.Weights, v)
		}
		if err := o.Validate(len(idx.Columns)); err != nil {
			return err
		}
		idx.BM25 = o
	}
	return nil
}
