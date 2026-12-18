package libravdb

import (
	"fmt"
	"math"
	"strings"
	"time"

	"github.com/xDarkicex/libravdb/internal/catalog"
	"github.com/xDarkicex/libravdb/internal/memory"
	"github.com/xDarkicex/libravdb/internal/optimizer"
	"github.com/xDarkicex/libravdb/internal/quant"
)

// Production HNSW defaults target bounded-recall production search for
// single-vector embeddings such as Nomic v1.5. They intentionally favor
// recall over the lowest possible query latency.
const (
	ProductionHNSWM              = 32
	ProductionHNSWEfConstruction = 200
	ProductionHNSWEfSearch       = 200
)

// Option represents a database configuration option
type Option func(*Config) error

// WithStoragePath sets the storage path for the database
func WithStoragePath(path string) Option {
	return func(c *Config) error {
		if path == "" {
			return fmt.Errorf("storage path cannot be empty")
		}
		c.StoragePath = path
		return nil
	}
}

func validateGraphConfig(cfg GraphConfig) error {
	fields := [...]struct {
		name string
		val  int
	}{
		{"edge slots", cfg.EdgeSlots},
		{"edge slot size", cfg.EdgeSlotSize},
		{"edge shards", cfg.EdgeShards},
		{"page slots", cfg.PageSlots},
		{"page shards", cfg.PageShards},
		{"bitset pool size", cfg.BitsetPoolSize},
		{"frontier pool size", cfg.FrontierPoolSize},
		{"arena pages", cfg.ArenaPages},
	}
	for _, f := range fields {
		if f.val < 0 {
			return fmt.Errorf("graph %s must be non-negative", f.name)
		}
	}
	return nil
}

// WithGraphConfig configures the default graph layer pools used by SQL graph
// tables and collections reopened from storage. Zero fields retain defaults.
func WithGraphConfig(cfg GraphConfig) Option {
	return func(c *Config) error {
		if err := validateGraphConfig(cfg); err != nil {
			return err
		}
		c.Graph = cfg
		return nil
	}
}

// WithCypherMultiPathMatch enables grouped Cypher MATCH and MERGE prefixes.
// maxWork bounds candidate visits and buffered bindings per query.
// A zero budget disables multi-path execution.
func WithCypherMultiPathMatch(maxWork int) Option {
	return func(c *Config) error {
		if maxWork < 0 {
			return fmt.Errorf("multi-path work budget must be non-negative")
		}
		if maxWork > 0 && !lexerSupportsCypherMultiPath() {
			return fmt.Errorf("multi-path MATCH requires a lexer with grouped MATCH support")
		}
		c.cypherMultiPathWork = maxWork
		return nil
	}
}

// WithMetrics enables per-database counters and durations accessible via Database.Metrics. Collection is disabled by default.
func WithMetrics(enabled bool) Option {
	return func(c *Config) error {
		c.MetricsEnabled = enabled
		return nil
	}
}

// WithTracing enables or disables distributed tracing
func WithTracing(enabled bool) Option {
	return func(c *Config) error {
		c.TracingEnabled = enabled
		return nil
	}
}

// WithDurability selects the database write durability contract.
func WithDurability(mode DurabilityMode) Option {
	return func(c *Config) error {
		if mode != DurabilitySynchronous && mode != DurabilityUnsafeNoSync {
			return fmt.Errorf("invalid durability mode %d", mode)
		}
		c.Durability = mode
		return nil
	}
}

// WithMaxCollections sets the maximum number of collections
func WithMaxCollections(max int) Option {
	return func(c *Config) error {
		if max <= 0 {
			return fmt.Errorf("max collections must be positive")
		}
		c.MaxCollections = max
		return nil
	}
}

// WithMaxConcurrentWrites bounds collection write execution parallelism.
func WithMaxConcurrentWrites(max int) Option {
	return func(c *Config) error {
		if max <= 0 {
			return fmt.Errorf("max concurrent writes must be positive")
		}
		c.MaxConcurrentWrites = max
		c.maxWritesExplicit = true
		return nil
	}
}

// WithMaxWriteQueueDepth bounds queued writers waiting for collection admission.
func WithMaxWriteQueueDepth(depth int) Option {
	return func(c *Config) error {
		if depth < 0 {
			return fmt.Errorf("max write queue depth must be non-negative")
		}
		c.MaxWriteQueueDepth = depth
		c.writeQueueExplicit = true
		return nil
	}
}

// WithAsyncIndexing decouples durable HNSW inserts from graph construction.
// The bounded queue applies backpressure before WAL admission, and workers
// index storage-owned vectors by ordinal without copying vector payloads.
func WithAsyncIndexing(queueDepth, workers int) Option {
	return func(c *Config) error {
		if queueDepth < 32 {
			return fmt.Errorf("asynchronous index queue depth must be at least 32")
		}
		if workers <= 0 {
			return fmt.Errorf("asynchronous index worker count must be positive")
		}
		c.AsyncIndexQueueDepth = queueDepth
		c.AsyncIndexWorkers = workers
		return nil
	}
}

// CollectionOption represents a collection configuration option
type CollectionOption func(*CollectionConfig) error

// WithDimension sets the vector dimension for the collection
// WithMetadataOnly creates a collection without vector storage. Records carry
// only an ID and metadata map. The B-tree index is selected automatically.
func WithMetadataOnly() CollectionOption {
	return func(c *CollectionConfig) error {
		c.Dimension = 0
		c.IndexType = BTree
		return nil
	}
}

// WithColumnConstraints sets per-column constraint flags (NOT NULL, PRIMARY KEY)
// for the catalog. Only the "id" column can be declared PRIMARY KEY.
func WithColumnConstraints(constraints map[string]uint16) CollectionOption {
	return func(c *CollectionConfig) error {
		if c.ColumnConstraints == nil {
			c.ColumnConstraints = make(map[string]uint16, len(constraints))
		}
		for k, v := range constraints {
			c.ColumnConstraints[k] = v
		}
		return nil
	}
}

// WithPrimaryKeyColumns records the ordered columns that form a table-level
// primary key. The physical collection key is derived from these values by
// the SQL executor; the order is significant and is preserved exactly.
func WithPrimaryKeyColumns(columns ...string) CollectionOption {
	return func(c *CollectionConfig) error {
		if len(columns) == 0 {
			return fmt.Errorf("primary key requires at least one column")
		}
		c.PrimaryKeyColumns = append(c.PrimaryKeyColumns[:0], columns...)
		return nil
	}
}

// WithNamedUniqueConstraint registers a named SQL UNIQUE constraint/index.
// Names are compared case-insensitively at execution time.
func WithNamedUniqueConstraint(name string, columns ...string) CollectionOption {
	return func(c *CollectionConfig) error {
		if strings.TrimSpace(name) == "" || len(columns) == 0 {
			return fmt.Errorf("named unique constraint requires a name and columns")
		}
		if c.NamedUniqueConstraints == nil {
			c.NamedUniqueConstraints = make(map[string][]string)
		}
		c.NamedUniqueConstraints[name] = append([]string(nil), columns...)
		return nil
	}
}

// WithForeignKeys registers foreign key constraints for the collection catalog.
func WithForeignKeys(fks []catalog.ForeignKeyInfo) CollectionOption {
	return func(c *CollectionConfig) error {
		c.ForeignKeys = append(c.ForeignKeys, fks...)
		return nil
	}
}

// WithCheckConstraints registers CHECK constraints for the collection.
func WithCheckConstraints(checks []optimizer.DDLCheckConstraint) CollectionOption {
	return func(c *CollectionConfig) error {
		c.CheckConstraints = append(c.CheckConstraints, checks...)
		return nil
	}
}

// WithColumnDefaults registers column DEFAULT literal values for the collection.
func WithColumnDefaults(defaults map[string]string) CollectionOption {
	return func(c *CollectionConfig) error {
		if c.ColumnDefaults == nil {
			c.ColumnDefaults = make(map[string]string, len(defaults))
		}
		for k, v := range defaults {
			c.ColumnDefaults[k] = v
		}
		return nil
	}
}

func WithDimension(dim int) CollectionOption {
	return func(c *CollectionConfig) error {
		if dim <= 0 {
			return fmt.Errorf("dimension must be positive")
		}
		c.Dimension = dim
		return nil
	}
}

// WithMetric sets the distance metric for the collection
func WithMetric(metric DistanceMetric) CollectionOption {
	return func(c *CollectionConfig) error {
		c.Metric = metric
		return nil
	}
}

// WithHNSW configures HNSW index parameters
func WithHNSW(m, efConstruction, efSearch int) CollectionOption {
	return func(c *CollectionConfig) error {
		if m <= 0 || efConstruction <= 0 || efSearch <= 0 {
			return fmt.Errorf("HNSW parameters must be positive")
		}
		c.IndexType = HNSW
		c.M = m
		c.EfConstruction = efConstruction
		c.EfSearch = efSearch
		c.ML = 1.0 / math.Log(float64(m))
		return nil
	}
}

// WithProductionHNSW applies LibraVDB's production bounded-recall profile.
// It is also the profile used by a collection created without an explicit
// WithHNSW option.
func WithProductionHNSW() CollectionOption {
	return WithHNSW(ProductionHNSWM, ProductionHNSWEfConstruction, ProductionHNSWEfSearch)
}

// WithFastHNSW applies an explicit throughput-oriented profile. It is useful
// for recommendation or cache workloads, but callers should validate recall
// on their data before using it for accuracy-sensitive retrieval.
func WithFastHNSW() CollectionOption {
	return WithHNSW(16, 100, 50)
}

// WithRawVectorStoreMemory keeps raw vector payloads in the default in-memory store.
func WithRawVectorStoreMemory() CollectionOption {
	return func(c *CollectionConfig) error {
		c.RawVectorStore = "memory"
		return nil
	}
}

// WithRawVectorStoreSlabby stores raw vector payloads in a slabby-backed fixed-size store.
func WithRawVectorStoreSlabby(segmentCapacity int) CollectionOption {
	return func(c *CollectionConfig) error {
		if segmentCapacity <= 0 {
			return fmt.Errorf("slabby segment capacity must be positive")
		}
		c.RawVectorStore = "slabby"
		c.RawStoreCap = segmentCapacity
		return nil
	}
}

// WithIDMapCapacity pre-sizes the HNSW external-ID map for the expected
// collection cardinality. Larger values reduce ID-map resize churn and cold
// mmap page faults during high-throughput inserts with user-provided IDs.
func WithIDMapCapacity(capacity int) CollectionOption {
	return func(c *CollectionConfig) error {
		if capacity <= 0 {
			return fmt.Errorf("ID map capacity must be positive")
		}
		c.IDMapCapacity = capacity
		return nil
	}
}

// WithIndexPersistence enables or disables index persistence
func WithIndexPersistence(enabled bool) CollectionOption {
	return func(c *CollectionConfig) error {
		c.AutoSave = enabled
		if enabled {
			c.SaveInterval = 5 * time.Minute // Default interval
		}
		return nil
	}
}

// WithPersistencePath sets the path for automatic index saves
func WithPersistencePath(path string) CollectionOption {
	return func(c *CollectionConfig) error {
		if path == "" {
			return fmt.Errorf("persistence path cannot be empty")
		}
		c.SavePath = path
		return nil
	}
}

// WithSaveInterval sets the interval between automatic saves
func WithSaveInterval(interval time.Duration) CollectionOption {
	return func(c *CollectionConfig) error {
		if interval <= 0 {
			return fmt.Errorf("save interval must be positive")
		}
		c.SaveInterval = interval
		return nil
	}
}

// WithQuantization enables vector quantization for the collection
func WithQuantization(config *quant.QuantizationConfig) CollectionOption {
	return func(c *CollectionConfig) error {
		if config == nil {
			return fmt.Errorf("quantization config cannot be nil")
		}
		if err := config.Validate(); err != nil {
			return fmt.Errorf("invalid quantization config: %w", err)
		}
		c.Quantization = config
		return nil
	}
}

// WithProductQuantization enables Product Quantization with specified parameters
func WithProductQuantization(codebooks, bits int, trainRatio float64) CollectionOption {
	return func(c *CollectionConfig) error {
		config := &quant.QuantizationConfig{
			Type:       quant.ProductQuantization,
			Codebooks:  codebooks,
			Bits:       bits,
			TrainRatio: trainRatio,
			CacheSize:  1000, // Default cache size
		}
		if err := config.Validate(); err != nil {
			return fmt.Errorf("invalid product quantization config: %w", err)
		}
		c.Quantization = config
		return nil
	}
}

// WithScalarQuantization enables Scalar Quantization with specified parameters
func WithScalarQuantization(bits int, trainRatio float64) CollectionOption {
	return func(c *CollectionConfig) error {
		config := &quant.QuantizationConfig{
			Type:       quant.ScalarQuantization,
			Bits:       bits,
			TrainRatio: trainRatio,
		}
		if err := config.Validate(); err != nil {
			return fmt.Errorf("invalid scalar quantization config: %w", err)
		}
		c.Quantization = config
		return nil
	}
}

// WithFSQQuantization enables codebook-free Finite Scalar Quantization.
// levels is optional; when omitted, a uniform 2^bits level count is used.
func WithFSQQuantization(bits int, trainRatio float64, levels ...int) CollectionOption {
	return func(c *CollectionConfig) error {
		config := &quant.QuantizationConfig{
			Type:       quant.FiniteScalarQuantization,
			Bits:       bits,
			TrainRatio: trainRatio,
		}
		if len(levels) > 0 {
			config.Levels = append([]int(nil), levels...)
		}
		if err := config.Validate(); err != nil {
			return fmt.Errorf("invalid FSQ config: %w", err)
		}
		c.Quantization = config
		return nil
	}
}

// WithFlat configures the collection to use a Flat (brute-force) index
func WithFlat() CollectionOption {
	return func(c *CollectionConfig) error {
		c.IndexType = Flat
		return nil
	}
}

// WithIVFPQ configures the collection to use an IVF-PQ index.
func WithIVFPQ(nClusters, nProbes int) CollectionOption {
	return func(c *CollectionConfig) error {
		if nClusters <= 0 {
			return fmt.Errorf("IVF-PQ cluster count must be positive")
		}
		if nProbes <= 0 || nProbes > nClusters {
			return fmt.Errorf("IVF-PQ probe count must be between 1 and %d", nClusters)
		}
		c.IndexType = IVFPQ
		c.NClusters = nClusters
		c.NProbes = nProbes
		return nil
	}
}

// WithAutoIndexSelection enables automatic index type selection based on collection size.
// Small collections (<2000 vectors) use Flat, medium collections use HNSW, large collections use IVF-PQ.
// The thresholds can be customized via WithAutoIndexThresholds.
func WithAutoIndexSelection(enabled bool) CollectionOption {
	return func(c *CollectionConfig) error {
		c.AutoIndexSelection = enabled
		return nil
	}
}

// WithAutoIndexThresholds overrides the default auto-index selection thresholds.
// This allows tuning when HNSW or IVF-PQ is selected instead of Flat.
// hnswThreshold: vector count at which HNSW is selected over Flat (default: 10000)
// ivfpqThreshold: vector count at which IVF-PQ is selected over HNSW (default: 1000000)
func WithAutoIndexThresholds(hnswThreshold, ivfpqThreshold int) CollectionOption {
	return func(c *CollectionConfig) error {
		if hnswThreshold < 0 {
			return fmt.Errorf("hnsw threshold must be non-negative, got %d", hnswThreshold)
		}
		if ivfpqThreshold < hnswThreshold {
			return fmt.Errorf("ivfpq threshold (%d) must be >= hnsw threshold (%d)", ivfpqThreshold, hnswThreshold)
		}
		c.AutoIndexThresholds.HNSWThreshold = hnswThreshold
		c.AutoIndexThresholds.IVFPQThreshold = ivfpqThreshold
		return nil
	}
}

// WithMemoryLimit sets the maximum memory usage for the collection in bytes
func WithMemoryLimit(bytes int64) CollectionOption {
	return func(c *CollectionConfig) error {
		if bytes < 0 {
			return fmt.Errorf("memory limit must be non-negative, got %d", bytes)
		}
		c.MemoryLimit = bytes
		return nil
	}
}

// WithCachePolicy sets the cache eviction policy for the collection
func WithCachePolicy(policy CachePolicy) CollectionOption {
	return func(c *CollectionConfig) error {
		c.CachePolicy = policy
		return nil
	}
}

// WithMemoryMapping enables or disables memory mapping for large indices
func WithMemoryMapping(enabled bool) CollectionOption {
	return func(c *CollectionConfig) error {
		c.EnableMMapping = enabled
		return nil
	}
}

// WithMemoryConfig sets advanced memory management configuration
func WithMemoryConfig(config *memory.MemoryConfig) CollectionOption {
	return func(c *CollectionConfig) error {
		if config == nil {
			return fmt.Errorf("memory config cannot be nil")
		}
		if config.MaxMemory < 0 {
			return fmt.Errorf("max memory must be non-negative, got %d", config.MaxMemory)
		}
		if config.MonitorInterval <= 0 {
			return fmt.Errorf("monitor interval must be positive, got %v", config.MonitorInterval)
		}
		c.MemoryConfig = config
		return nil
	}
}

// WithMetadataSchema sets the schema for metadata fields with type validation
func WithMetadataSchema(schema MetadataSchema) CollectionOption {
	return func(c *CollectionConfig) error {
		if err := schema.Validate(); err != nil {
			return fmt.Errorf("invalid metadata schema: %w", err)
		}
		c.MetadataSchema = schema
		return nil
	}
}

// WithIndexedFields specifies which metadata fields should be indexed for faster filtering
func WithIndexedFields(fields ...string) CollectionOption {
	return func(c *CollectionConfig) error {
		if len(fields) == 0 {
			return fmt.Errorf("at least one field must be specified")
		}

		// Validate that all fields exist in schema if schema is set
		if c.MetadataSchema != nil {
			for _, field := range fields {
				if _, exists := c.MetadataSchema[field]; !exists {
					return fmt.Errorf("indexed field '%s' not found in metadata schema", field)
				}
			}
		}

		c.IndexedFields = fields
		return nil
	}
}

// WithJSONIndexes declares durable JSON path expression indexes. The posting
// lists are rebuilt from authoritative records after reopen, while the
// declarations are persisted in the SQL catalog.
func WithJSONIndexes(indexes ...JSONIndexDefinition) CollectionOption {
	return func(c *CollectionConfig) error {
		for _, index := range indexes {
			if strings.TrimSpace(index.Name) == "" || strings.TrimSpace(index.Column) == "" {
				return fmt.Errorf("JSON index requires a name and column")
			}
			if strings.TrimSpace(index.Path) == "" {
				return fmt.Errorf("JSON index %q requires a non-empty path", index.Name)
			}
		}
		c.JSONIndexes = append(c.JSONIndexes, indexes...)
		return nil
	}
}

// WithBatchConfig sets the batch processing configuration
func WithBatchConfig(config BatchConfig) CollectionOption {
	return func(c *CollectionConfig) error {
		if config.ChunkSize <= 0 {
			return fmt.Errorf("batch chunk size must be positive, got %d", config.ChunkSize)
		}
		if config.MaxConcurrency <= 0 {
			return fmt.Errorf("batch max concurrency must be positive, got %d", config.MaxConcurrency)
		}
		if config.TimeoutPerChunk <= 0 {
			return fmt.Errorf("batch timeout per chunk must be positive, got %v", config.TimeoutPerChunk)
		}
		c.BatchConfig = config
		return nil
	}
}

// WithBatchChunkSize sets the chunk size for batch operations
func WithBatchChunkSize(size int) CollectionOption {
	return func(c *CollectionConfig) error {
		if size <= 0 {
			return fmt.Errorf("batch chunk size must be positive, got %d", size)
		}
		c.BatchConfig.ChunkSize = size
		return nil
	}
}

// WithBatchConcurrency sets the maximum concurrency for batch operations
func WithBatchConcurrency(concurrency int) CollectionOption {
	return func(c *CollectionConfig) error {
		if concurrency <= 0 {
			return fmt.Errorf("batch concurrency must be positive, got %d", concurrency)
		}
		c.BatchConfig.MaxConcurrency = concurrency
		return nil
	}
}

// WithLogger sets the logger for the database. When set, the database emits
// timing instrumentation for index rebuilds during transaction commits.
func WithLogger(logger Logger) Option {
	return func(c *Config) error {
		c.Logger = logger
		return nil
	}
}

// WithSharding enables or disables sharding for the collection.
// Sharding splits the collection into multiple shards for parallel writes.
// Only HNSW and Flat index types support sharding.
// IVFPQ and AutoIndexSelection do not support sharding.
func WithSharding(enabled bool) CollectionOption {
	return func(c *CollectionConfig) error {
		c.Sharded = enabled
		return nil
	}
}

// WithGraph sets the Graph interface for the collection.
func WithGraph(g Graph) CollectionOption {
	return func(c *CollectionConfig) error {
		c.Graph = g
		return nil
	}
}
