package quant

import (
	"context"
	"testing"

	"github.com/xDarkicex/libravdb/internal/testutil"
)

func BenchmarkProductQuantizer_Train(b *testing.B) {
	pq := NewProductQuantizer()
	config := &QuantizationConfig{
		Type:       ProductQuantization,
		Codebooks:  8,
		Bits:       8,
		TrainRatio: 0.1,
		CacheSize:  1000,
	}
	testutil.CheckError(b, pq.Configure(config))

	vectors := generateRandomVectors(10000, 128) // Large dataset
	ctx := context.Background()

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		testutil.CheckError(b, pq.Train(ctx, vectors))
	}
}

func BenchmarkProductQuantizer_Compress(b *testing.B) {
	pq := setupTrainedQuantizerForBench(b, 128, 8, 8)
	vector := generateRandomVector(128)

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, err := pq.Compress(vector)
		if err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkProductQuantizer_Decompress(b *testing.B) {
	pq := setupTrainedQuantizerForBench(b, 128, 8, 8)
	vector := generateRandomVector(128)
	compressed, _ := pq.Compress(vector)

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, err := pq.Decompress(compressed)
		if err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkProductQuantizer_Distance(b *testing.B) {
	pq := setupTrainedQuantizerForBench(b, 128, 8, 8)
	vector1 := generateRandomVector(128)
	vector2 := generateRandomVector(128)
	compressed1, _ := pq.Compress(vector1)
	compressed2, _ := pq.Compress(vector2)

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, err := pq.Distance(compressed1, compressed2)
		if err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkProductQuantizer_DistanceToQuery(b *testing.B) {
	pq := setupTrainedQuantizerForBench(b, 128, 8, 8)
	vector := generateRandomVector(128)
	query := generateRandomVector(128)
	compressed, _ := pq.Compress(vector)

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, err := pq.DistanceToQuery(compressed, query, nil)
		if err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkProductQuantizer_CompressionRatios(b *testing.B) {
	configs := []struct {
		name      string
		codebooks int
		bits      int
	}{
		{"4x8", 4, 8},
		{"8x8", 8, 8},
		{"16x8", 16, 8},
		{"8x4", 8, 4},
		{"8x6", 8, 6},
	}

	dimension := 128
	vectors := generateRandomVectors(1000, dimension)

	for _, config := range configs {
		if dimension%config.codebooks != 0 {
			continue
		}

		b.Run(config.name, func(b *testing.B) {
			pq := NewProductQuantizer()
			cfg := &QuantizationConfig{
				Type:       ProductQuantization,
				Codebooks:  config.codebooks,
				Bits:       config.bits,
				TrainRatio: 0.1,
			}
			testutil.CheckError(b, pq.Configure(cfg))

			ctx := context.Background()
			testutil.CheckError(b, pq.Train(ctx, vectors))

			testVector := generateRandomVector(dimension)

			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				compressed, err := pq.Compress(testVector)
				if err != nil {
					b.Fatal(err)
				}
				_, err = pq.Decompress(compressed)
				if err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkQuantizerTrain(b *testing.B) {
	const dimension = 128
	vectors := generateRandomVectors(5000, dimension)

	benchmarks := []struct {
		name   string
		config *QuantizationConfig
	}{
		{
			name: "PQ_8x8",
			config: &QuantizationConfig{
				Type:       ProductQuantization,
				Codebooks:  8,
				Bits:       8,
				TrainRatio: 0.1,
				CacheSize:  100,
			},
		},
		{
			name: "SQ_8",
			config: &QuantizationConfig{
				Type:       ScalarQuantization,
				Bits:       8,
				TrainRatio: 0.1,
			},
		},
		{
			name: "FSQ_6_levels",
			config: &QuantizationConfig{
				Type:       FiniteScalarQuantization,
				Bits:       6,
				TrainRatio: 0.1,
				Levels:     []int{8, 8, 8, 6, 5},
			},
		},
	}

	for _, bm := range benchmarks {
		b.Run(bm.name, func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				quantizer, err := Create(bm.config)
				if err != nil {
					b.Fatal(err)
				}
				if err := quantizer.Train(context.Background(), vectors); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkQuantizerCompress(b *testing.B) {
	const dimension = 128
	vectors := generateRandomVectors(1000, dimension)
	vector := generateRandomVector(dimension)

	for _, bm := range trainedQuantizerBenchmarks(b, vectors) {
		b.Run(bm.name, func(b *testing.B) {
			b.ReportMetric(float64(len(mustCompress(b, bm.quantizer, vector))), "bytes/code")
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if _, err := bm.quantizer.Compress(vector); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkQuantizerDistanceToQuery(b *testing.B) {
	const dimension = 128
	vectors := generateRandomVectors(1000, dimension)
	vector := generateRandomVector(dimension)
	query := generateRandomVector(dimension)

	for _, bm := range trainedQuantizerBenchmarks(b, vectors) {
		compressed := mustCompress(b, bm.quantizer, vector)
		state := bm.quantizer.PrepareQuery(query)
		b.Run(bm.name, func(b *testing.B) {
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if _, err := bm.quantizer.DistanceToQuery(compressed, query, state); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkQuantizerPrepareQuery(b *testing.B) {
	const dimension = 128
	vectors := generateRandomVectors(1000, dimension)
	query := generateRandomVector(dimension)

	for _, bm := range trainedQuantizerBenchmarks(b, vectors) {
		b.Run(bm.name, func(b *testing.B) {
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				_ = bm.quantizer.PrepareQuery(query)
			}
		})
	}
}

// Helper function for benchmarks
func setupTrainedQuantizerForBench(b *testing.B, dimension, codebooks, bits int) *ProductQuantizer {
	b.Helper()
	pq := NewProductQuantizer()
	config := &QuantizationConfig{
		Type:       ProductQuantization,
		Codebooks:  codebooks,
		Bits:       bits,
		TrainRatio: 0.1,
		CacheSize:  100,
	}

	testutil.CheckError(b, pq.Configure(config))
	vectors := generateRandomVectors(1000, dimension)
	ctx := context.Background()
	err := pq.Train(ctx, vectors)
	if err != nil {
		panic(err)
	}

	return pq
}

type quantizerBenchmark struct {
	name      string
	quantizer Quantizer
}

func trainedQuantizerBenchmarks(b *testing.B, vectors [][]float32) []quantizerBenchmark {
	b.Helper()
	configs := []struct {
		name   string
		config *QuantizationConfig
	}{
		{
			name: "PQ_8x8",
			config: &QuantizationConfig{
				Type:       ProductQuantization,
				Codebooks:  8,
				Bits:       8,
				TrainRatio: 0.1,
				CacheSize:  100,
			},
		},
		{
			name: "SQ_8",
			config: &QuantizationConfig{
				Type:       ScalarQuantization,
				Bits:       8,
				TrainRatio: 0.1,
			},
		},
		{
			name: "FSQ_6_levels",
			config: &QuantizationConfig{
				Type:       FiniteScalarQuantization,
				Bits:       6,
				TrainRatio: 0.1,
				Levels:     []int{8, 8, 8, 6, 5},
			},
		},
	}

	benchmarks := make([]quantizerBenchmark, 0, len(configs))
	for _, cfg := range configs {
		quantizer, err := Create(cfg.config)
		if err != nil {
			b.Fatal(err)
		}
		if err := quantizer.Train(context.Background(), vectors); err != nil {
			b.Fatal(err)
		}
		benchmarks = append(benchmarks, quantizerBenchmark{name: cfg.name, quantizer: quantizer})
	}
	return benchmarks
}

func mustCompress(b *testing.B, quantizer Quantizer, vector []float32) []byte {
	b.Helper()
	compressed, err := quantizer.Compress(vector)
	if err != nil {
		b.Fatal(err)
	}
	return compressed
}
