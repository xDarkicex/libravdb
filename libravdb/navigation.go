package libravdb

import (
	"context"
	"github.com/xDarkicex/libravdb/internal/index/hnsw"
)

// WithTwoBitNavigation enables experimental approximate routing with
// exact reranking for HNSW. The index caches codes until node retirement.
// This trades additional memory and potentially lower recall for compact scores.
func WithTwoBitNavigation(ctx context.Context) context.Context { return hnsw.WithTwoBitNavigation(ctx) }

// WithRerankBudget limits rescoring for unfiltered, approximate quantized
// HNSW searches. Positive budgets are raised to k. Zero selects full reranking.
// Smaller budgets may reduce recall. The traversal beam is unchanged.
func WithRerankBudget(ctx context.Context, n int) context.Context {
	return hnsw.WithRerankBudget(ctx, n)
}
