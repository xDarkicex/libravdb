package hnsw

import "context"

type budgetKey struct{}

// WithRerankBudget caps exact rescoring independently of the navigation beam.
func WithRerankBudget(ctx context.Context, n int) context.Context {
	return context.WithValue(ctx, budgetKey{}, n)
}
