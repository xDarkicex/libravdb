package hnsw

import (
	"github.com/xDarkicex/libravdb/internal/util"
	"testing"
)

func TestNavigationOptions(t *testing.T) {
	h, v := navigationFixture(t, util.L2Distance)
	filter := testOrdinalFilter{}
	for i := uint32(0); i < 512; i += 3 {
		filter[i] = true
	}
	want, err := h.SearchIDsWithEf(t.Context(), v[512], 10, 64, filter)
	if err != nil || len(want) != 10 {
		t.Fatal(err, len(want))
	}
	got, err := h.SearchIDsWithEf(WithRerankBudget(t.Context(), 1), v[512], 10, 64, filter)
	if err != nil || len(got) != len(want) {
		t.Fatal(err, len(got))
	}
	for i, r := range got {
		if r.Ordinal != want[i].Ordinal || r.Score != want[i].Score {
			t.Fatal(i, r)
		}
	}
	before := h.MemoryUsage()
	ctx := WithTwoBitNavigation(t.Context())
	if _, err = h.SearchIDsWithEf(ctx, v[512], 10, 64, nil); err != nil {
		t.Fatal(err)
	}
	after := h.MemoryUsage()
	if after <= before {
		t.Fatal("code cache omitted", before, after)
	}
	if _, err = h.SearchIDsWithEf(ctx, v[512], 10, 64, nil); err != nil {
		t.Fatal(err)
	}
	if h.MemoryUsage() != after {
		t.Fatal("unexpected duplicate codes")
	}
	t.Logf("cached code bytes %d", after-before)
}
