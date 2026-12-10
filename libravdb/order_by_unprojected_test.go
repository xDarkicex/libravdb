package libravdb

import (
	"context"
	"testing"

	"github.com/xDarkicex/libravdb/internal/optimizer"
)

func TestSQL_OrderByUnprojectedColumn(t *testing.T) {
	ctx := context.Background()
	db := openTempDB(t, "order_by_unprojected")
	defer db.Close()

	if _, err := db.Query(ctx, "CREATE TABLE project_groups (title TEXT PRIMARY KEY, position INTEGER)"); err != nil {
		t.Fatalf("CREATE TABLE: %v", err)
	}
	// Insert in an order where record ID / title order disagrees with position order.
	inserts := []string{
		"INSERT INTO project_groups (title, position) VALUES ('Tools', 0)",
		"INSERT INTO project_groups (title, position) VALUES ('Docs', 1)",
		"INSERT INTO project_groups (title, position) VALUES ('Alpha', 2)",
	}
	for _, sql := range inserts {
		if _, err := db.Query(ctx, sql); err != nil {
			t.Fatalf("INSERT %q: %v", sql, err)
		}
	}

	t.Run("ASC hides unprojected sort column", func(t *testing.T) {
		res, err := db.Query(ctx, "SELECT title FROM project_groups ORDER BY position ASC")
		if err != nil {
			t.Fatalf("Query: %v", err)
		}
		assertTitles(t, res, []string{"Tools", "Docs", "Alpha"})
		assertMetadataLacksKey(t, res, "position")
	})

	t.Run("DESC hides unprojected sort column", func(t *testing.T) {
		res, err := db.Query(ctx, "SELECT title FROM project_groups ORDER BY position DESC")
		if err != nil {
			t.Fatalf("Query: %v", err)
		}
		assertTitles(t, res, []string{"Alpha", "Docs", "Tools"})
		assertMetadataLacksKey(t, res, "position")
	})

	t.Run("DESC LIMIT 1", func(t *testing.T) {
		res, err := db.Query(ctx, "SELECT title FROM project_groups ORDER BY position DESC LIMIT 1")
		if err != nil {
			t.Fatalf("Query: %v", err)
		}
		assertTitles(t, res, []string{"Alpha"})
		assertMetadataLacksKey(t, res, "position")
	})

	t.Run("ASC OFFSET 1 LIMIT 1", func(t *testing.T) {
		res, err := db.Query(ctx, "SELECT title FROM project_groups ORDER BY position ASC OFFSET 1 LIMIT 1")
		if err != nil {
			t.Fatalf("Query: %v", err)
		}
		assertTitles(t, res, []string{"Docs"})
		assertMetadataLacksKey(t, res, "position")
	})

	t.Run("SELECT star keeps position", func(t *testing.T) {
		res, err := db.Query(ctx, "SELECT * FROM project_groups ORDER BY position ASC")
		if err != nil {
			t.Fatalf("Query: %v", err)
		}
		assertTitles(t, res, []string{"Tools", "Docs", "Alpha"})
		for i, row := range res.Results {
			if _, ok := row.Metadata["position"]; !ok {
				t.Fatalf("row %d missing position on SELECT *: %+v", i, row.Metadata)
			}
		}
	})

	t.Run("alias ORDER BY", func(t *testing.T) {
		res, err := db.Query(ctx, "SELECT title, position AS pos FROM project_groups ORDER BY pos DESC")
		if err != nil {
			t.Fatalf("Query: %v", err)
		}
		assertTitles(t, res, []string{"Alpha", "Docs", "Tools"})
		for i, row := range res.Results {
			if _, ok := row.Metadata["pos"]; !ok {
				t.Fatalf("row %d missing projected alias pos: %+v", i, row.Metadata)
			}
		}
	})

	t.Run("case-insensitive projected column", func(t *testing.T) {
		res, err := db.Query(ctx, "SELECT title, Position FROM project_groups ORDER BY position ASC")
		if err != nil {
			t.Fatalf("Query: %v", err)
		}
		assertTitles(t, res, []string{"Tools", "Docs", "Alpha"})
	})

	t.Run("WHERE plus unprojected ORDER BY", func(t *testing.T) {
		res, err := db.Query(ctx, "SELECT title FROM project_groups WHERE position >= 1 ORDER BY position ASC")
		if err != nil {
			t.Fatalf("Query: %v", err)
		}
		assertTitles(t, res, []string{"Docs", "Alpha"})
		assertMetadataLacksKey(t, res, "position")
	})

	t.Run("unprojected ORDER BY id DESC", func(t *testing.T) {
		res, err := db.Query(ctx, "SELECT title FROM project_groups ORDER BY id DESC")
		if err != nil {
			t.Fatalf("Query: %v", err)
		}
		if len(res.Results) != 3 {
			t.Fatalf("count = %d, want 3", len(res.Results))
		}
		if res.Results[0].ID < res.Results[1].ID || res.Results[1].ID < res.Results[2].ID {
			t.Fatalf("expected descending IDs, got %q, %q, %q", res.Results[0].ID, res.Results[1].ID, res.Results[2].ID)
		}
		assertMetadataLacksKey(t, res, "id")
	})

	t.Run("DISTINCT does not leak unprojected sort column", func(t *testing.T) {
		res, err := db.Query(ctx, "SELECT DISTINCT title FROM project_groups ORDER BY position ASC")
		if err != nil {
			t.Fatalf("Query: %v", err)
		}
		if len(res.Results) != 3 {
			t.Fatalf("count = %d, want 3", len(res.Results))
		}
		assertMetadataLacksKey(t, res, "position")
	})
}

func TestSQL_OrderByUnprojectedColumnVectorProjection(t *testing.T) {
	ctx := context.Background()
	db := openTempDB(t, "order_by_unprojected_vec")
	defer db.Close()

	col, err := db.CreateCollection(ctx, "vec_docs",
		WithDimension(2),
		WithMetadataSchema(MetadataSchema{"position": IntField}),
	)
	if err != nil {
		t.Fatalf("CreateCollection: %v", err)
	}
	if err := col.Insert(ctx, "z-first", []float32{1, 0}, map[string]interface{}{"position": 0}); err != nil {
		t.Fatalf("Insert z-first: %v", err)
	}
	if err := col.Insert(ctx, "a-second", []float32{0, 1}, map[string]interface{}{"position": 1}); err != nil {
		t.Fatalf("Insert a-second: %v", err)
	}

	res, err := db.Query(ctx, "SELECT id, VECTOR_DISTANCE(vector, '[1.0, 0.0]') AS dist FROM vec_docs ORDER BY position ASC")
	if err != nil {
		t.Fatalf("Query: %v", err)
	}
	if len(res.Results) != 2 {
		t.Fatalf("count = %d, want 2", len(res.Results))
	}
	if res.Results[0].ID != "z-first" || res.Results[1].ID != "a-second" {
		t.Fatalf("IDs = [%q, %q], want [z-first, a-second]", res.Results[0].ID, res.Results[1].ID)
	}
	assertMetadataLacksKey(t, res, "position")
}

func TestShouldCarryOrderByColumnUnit(t *testing.T) {
	tests := []struct {
		name string
		plan *optimizer.PhysicalPlan
		want bool
	}{
		{name: "nil plan", plan: nil, want: false},
		{name: "select star", plan: &optimizer.PhysicalPlan{OrderBy: "position"}, want: false},
		{name: "no order by", plan: &optimizer.PhysicalPlan{Projections: []string{"title"}}, want: false},
		{name: "distinct skipped", plan: &optimizer.PhysicalPlan{Projections: []string{"title"}, OrderBy: "position", Distinct: true}, want: false},
		{name: "projected same case", plan: &optimizer.PhysicalPlan{Projections: []string{"title", "position"}, OrderBy: "position"}, want: false},
		{name: "projected different case", plan: &optimizer.PhysicalPlan{Projections: []string{"title", "Position"}, OrderBy: "position"}, want: false},
		{name: "unprojected non-distinct", plan: &optimizer.PhysicalPlan{Projections: []string{"title"}, OrderBy: "position"}, want: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := shouldCarryOrderByColumn(tc.plan); got != tc.want {
				t.Fatalf("shouldCarryOrderByColumn = %v, want %v", got, tc.want)
			}
		})
	}
}

func assertTitles(t *testing.T, res *SearchResults, want []string) {
	t.Helper()
	if len(res.Results) != len(want) {
		t.Fatalf("len(Results) = %d, want %d", len(res.Results), len(want))
	}
	for i, w := range want {
		if got := res.Results[i].Metadata["title"]; got != w {
			t.Fatalf("row %d title = %v, want %q", i, got, w)
		}
	}
}

func assertMetadataLacksKey(t *testing.T, res *SearchResults, key string) {
	t.Helper()
	for i, row := range res.Results {
		if _, exists := row.Metadata[key]; exists {
			t.Fatalf("row %d leaked hidden ORDER BY key %q into metadata: %+v", i, key, row.Metadata)
		}
	}
}
