package catalog

import (
	"fmt"
	"testing"
)

func TestLargeCatalogColumnOffsetsSurviveRebuild(t *testing.T) {
	b := NewBuilder()
	for i := 0; i < 3000; i++ {
		b.AddTable(fmt.Sprintf("table_%d", i), []ColumnInfo{{Name: "id", Type: TypeString, Flags: ColFlagPrimaryKey | ColFlagNotNull}, {Name: "observed_at", Type: TypeString}})
	}
	for pass := 0; pass < 2; pass++ {
		cat, err := Load(b.Build(), nil)
		if err != nil {
			t.Fatal(err)
		}
		for i := 0; i < 3000; i++ {
			table, err := cat.GetTable(HashIdentifier(fmt.Sprintf("table_%d", i)))
			if err != nil {
				t.Fatal(err)
			}
			cols := cat.AllColumns(table)
			if len(cols) != 2 || cols[0].Name != "id" || cols[1].Name != "observed_at" {
				t.Fatalf("pass %d table %d: %+v", pass, i, cols)
			}
		}
		b = NewBuilderFrom(cat)
	}
}
