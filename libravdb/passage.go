package libravdb

import (
	"slices"
	"strings"

	"github.com/xDarkicex/libravdb/internal/bm25"
	"github.com/xDarkicex/libravdb/internal/catalog"
	"github.com/xDarkicex/libravdb/internal/optimizer"
)

// Resolve tokenizer and field membership before acquiring any storage view.
func bindPassages(plan *optimizer.PhysicalPlan, col *Collection) *optimizer.PhysicalPlan {
	copy := *plan
	copy.Passages = slices.Clone(plan.Passages)
	index, query := "", ""
	if plan.BM25 != nil {
		index, query = plan.BM25.Index, plan.BM25.Query
	}
	for _, s := range plan.RRFComponents {
		if s.Kind == optimizer.RRFComponentBM25 {
			index, query = s.TextColumn, s.TextQuery
			break
		}
	}
	if index == "" {
		return &copy
	}
	for _, def := range col.Config().SQLIndexes {
		if def.BM25 == nil || !strings.EqualFold(def.Name, index) {
			continue
		}
		for i := range copy.Passages {
			p := &copy.Passages[i]
			p.Identifier = def.BM25.Tokenizer == "identifier"
			if p.Query != query {
				continue
			}
			for j, name := range def.Columns {
				if !strings.EqualFold(name, p.Column) && def.BM25.Weights[j] > 0 {
					p.OtherColumns = append(p.OtherColumns, name)
				}
			}
		}
	}
	return &copy
}

func passageText(id string, source map[string]any, name string) (string, bool) {
	if strings.EqualFold(name, "id") {
		return id, true
	}
	v, _ := recordMetadataValue(source, name)
	s, ok := v.(string)
	return s, ok
}

func projectPassages(plan *optimizer.PhysicalPlan, id string, source, out map[string]any) {
	var last *bm25.Matcher
	var text []rune
	var spans []bm25.Span
	for _, p := range plan.Passages {
		if last != p.Matcher {
			value, ok := passageText(id, source, p.Column)
			if !ok {
				out[p.Name] = nil
				continue
			}
			var other []string
			for _, name := range p.OtherColumns {
				if s, ok := passageText(id, source, name); ok {
					other = append(other, s)
				}
			}
			text = []rune(value)
			spans = p.Matcher.Find(text, p.Identifier, other)
			last = p.Matcher
		}
		if p.Offsets {
			out[p.Name] = spans
		} else {
			out[p.Name] = bm25.Render(text, spans, p.Width, p.Open, p.Close)
		}
	}
}

func setPassageTypes(plan *optimizer.PhysicalPlan, out *SearchResults) {
	if len(out.ColumnTypes) == 0 {
		out.ColumnTypes = make([]uint16, len(out.Columns))
	}
	for i, name := range out.Columns {
		for _, p := range plan.Passages {
			if name == p.Name {
				out.ColumnTypes[i] = catalog.TypeString
				if p.Offsets {
					out.ColumnTypes[i] = catalog.TypeJSON
				}
			}
		}
	}
}
