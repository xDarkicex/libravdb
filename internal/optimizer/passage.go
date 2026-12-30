package optimizer

import (
	"fmt"
	"math"
	"strings"

	"github.com/xDarkicex/lexer/parser"
	"github.com/xDarkicex/libravdb/internal/bm25"
	"github.com/xDarkicex/libravdb/internal/catalog"
)

type PassageProjection struct {
	Name, Column, Query, Open, Close string
	Width                            int
	Offsets                          bool
	Matcher                          *bm25.Matcher
	Identifier                       bool
	OtherColumns                     []string
}

func passageFunction(name []byte) bool {
	return asciiEqualFold(name, []byte("HIGHLIGHT")) || asciiEqualFold(name, []byte("SNIPPET")) || asciiEqualFold(name, []byte("MATCH_OFFSETS"))
}

func (o *Optimizer) lowerPassage(doc *parser.QueryDoc, src []byte, fn *parser.FunctionExpr, alias string, plan *PhysicalPlan) error {
	kind := strings.ToLower(string(src[fn.NameStart:fn.NameEnd]))
	if alias == "" {
		alias = kind
	}
	p := PassageProjection{Name: alias, Offsets: kind == "match_offsets", Open: "<mark>", Close: "</mark>", Identifier: true}
	base := int32(2)
	if kind == "snippet" {
		base++
	}
	if fn.HasWindow || (fn.ArgsCount != base && (p.Offsets || fn.ArgsCount != base+2)) {
		return fmt.Errorf("invalid %s arguments", kind)
	}
	args := doc.FunctionArgs[fn.ArgsStart : fn.ArgsStart+fn.ArgsCount]
	field, err := o.lowerFTSTextOperand(doc, src, args[0])
	if err != nil || field.column == "" {
		return fmt.Errorf("%s requires a text column", kind)
	}
	p.Column = field.column
	if o.catalog != nil {
		table, err := o.catalog.GetTable(catalog.HashIdentifier(plan.CollectionName))
		if err != nil {
			return err
		}
		col, err := o.catalog.GetColumn(table, catalog.HashIdentifier(p.Column))
		if err != nil || col.Type != catalog.TypeString {
			return fmt.Errorf("%s requires a text column, got %q", kind, p.Column)
		}
	}
	text := func(i int32) (string, error) {
		v, err := o.lowerFTSTextOperand(doc, src, args[i])
		if err != nil || v.column != "" {
			return "", fmt.Errorf("%s argument %d requires text or a bound parameter", kind, i+1)
		}
		return v.text, nil
	}
	if p.Query, err = text(1); err != nil {
		return err
	}
	if kind == "snippet" {
		n, err := o.numericWeight(doc, src, args[2], "snippet length")
		if err != nil || n < 1 || n > math.MaxInt32 || math.Trunc(n) != n {
			return fmt.Errorf("snippet length must be a positive 32-bit integer")
		}
		p.Width = int(n)
	}
	if fn.ArgsCount > base {
		if p.Open, err = text(base); err != nil {
			return err
		}
		if p.Close, err = text(base + 1); err != nil {
			return err
		}
	}
	for _, prev := range plan.Passages {
		if prev.Query == p.Query && strings.EqualFold(prev.Column, p.Column) {
			p.Matcher = prev.Matcher
			break
		}
	}
	if p.Matcher == nil {
		p.Matcher, err = bm25.CompileMatcher(p.Query)
		if err != nil {
			return err
		}
	}
	plan.Passages = append(plan.Passages, p)
	plan.Projections = append(plan.Projections, alias)
	return nil
}
