package bm25

import (
	"context"
	"fmt"
	"math"
	"strings"
	"unicode"
)

type booleanNode struct {
	op          string
	word        term
	left, right *booleanNode
}

type booleanParser struct {
	tokens []string
	pos    int
	leaves int
}

// Whitespace is an implicit OR, except before NOT, where it means AND NOT.
func parseBoolean(query string) (*booleanNode, error) {
	var p booleanParser
	for _, part := range strings.FieldsFunc(query, unicode.IsSpace) {
		for len(part) > 0 {
			i := strings.IndexAny(part, "()|&!")
			if i < 0 {
				i = len(part)
			}
			if i == 0 {
				i = 1
			}
			s := part[:i]
			part = part[i:]
			switch strings.ToUpper(s) {
			case "AND", "&":
				s = "AND"
			case "OR", "|":
				s = "OR"
			case "NOT", "!":
				s = "NOT"
			}
			p.tokens = append(p.tokens, s)
			if len(p.tokens) > 512 {
				return nil, fmt.Errorf("BM25 query exceeds 512 tokens")
			}
		}
	}
	root, err := p.expr(1, 0)
	if err != nil {
		return nil, err
	}
	if p.pos != len(p.tokens) {
		return nil, fmt.Errorf("unexpected BM25 token %q", p.tokens[p.pos])
	}
	return root, nil
}

func (p *booleanParser) expr(minPrec, depth int) (*booleanNode, error) {
	if depth > 64 {
		return nil, fmt.Errorf("BM25 nesting exceeds 64 levels")
	}
	if p.pos >= len(p.tokens) {
		return nil, fmt.Errorf("missing BM25 operand")
	}
	s := p.tokens[p.pos]
	p.pos++
	var left *booleanNode
	switch s {
	case "AND", "OR", ")":
		return nil, fmt.Errorf("unexpected BM25 operator %q", s)
	case "(":
		group, err := p.expr(1, depth+1)
		if err != nil {
			return nil, err
		}
		if p.pos >= len(p.tokens) || p.tokens[p.pos] != ")" {
			return nil, fmt.Errorf("missing closing BM25 parenthesis")
		}
		p.pos++
		left = group
	case "NOT":
		child, err := p.expr(3, depth+1)
		if err != nil {
			return nil, err
		}
		left = &booleanNode{op: "NOT", left: child}
	default:
		for _, t := range parse(s) {
			p.leaves++
			if p.leaves > 512 {
				return nil, fmt.Errorf("BM25 expression exceeds 512 terms")
			}
			leaf := &booleanNode{word: t}
			if left == nil {
				left = leaf
			} else {
				left = &booleanNode{op: "OR", left: left, right: leaf}
			}
		}
		if left == nil {
			return nil, fmt.Errorf("invalid BM25 term %q", s)
		}
	}
	for p.pos < len(p.tokens) {
		next := p.tokens[p.pos]
		if next == ")" {
			break
		}
		op, prec := "OR", 1
		if next == "AND" || next == "NOT" {
			op, prec = "AND", 2
		}
		if prec < minPrec {
			break
		}
		if next == op {
			p.pos++
		}
		right, err := p.expr(prec+1, depth+1)
		if err != nil {
			return nil, err
		}
		left = &booleanNode{op: op, left: left, right: right}
	}
	return left, nil
}

// Push negation to leaves so only positive terms contribute to ranking.
func (n *booleanNode) normalize(neg bool, terms map[term]posting, order *[]term) *booleanNode {
	switch n.op {
	case "NOT":
		return n.left.normalize(!neg, terms, order)
	case "AND", "OR":
		if neg {
			if n.op == "AND" {
				n.op = "OR"
			} else {
				n.op = "AND"
			}
		}
		n.left = n.left.normalize(neg, terms, order)
		n.right = n.right.normalize(neg, terms, order)
	default:
		if neg {
			n.op = "exclude"
		}
		if _, seen := terms[n.word]; !seen {
			terms[n.word] = nil
			*order = append(*order, n.word)
		}
	}
	return n
}

// Roll back contributions from failed conjunctions. A repeated term scores once.
func (n *booleanNode) match(ord uint32, terms map[term]posting, hits *[]term) bool {
	switch n.op {
	case "AND":
		start := len(*hits)
		if n.left.match(ord, terms, hits) && n.right.match(ord, terms, hits) {
			return true
		}
		*hits = (*hits)[:start]
		return false
	case "OR":
		a := n.left.match(ord, terms, hits)
		return n.right.match(ord, terms, hits) || a
	case "exclude":
		return terms[n.word][ord] == 0
	default:
		if terms[n.word][ord] == 0 {
			return false
		}
		*hits = append(*hits, n.word)
		return true
	}
}

func (x *Index) booleanScores(ctx context.Context, q string, visits *uint64) (map[uint32]float64, error) {
	root, err := parseBoolean(q)
	if err != nil {
		return nil, err
	}
	terms := make(map[term]posting)
	var order, hits []term
	root = root.normalize(false, terms, &order)
	scores := make(map[uint32]float64)
	idf := make(map[term]float64)
	n := float64(len(x.lengths))
	for _, t := range order {
		p, err := x.lookup(ctx, t, visits)
		if err != nil {
			return nil, err
		}
		terms[t] = p
		df := float64(len(p))
		idf[t] = math.Log1p((n - df + 0.5) / (df + 0.5))
		for ord := range p {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			scores[ord] = 0
		}
	}
	if root.matchesEmpty() {
		for ord := range x.lengths {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			scores[ord] = 0
		}
	}
	seen := make(map[term]bool)
	for ord := range scores {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		hits = hits[:0]
		if !root.match(ord, terms, &hits) {
			delete(scores, ord)
			continue
		}
		clear(seen)
		for _, t := range hits {
			if seen[t] {
				continue
			}
			seen[t] = true
			scores[ord] += x.contribution(ord, terms[t][ord], idf[t], float64(x.total)/n)
		}
	}
	return scores, nil
}

func (n *booleanNode) matchesEmpty() bool {
	switch n.op {
	case "AND":
		return n.left.matchesEmpty() && n.right.matchesEmpty()
	case "OR":
		return n.left.matchesEmpty() || n.right.matchesEmpty()
	default:
		return n.op == "exclude"
	}
}
