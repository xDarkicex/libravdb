package libravdb

// SQLExplainStage identifies a grouped Cypher pipeline stage and its paths.
type SQLExplainStage struct {
	Strategy        string            `json:"strategy"`
	InputRows       uint64            `json:"input_rows"`
	OutputRows      uint64            `json:"output_rows"`
	GraphExpansions uint64            `json:"graph_expansions"`
	Paths           []SQLExplainPath  `json:"paths,omitempty"`
	Children        []SQLExplainStage `json:"children,omitempty"`
}

// SQLExplainPath identifies the traversal chosen for a path in execution order.
type SQLExplainPath struct {
	Strategy        string `json:"strategy"`
	Vertices        int    `json:"vertices"`
	GraphExpansions uint64 `json:"graph_expansions"`
}

type cypherExplainStagesKey struct{}

func (q *cypherMultiPathQuery) explainStages() []SQLExplainStage {
	stages := make([]SQLExplainStage, 0, len(q.stages)+1)
	for i := range q.stages {
		stage := &q.stages[i]
		summary := SQLExplainStage{Strategy: "match"}
		switch {
		case stage.call != nil:
			summary.Strategy = "call"
		case stage.unwind != nil:
			summary.Strategy = "unwind"
		case stage.barrier != nil:
			summary.Strategy = "with_materialize"
		case stage.with != nil:
			summary.Strategy = "with_project"
		case stage.match != nil && stage.match.optional:
			summary.Strategy = "optional_match"
		}
		for _, path := range stage.paths {
			detail := SQLExplainPath{Strategy: "fixed_length", Vertices: len(path.vertices)}
			if path.named != nil && path.named.shortest {
				detail.Strategy = "shortest_bfs"
			} else {
				for _, edge := range path.edges {
					if edge.quantified {
						detail.Strategy = "quantified_dfs"
						break
					}
				}
			}
			summary.Paths = append(summary.Paths, detail)
		}
		stages = append(stages, summary)
	}
	if q.write != nil {
		if len(q.write.creates) > 0 {
			stages = append(stages, SQLExplainStage{Strategy: "create"})
		}
		if len(q.write.assignments) > 0 || len(q.write.deletes) > 0 {
			stages = append(stages, SQLExplainStage{Strategy: "write"})
		}
	}
	return stages
}

func (q *cypherMultiPathQuery) recordCypherExpansion(stage, path int) {
	q.edgeVisits++
	if q.explain != nil {
		q.explain[stage].GraphExpansions++
		q.explain[stage].Paths[path].GraphExpansions++
	}
}
