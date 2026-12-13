package libravdb

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"os"
	"reflect"
	"strings"
	"testing"
	"time"
)

var graphExpressionParityFixtures = []struct {
	name, expression, want string
}{
	{"truth_tables", "[false AND null, true OR null, null AND true, null OR false, NOT null, null IS NULL, null IS NOT NULL]", "[false,true,null,null,null,true,false]"},
	{"composite_equality", "[[null] = [null], [1,null] = [2,null], {a:null} <> {a:null}, {a:null} = {b:null}, 1 = '1']", "[null,false,null,false,false]"},
	{"case_coalesce_and_arithmetic", "[CASE null WHEN null THEN 1 ELSE 2 END, CASE WHEN null THEN 3 WHEN 2 > 1 THEN 4 END, coalesce(null,5), null * 2, 4 - null]", "[2,4,5,null,null]"},
	{"membership", "[2 IN [1,null], 1 IN [1,null], null IN [], null IN [1], 'a' IN keys({a:1})]", "[null,true,false,null,true]"},
	{"concat", "[[1,null] || [3], 0 + [1,2], [1,2] + 3, 'a' || 'b']", "[[1,null,3],[0,1,2],[1,2,3],\"ab\"]"},
	{"text_predicates", "['Alpha' STARTS WITH 'Al', 'Alpha' ENDS WITH 'ha', 'Alpha' CONTAINS 'ph', 'Alpha' =~ 'A.*a', 'Alpha' =~ 'ph', null CONTAINS 'a']", "[true,true,true,true,false,null]"},
	{"list_and_map_nulls", "[{a:null}['a'], {a:1}.missing, [null,1][0], [1,2][null], [1,2][null..], null[..1]]", "[null,null,null,null,null,null]"},
	{"range_and_list_functions", "[range(4,0,-2), range(4,0), head([]), last([1,null]), size('å'), size([null]), keys({x:1})]", "[[4,2,0],[],null,null,1,1,[\"x\"]]"},
	{"scalar_conversions", "[toString(false), toInteger('42'), toInteger(true), toInteger(2.9), toFloat('2.5'), toInteger('bad'), toFloat(null)]", "[\"false\",42,1,2,2.5,null,null]"},
}

func TestSQLGraphParityScalarExpressions(t *testing.T) {
	requireGraphSubqueryLexer(t)
	db, _ := seedGraphParityFixture(t, 10000)
	ctx := context.Background()
	for _, fixture := range graphExpressionParityFixtures {
		t.Run(fixture.name, func(t *testing.T) {
			query := "UNWIND [0] AS dummy RETURN " + fixture.expression + " AS value"
			result, err := db.Query(ctx, query)
			if err != nil {
				t.Fatal(err)
			}
			if result.Total != 1 {
				t.Fatalf("unexpected result: %#v", result)
			}
			got, err := json.Marshal(result.Results[0].Metadata["value"])
			if err != nil || string(got) != fixture.want {
				t.Fatalf("got %s, want %s (%v)", got, fixture.want, err)
			}
		})
	}
}

func TestSQLGraphParityNeo4j(t *testing.T) {
	base := os.Getenv("LIBRAVDB_NEO4J_HTTP")
	if base == "" {
		t.Skip("set LIBRAVDB_NEO4J_HTTP to the synthetic reference database")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	defer cancel()
	client := &http.Client{Timeout: 35 * time.Second, Transport: &http.Transport{}}
	t.Cleanup(client.CloseIdleConnections)
	neo := func(t *testing.T, statement string) [][]json.RawMessage {
		t.Helper()
		payload, err := json.Marshal(map[string]interface{}{"statements": []map[string]string{{"statement": statement}}})
		if err != nil {
			t.Fatal(err)
		}
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, strings.TrimRight(base, "/")+"/db/neo4j/tx/commit", bytes.NewReader(payload))
		if err != nil {
			t.Fatal(err)
		}
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("Accept", "application/json")
		res, err := client.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		defer res.Body.Close()
		var reply struct {
			Results []struct {
				Data []struct{ Row []json.RawMessage }
			}
			Errors []struct{ Code, Message string }
		}
		err = json.NewDecoder(res.Body).Decode(&reply)
		if res.StatusCode != 200 || err != nil || len(reply.Errors) != 0 || len(reply.Results) != 1 {
			t.Fatalf("%s: Neo4j status %d errors %+v, decode %v", statement, res.StatusCode, reply.Errors, err)
		}
		result := make([][]json.RawMessage, 0, len(reply.Results[0].Data))
		for _, data := range reply.Results[0].Data {
			result = append(result, data.Row)
		}
		return result
	}
	neo(t, "MATCH (n:LibraParityFixture) DETACH DELETE n")
	neo(t, "CREATE (a:LibraParityFixture {id:'a',tenant:'local'}),(b:LibraParityFixture {id:'b',tenant:'local'}),(c:LibraParityFixture {id:'c',tenant:'foreign'}),(d:LibraParityFixture {id:'d',tenant:'local'}), (a)-[:STAGE5_LINK]->(b), (a)-[:STAGE5_LINK]->(c), (b)-[:STAGE5_LINK]->(d)")
	db, _ := seedGraphParityFixture(t, 10000)
	type differentialFixture struct {
		name, query string
		stage5      bool
	}
	fixtures := make([]differentialFixture, 0, len(graphExpressionParityFixtures)+5)
	for _, fixture := range graphExpressionParityFixtures {
		fixtures = append(fixtures, differentialFixture{fixture.name, "UNWIND [0] AS dummy RETURN " + fixture.expression + " AS value", true})
	}
	fixtures = append(fixtures,
		differentialFixture{"optional_quantified_nulls", "MATCH (a {id:'d'}) OPTIONAL MATCH p=(a)-[:STAGE5_LINK*1..2]->(b) OPTIONAL MATCH (b)-[:STAGE5_LINK]->(c) WITH DISTINCT p,b,c WITH count(*) AS rows,count(b) AS found,count(c) AS chained,collect(p) AS paths RETURN [rows,found,chained,paths] AS value", false},
		differentialFixture{"optional_shortest_nulls", "MATCH (a {id:'d'}),(b {id:'b'}) OPTIONAL MATCH p=shortestPath((a)-[:STAGE5_LINK*1..3]->(b)) RETURN [length(p),b.id] AS value", false},
		differentialFixture{"correlated_subqueries", "MATCH (a {id:'a'}) RETURN [EXISTS { MATCH (a)-[:STAGE5_LINK]->(x) WHERE x.tenant = a.tenant },COUNT { MATCH (a)-[:STAGE5_LINK*1..2]->(x) WHERE x.tenant = a.tenant }] AS value", true},
		differentialFixture{"call_and_union", "MATCH (a {id:'a'}) CALL { MATCH (a)-[:STAGE5_LINK]->(x) WHERE x.id='b' RETURN x.id AS id UNION MATCH (a)-[:STAGE5_LINK*1..2]->(x) WHERE x.id='d' RETURN x.id AS id } RETURN id AS value ORDER BY value", true},
		differentialFixture{"graph_property_write", "MATCH (a {id:'a'}),(b {id:'b'}) SET a += {newValue:2,dropMe:3} SET a.newValue = a.newValue+1 REMOVE a.dropMe RETURN [a.newValue,a.dropMe,b.id] AS value", true},
	)
	for _, fixture := range fixtures {
		t.Run(fixture.name, func(t *testing.T) {
			if fixture.stage5 {
				requireGraphSubqueryLexer(t)
			}
			query := fixture.query
			reference := query
			if fixture.name == "call_and_union" {
				reference = strings.Replace(query, "CALL {", "CALL (a) {", 1)
			}
			want := neo(t, reference)
			got, err := db.Query(ctx, query)
			if err != nil {
				t.Fatal(err)
			}
			if got.Total != len(want) {
				t.Fatalf("LibraVDB rows %d; Neo4j rows %d", got.Total, len(want))
			}
			for i, row := range got.Results {
				encoded, err := json.Marshal(row.Metadata["value"])
				if err != nil {
					t.Fatal(err)
				}
				var lv, nv interface{}
				if err := json.Unmarshal(encoded, &lv); err != nil {
					t.Fatal(err)
				}
				if len(want[i]) != 1 {
					t.Fatalf("reference projection: %v", want[i])
				}
				if err := json.Unmarshal(want[i][0], &nv); err != nil {
					t.Fatal(err)
				}
				if !reflect.DeepEqual(lv, nv) {
					t.Fatalf("LibraVDB %s; Neo4j %s", encoded, want[i][0])
				}
			}
		})
	}
}
