package sqlparse

import "testing"

func TestLiteralEdgesReuse(t *testing.T) {
	const prefix = "insert into GRAPH_EDGES (source_table, source, type, target_table, target, properties) VALUES "
	const row = `('a','α','LINK','b','2','{"note":"),;"}')`
	var buf LiteralEdges
	for _, sql := range []string{
		prefix + row + ",",
		prefix + row + "; DELETE FROM a",
		prefix + row + ",('a','x','LINK','b','2')",
		prefix + "('a',$x,'LINK','b','2','{}')",
		prefix + "('a','O''Brien','LINK','b','2','{}')",
		prefix + "('a','x','LINK','b','2','unterminated)",
	} {
		if buf.Parse(sql) {
			t.Fatalf("expected fallback for %s", sql)
		}
		buf.Reset()
	}
	sql := prefix + row + ", " + row + "; "
	if !buf.Parse(sql) || len(buf.Targets) != 2 || buf.Sources[1] != "α" || string(buf.Properties[0]) != `{"note":"),;"}` {
		t.Fatalf("incorrect literal columns %+v", buf)
	}
	ids, props := buf.Sources, buf.Properties
	buf.Reset()
	if ids[0] != "" || props[1] != nil {
		t.Fatal("retained statement after reset")
	}
	if n := testing.AllocsPerRun(100, func() {
		if !buf.Parse(sql) {
			t.Fatal("unexpected fallback")
		}
		buf.Reset()
	}); n != 0 {
		t.Fatalf("warm literal parsing allocated %.1f times", n)
	}
}
