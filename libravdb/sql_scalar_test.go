package libravdb

import (
	"context"
	"fmt"
	"testing"
)

func scalarFixture(t testing.TB) *Database {
	t.Helper()
	db := bmOpen(t, t.TempDir()+"/scalar.db")
	for _, q := range []string{"CREATE TABLE symbols (id TEXT PRIMARY KEY,name TEXT,kind TEXT,n INT)", "INSERT INTO symbols (id,name,kind,n) VALUES ('a','HTTPAuth','X',5),('b','Login','X',2),('c','Été','Y',1),('d',NULL,'Z',0)"} {
		if _, err := db.Query(t.Context(), q); err != nil {
			t.Fatal(err)
		}
	}
	return db
}

func TestRelationalScalarRead(t *testing.T) {
	db := scalarFixture(t)
	for _, tc := range []struct{ sql, want string }{
		{"SELECT id,COALESCE(name,'') AS v FROM symbols WHERE LOWER(name)=LOWER($q) ORDER BY LENGTH(name) LIMIT 20", "b:Login "},
		{"SELECT id,lower(name) AS v FROM symbols WHERE kind='Y' OR lower(name)='login' ORDER BY length(name),id", "c:été b:login "},
		{"SELECT id,LENGTH(name) AS v FROM symbols ORDER BY kind,LENGTH(name) LIMIT 2 OFFSET 1", "a:8 c:3 "},
		{"SELECT id,UPPER(SUBSTR(name,2,2)) AS v FROM symbols WHERE lower(name) IN ('été','login') ORDER BY v", "b:OG c:TÉ "},
		{"SELECT id,TRIM(REPLACE(' xyz ','y','Q')) AS v FROM symbols WHERE length(name) BETWEEN 3 AND 4", "c:xQz "},
		{"SELECT id,COALESCE(NULLIF(LOWER(name),'login'),'missing') AS v FROM symbols WHERE lower(name) IS NULL OR id='b' ORDER BY id", "b:missing d:missing "},
		{"SELECT id,COALESCE(name,1/0) AS v FROM symbols WHERE id='b'", "b:Login "},
		{"SELECT id,CASE WHEN n+1>2 THEN ABS(0-n) ELSE 0 END AS v FROM symbols WHERE n%2=1 ORDER BY id", "a:5 c:0 "},
		{"SELECT id,(n*3+1)/2 AS v FROM symbols WHERE n-1=1", "b:3 "},
		{"SELECT id,round(1.2551,2)+ceil(1.2)+floor(1.9) AS v FROM symbols WHERE id='b'", "b:4.26 "},
		{"SELECT a.id,upper(b.name) AS v FROM symbols a JOIN symbols b ON a.id=b.id AND lower(b.name)='login'", "b:LOGIN "},
		{"SELECT kind, round(avg(n),1) AS v FROM symbols GROUP BY kind HAVING abs(sum(n))>1", "X:3.5 "},
		{"SELECT round(avg(n),1) AS v FROM symbols HAVING abs(sum(n))>1", ":2 "},
		{"SELECT id,length(name) AS v FROM symbols WHERE NOT (lower(name)='login') ORDER BY id", "a:8 c:3 "},
		{"SELECT id,lower(name) AS v FROM symbols WHERE lower(name) NOT IN ('login',NULL)", ""},
	} {
		t.Run(tc.sql, func(t *testing.T) {
			r, err := db.QueryWithParams(t.Context(), tc.sql, QueryParams{"q": "LOGIN"})
			if err != nil {
				t.Fatal(err)
			}
			got := ""
			for _, row := range r.Results {
				key := row.ID
				if kind, ok := row.Metadata["kind"].(string); ok {
					key = kind
				}
				got += fmt.Sprintf("%s:%v ", key, row.Metadata["v"])
			}
			if got != tc.want {
				t.Errorf("got %q, want %q", got, tc.want)
			}
		})
	}
}

func TestRelationalScalarMutation(t *testing.T) {
	db := scalarFixture(t)
	ctx := context.Background()
	for _, q := range []string{
		"DELETE FROM symbols WHERE lower(name)", "DELETE FROM symbols WHERE lower(name)=$missing",
		"DELETE FROM symbols WHERE id='a' OR lower(unknown_col)='x'",
		"DELETE FROM symbols WHERE id='a' OR unsupported_scalar(lower(name))='x'",
		"DELETE FROM symbols WHERE lower(name,'x')='foo'",
		"UPDATE symbols SET name=upper(name)",
		"UPDATE symbols SET name=upper(name), n=10/n WHERE length(kind)=1",
		"DELETE FROM symbols WHERE length(name) IS NULL AND n/0=1",
	} {
		if _, err := db.Query(ctx, q); err == nil {
			t.Errorf("accepted %s", q)
		}
	}
	check := func(q string, n int) {
		t.Helper()
		r, err := db.Query(ctx, q)
		if err != nil || r.Total != n {
			t.Fatalf("%s: %v %v", q, r, err)
		}
	}
	check("SELECT * FROM symbols", 4)
	check("SELECT id FROM symbols WHERE name='Login'", 1)
	check("UPDATE symbols SET name=upper(name), n=length(name)+n WHERE kind='X' AND lower(name)='login'", 1)
	check("SELECT id FROM symbols WHERE name='LOGIN' AND n=7", 1)
	check("UPDATE symbols SET name='changed' WHERE kind='X' AND lower(name)='missing'", 0)
	check("DELETE FROM symbols WHERE kind='X' AND (lower(name)='login' OR id='c') RETURNING id", 1)
	check("SELECT * FROM symbols", 3)
}

func TestRelationalScalarEpoch(t *testing.T) {
	db := scalarFixture(t)
	s, err := db.NewSQLSession(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	if err := s.Exec("BEGIN EPOCH TRANSACTION"); err != nil {
		t.Fatal(err)
	}
	if err := s.Exec("UPDATE symbols SET name=upper(name), kind=lower(name) WHERE id='b' AND length(name)=5"); err != nil {
		t.Fatal(err)
	}
	if err := s.Exec("UPDATE symbols SET name=lower(name), n=10/n WHERE length(kind)>0"); err == nil {
		t.Fatal("division by zero accepted")
	}
	r, err := s.Query("SELECT id,trim(name) AS label,kind FROM symbols WHERE id='b'")
	if err != nil || r.Total != 1 || r.Results[0].Metadata["label"] != "LOGIN" || r.Results[0].Metadata["kind"] != "login" {
		t.Fatalf("staged %v %v", r, err)
	}
	if err := s.Exec("DELETE FROM symbols WHERE lower(name)='login'"); err != nil {
		t.Fatal(err)
	}
	r, err = s.Query("SELECT upper(name) AS label FROM symbols WHERE id='b'")
	if err != nil || r.Total != 0 {
		t.Fatal(r, err)
	}
	if err := s.Exec("ROLLBACK"); err != nil {
		t.Fatal(err)
	}
	r, err = db.Query(t.Context(), "SELECT trim(name) AS label FROM symbols WHERE id='b'")
	if err != nil || r.Total != 1 || r.Results[0].Metadata["label"] != "Login" {
		t.Fatal(r, err)
	}
}

func TestRelationalScalarSnapshot(t *testing.T) {
	db := scalarFixture(t)
	lsn, err := db.LatestCommitLSN(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	exec(t, db, "UPDATE symbols SET name=upper(name) WHERE id='b'")
	q := fmt.Sprintf("SELECT trim(name) AS label FROM symbols AS OF LSN %d WHERE id='b' AND lower(name)='login'", lsn)
	r, err := db.Query(t.Context(), q)
	if err != nil || r.Total != 1 || r.Results[0].Metadata["label"] != "Login" {
		t.Fatal(r, err)
	}
}

func TestRelationalScalarBindings(t *testing.T) {
	db := scalarFixture(t)
	const q = "SELECT *, lower(name) AS label FROM symbols WHERE id=$id AND lower(name)=lower($q)"
	for _, tc := range []struct{ id, query, want string }{{"a", "HTTPAUTH", "httpauth"}, {"b", "login", "login"}, {"c", "ÉTÉ", "été"}, {"a", "missing", ""}, {"missing", "anything", ""}} {
		r, err := db.QueryWithParams(t.Context(), q, QueryParams{"q": tc.query, "id": tc.id})
		if err != nil {
			t.Fatal(err)
		}
		if tc.want == "" {
			if r.Total != 0 {
				t.Fatal("residual predicate bypassed")
			}
		} else if r.Total != 1 || r.Results[0].Metadata["label"] != tc.want || r.Results[0].Metadata["name"] == nil {
			t.Fatalf("projection %v", r)
		}
	}
	for _, sql := range []string{
		"SELECT length() FROM symbols WHERE id='none'",
		"SELECT substr(name,1,-1) FROM symbols WHERE id='b'",
		"SELECT lower(missing) FROM symbols",
		"SELECT upper(name) FROM symbols WHERE lower(name)=$missing",
		"SELECT lower(name) FROM symbols WHERE unsupported_scalar(name)='x'",
	} {
		if _, err := db.Query(t.Context(), sql); err == nil {
			t.Errorf("accepted %s", sql)
		}
	}
}
