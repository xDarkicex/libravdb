import os
import tempfile
import unittest

from libravdb import LibraVDB, SQLError


class CursorTest(unittest.TestCase):
    def test_batches(self):
        with tempfile.TemporaryDirectory() as path:
            db = LibraVDB(os.path.join(path, "cursor.db"))
            try:
                db.query("CREATE TABLE docs (id TEXT PRIMARY KEY, name TEXT)")
                db.query("INSERT INTO docs (id,name) VALUES ('a','λ'),('b','λ'),('c','λ')")
                sql = "SELECT id,name FROM docs WHERE name=$q"
                params = {"q": "λ"}
                with db.cursor(sql, params, 2) as pages:
                    self.assertEqual([p["total"] for p in pages], [2, 1])
                with db.cursor(sql, params, 1) as pages:
                    self.assertEqual(next(pages)["total"], 1)
                    pages.cancel()
                    with self.assertRaises(SQLError):
                        next(pages)
                with db.cursor(sql, params, 1) as pages:
                    next(pages)
                self.assertEqual(list(pages), [])
                with self.assertRaises(ValueError):
                    db.cursor(sql, params, 0)
                with self.assertRaises(SQLError):
                    db.cursor("DELETE FROM docs")
                orphan = db.cursor(sql, params)
                db.close()
                with self.assertRaises(SQLError):
                    next(orphan)
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
