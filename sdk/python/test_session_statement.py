import os
import tempfile
import unittest

from libravdb import LibraVDB, SQLError


class SessionStatementTest(unittest.TestCase):
    def test_lifetime(self):
        with tempfile.TemporaryDirectory() as path:
            db = LibraVDB(os.path.join(path, "epoch.db"))
            try:
                db.query("CREATE TABLE docs (id TEXT PRIMARY KEY, title TEXT)")
                with db.begin_epoch() as tx:
                    lookup = tx.prepare("SELECT title FROM docs WHERE id=$id")
                    with tx.prepare("INSERT INTO docs (id,title) VALUES ($id,$title)") as put:
                        for key in ("a", "b"):
                            put.execute({"id": key, "title": "λ" + key})
                            rows = lookup.execute({"id": key})["results"]
                            self.assertEqual(rows[0]["metadata"]["title"], "λ" + key)
                    self.assertEqual(db.query("SELECT id FROM docs")["total"], 0)
                with self.assertRaises(SQLError):
                    lookup.execute({"id": "a"})
                lookup.close()
                lookup.close()
                session = db.open_session()
                try:
                    with self.assertRaises(SQLError):
                        session.prepare("SELECT id FROM docs")
                    session.query("BEGIN EPOCH TRANSACTION")
                    remove = session.prepare("DELETE FROM docs WHERE id=$id")
                    remove.execute({"id": "a"})
                    session.query("ROLLBACK")
                    session.query("BEGIN EPOCH TRANSACTION")
                    with self.assertRaises(SQLError):
                        remove.execute({"id": "b"})
                    self.assertEqual(session.query("SELECT id FROM docs")["total"], 2)
                finally:
                    session.close()
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
