import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from ancestor import reading
from ancestor.evidence import Record
from ancestor.synthesis import explain, issue


class TestReading(unittest.TestCase):
    def test_author_comparison(self):
        with TemporaryDirectory() as td:
            pack=Path(td)/"test.db"
            db=sqlite3.connect(pack)
            db.executescript("""CREATE TABLE books(id TEXT,title TEXT,url TEXT);
            CREATE VIRTUAL TABLE passages USING fts5(doc UNINDEXED,ref UNINDEXED,body);
            INSERT INTO books VALUES('A','John Knox — Letters','https://example.org/a'),
                                    ('B','John Calvin — Institutes','https://example.org/b');
            INSERT INTO passages VALUES('A','A:1','Faith receives the promise of God in the gospel.'),
                                       ('B','B:2','Faith rests upon the promise given through Christ.');""")
            db.close()
            q="Compare Knox and Calvin on faith."
            rows=reading.lookup(q,pack=pack,router=lambda _:{"A":.9,"B":.1})
            self.assertEqual([r.key for r in rows],["A:1","B:2"])
            self.assertIn("“Faith rests",reading.support(rows,q))
            self.assertEqual(len(reading.lookup(q,seen="[A:1]",pack=pack,router=lambda _:{})),1)
            def draft(p):
                self.assertIn("Faith rests",p)
                self.assertIn("Faith receives",p)
                return "Faith depends on God’s promise. Thus our confidence has a foundation outside ourselves."
            self.assertIn("confidence",explain(q,rows,draft,lambda:False,None))

    def test_draft_checks(self):
        self.assertIsNotNone(issue("Prices are fixed. Penguins swim.","Prices are fixed."))
        self.assertIsNotNone(issue("Prices rose by 50 percent.","Prices rose."))
        self.assertIsNotNone(issue("He wrote “Prices fell.”","Prices rose."))
        self.assertIsNotNone(issue("The lamp is not on.","The lamp is on."))

    @unittest.skipUnless(reading.PACK.exists(),"Requires release source model")
    def test_real_sources(self):
        for q,n in [("Compare Knox and Calvin on faith",2),("Kirby and Hooker on eternal law",2),
                    ("Knight on uncertainty",1),("Wieser on value",1),("Fetter on capital",1),
                    ("Böhm-Bawerk on interest",1),("WORK-012 and Knight on profit",2)]:
            with self.subTest(q=q):
                rows=reading.lookup(q)
                print(q,[r.key for r in rows])
                self.assertEqual(len(rows),n)
