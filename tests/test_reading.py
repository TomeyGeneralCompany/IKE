import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ancestor import reading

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
                return "Knox says faith receives the gospel. Calvin says faith rests on Christ. Faith depends on God’s promise. Thus our confidence has a foundation outside ourselves."
            self.assertIn("confidence",explain(q,rows,draft,lambda:False,None))

    def test_cross_author_requires_evidence(self):
        from ancestor.arguments import interpret
        from ancestor.evidence import Record
        q="Compare Knox and Calvin on faith."
        rows=[Record("REF-48250:1","Knox","The Kirk ought to do nothing that is not of faith."),
              Record("REF-45001:1","Calvin","Thus faith believes the veracity of God.")]
        self.assertIn("authority",interpret(q,rows))
        self.assertIsNone(interpret(q,[rows[0],Record("REF-45001:1","Calvin","A chapter about faith.")]))
        self.assertIsNone(interpret(q+" What about baptism?",rows))

    def test_shared_topic_is_insufficient(self):
        from ancestor.evidence import Record
        from ancestor.synthesis import comparison_issue
        rows=[Record("REF-a","Richard Hooker — Laws","The first law governs divine operation."),
              Record("REF-b","W. J. Torrance Kirby — Study","The two standpoints explain the distinction in eternal law.")]
        q="Compare Hooker and Kirby on eternal law."
        self.assertIn("Kirby",comparison_issue(q,rows,"Hooker explains divine operation. Eternal law governs all."))
        self.assertIsNone(comparison_issue(q,rows,"Hooker explains divine operation. Kirby identifies two standpoints."))

    def test_draft_checks(self):
        self.assertIsNotNone(issue("The controller adds that capital increased.","Capital increased."))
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

    def test_residual_scope(self):
        from ancestor.live_controller import LiveController
        from ancestor.source_adapter import ACTIVE
        from ancestor.governance import Constitution
        from ancestor.ledger import LearningLedger
        from ancestor.public_training_setup import OWNER_THREE_AXIOMS
        with TemporaryDirectory() as tmp:
            c=object.__new__(LiveController)
            c.ledger=LearningLedger(Path(tmp)/"events")
            c.constitution=Constitution(OWNER_THREE_AXIOMS)
            c.digest=c.constitution.digest()
            c.documents={"WORK-001":"Test"}
            c.passages=(("WORK-001:1","WORK-001","Trade connects the buyers to the sellers."),)
            def draft(prompt):
                self.assertTrue(ACTIVE.get())
                return "Trade brings buyers and sellers together.", {"tokens_generated":7}
            reply,_=c.review("Explain trade.",draft)
            self.assertIn("buyers and sellers","".join(reply))
            self.assertFalse(ACTIVE.get())
