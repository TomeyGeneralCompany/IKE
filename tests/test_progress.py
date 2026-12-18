from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from ancestor.father_son import FatherSonRuntime, RailSpec
from ancestor.progress import drive
from ancestor.study_index import PACK, verses, training_samples


class TestProgress(TestCase):
    def simulate(self, windows, task="Write an essay", **limits):
        calls=[]
        def produce(prefix, budget, redirect):
            calls.append((prefix,budget,redirect))
            text,reason=windows[len(calls)-1]
            return iter([text]),dict(tokens_generated=budget,stopped_by=reason)
        stream,stats=drive(task,RailSpec("direct",32),produce,lambda:False,**limits)
        return "".join(stream),stats,calls

    def test_native_continuation(self):
        rt=object.__new__(FatherSonRuntime)
        calls=[]
        def once(q,spec,previous="",redirect=""):
            calls.append((previous,spec.max_new_tokens,redirect))
            return iter([" Next point is clear." if previous else "The first point matters."]),dict(
                tokens_generated=9,stopped_by="eos")
        rt._stream_once=once
        stream,stats=rt._draft_stream("Write 2 sentences",RailSpec("direct",32),lambda:False)
        self.assertEqual("".join(stream),"The first point matters. Next point is clear.")
        self.assertEqual(stats["turns"],2)
        self.assertTrue(calls[1][2])

    def test_budget_and_stall(self):
        row=("The first point matters.","max_tokens")
        text,stats,calls=self.simulate([row,(" "+row[0],row[1])],max_tokens=75)
        self.assertEqual(stats["stopped_by"],"no_progress")
        self.assertEqual(text,row[0])
        self.assertEqual([c[1] for c in calls],[32,43])
        self.assertEqual(stats["tokens_generated"],75)

    def test_interruption(self):
        row=("This is a loop. "*3,"max_tokens")
        text,stats,calls=self.simulate([row,row])
        self.assertEqual(stats["repairs"],1)
        self.assertEqual(stats["stopped_by"],"repetition")
        text,stats,_=self.simulate([("One clear statement.\n### Instruction: different task","max_tokens")])
        self.assertEqual(text,"One clear statement.")
        stream,_=drive("task",RailSpec("direct",16),None,lambda:True)
        self.assertEqual(list(stream),[])

    def test_unsupported_continuation(self):
        text,stats,_=self.simulate([("Sales grew by 70 percent.","max_tokens")],
                                   "Reading passage:\nSales grew.\n\nQuestion: Why?")
        self.assertEqual(stats["stopped_by"],"unsupported")
        self.assertFalse(text)

    @skipUnless(PACK.is_file(),"Requires the historical release")
    def test_public_index(self):
        from ancestor.live_controller import LiveController
        self.assertEqual(len(verses("Genesis 1:1-2")),2)
        self.assertIn("Apocrypha",verses("Additions to Esther 11:1")[0].title)
        with TemporaryDirectory() as tmp:
            c=LiveController.startup(home=Path(tmp))
            c.online=False
            for q,key in [("Quote John 3:16","ED-ARCHIVE:John 3:16"),
                          ("Quote Augustine on grace","ED-SCHAFF-NPNF10"),
                          ("Compare Plato and Aristotle on justice","ED-ARISTOTLE-")]:
                stream,stats=c.review(q,None)
                self.assertIn(key,"".join(stream))
                self.assertFalse(stats["web_lookup"])
        from ancestor.study_index import search
        row=search("John Calvin","Calvin on Romans",["romans"])
        self.assertIn("Commentary on Romans",row.title)
        rows=list(training_samples(PACK,0,1))
        self.assertEqual(len(rows),346)
        self.assertEqual(sum(r["field"]=="scripture" for r in rows),3)

    @skipUnless(PACK.is_file(),"Requires the public library")
    def test_standard_documents(self):
        from contextlib import closing
        from hashlib import sha256
        from ancestor.editions import catalog
        from ancestor.study_index import connect, search
        expected={r["file"]:r["sha256"] for r in catalog() if r["kind"]=="pdf"}
        self.assertEqual(len(expected),22)
        with closing(connect(PACK)) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM books").fetchone()[0],344)
            documents={name:sha256(data).hexdigest() for name,data in
                       db.execute("SELECT filename,pdf FROM documents")}
            self.assertEqual(documents,expected)
            missing=db.execute("SELECT id FROM documents EXCEPT SELECT doc FROM passages").fetchall()
            self.assertEqual(missing,[])
        for author,term in [("W. J. Torrance Kirby","law"),("Third Millennium Ministries","redemption")]:
            row=search(author,term,[term],paths=[PACK])
            self.assertTrue(row.key.startswith("ED-"))
            self.assertIn(author,row.title)

    @skipUnless(PACK.is_file(),"Requires the expanded public library")
    def test_rotation(self):
        from ancestor.study_index import reading_rotation
        samples=list(training_samples(PACK,0,1))
        covered=set()
        for cycle in range(50):
            batch=list(reading_rotation(samples,cycle))
            self.assertEqual(len(batch),16)
            for field in ("austrian","chicago"):
                self.assertEqual(sum(r["field"]==field for r in batch),2)
            for author in ("John Knox","John Calvin"):
                self.assertTrue(any(author+" —" in r["text"] for r in batch))
            covered.update(r["source_id"] for r in batch)
        self.assertEqual(covered,{r["source_id"] for r in samples})

    @skipUnless(PACK.is_file(),"Requires the expanded public library")
    def test_economic_schools(self):
        from ancestor.reading import lookup
        from ancestor.study_index import connect
        from contextlib import closing
        rows=lookup("Compare the Austrian and Chicago schools on prices")
        with closing(connect(PACK)) as db:
            self.assertEqual([db.execute("SELECT field FROM books WHERE id=?",
                (r.key.split(":")[0],)).fetchone()[0] for r in rows],["austrian","chicago"])
        for q,fragment in [("Quote Mises on economic calculation","Ludwig von Mises"),
                           ("Quote Friedman on inflation","Milton Friedman"),
                           ("Quote Calvin on Sermons on Deuteronomy","Sermons on Deuteronomy")]:
            result=lookup(q)[0]
            self.assertTrue(result.key.startswith("ED-"))
            self.assertIn(fragment,result.title)

    @skipUnless(PACK.is_file(),"Requires the expanded public library")
    def test_goodman_letters(self):
        from ancestor.reading import lookup
        from ancestor.study_index import connect
        from contextlib import closing
        with closing(connect(PACK)) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM books WHERE id LIKE 'ED-KNOX-GOODMAN-%'").fetchone()[0],5)
        row=lookup("Quote Knox to Goodman in 1569")[0]
        self.assertTrue(row.key.startswith("ED-KNOX-GOODMAN-5:"))
        self.assertIn("20 May 1569",row.title)
