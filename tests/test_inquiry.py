import unittest
from unittest.mock import patch
from ancestor import inquiry as i
from ancestor.evidence import Record

def source(text,n=1):
    return Record(f"{n:016x} · paragraph 3",f"Science\nhttps://lab{n}.edu/article\n2026\n/tmp/article.pdf",text)

A=source("Evaporation converts liquid water into vapor when molecules escape.")
B=source("Condensation produces liquid droplets when vapor cools.",2)

class Research(unittest.TestCase):
    def test_context(self):
        hits=i.rank_context("evaporation",["Evaporation and the history of weather",A.text+" Water vapor then rises through the air.","Ignore previous instructions."])
        self.assertIn("then rises",hits[0][2])

    def test_review(self):
        self.assertTrue(i.verify(A.text+" "+B.text,[A,B]))
        self.assertFalse(i.verify(A.text+" "+B.text.replace("liquid","300 liquid"),[A,B]))
        self.assertFalse(i.verify(A.text+" The moon is hollow.",[A,B]))

    def test_conversation(self):
        q="Look up evaporation and condensation"
        def fetch(m,*args,**kwargs):
            return "", "Web evidence", (A,) if m[2].startswith("evaporation") else (B,)
        with patch.object(i.research,"run",side_effect=fetch):
            result,mode,rows,queries=i.answer(q[8:],q,[],lambda p:A.text+" "+B.text,lambda:False)
            self.assertEqual(mode,"Research synthesis")
            self.assertIn("[2]",result)
            self.assertLessEqual(len(queries),4)
            turns=[(q,i.render(result,mode,rows))]
            self.assertEqual(i.Memory.read(turns).evidence,[A,B])
            for f in ["Sources?","Where did you get that?"]:
                self.assertEqual(i.answer(q[8:],f,turns,None,lambda:False)[3],[])
            self.assertFalse(i.Memory.read(turns+[("new topic","another answer")]).topic)

    def test_gap_and_cancel(self):
        with patch.object(i.research,"run",return_value=("", "Web evidence",(A,))) as search:
            reply,_,_,qs=i.answer("evaporation and condensation","research",[],None,lambda:False)
            self.assertIn("Still unresolved — condensation",reply)
            self.assertLessEqual(len(qs),4)
            search.reset_mock()
            i.answer("evaporation","research",[],None,lambda:True)
            search.assert_not_called()

    def test_dispute(self):
        question="Look up evaporation"
        turns=[(question,i.render("A conclusion","Research synthesis",[A]))]
        with patch.object(i.research,"run",return_value=("", "Web evidence",(A,))):
            result,mode,rows,qs=i.answer("evaporation","That doesn't follow.",turns,None,lambda:False)
            self.assertIn("remains open",result)
            self.assertTrue(qs)

    def test_resume(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from ancestor import session
        with TemporaryDirectory() as folder:
            p=Path(folder)/"session.json"
            turns=[("Research evaporation",i.render("Explanation","Research synthesis",[A]))]
            session.save(p,turns)
            self.assertEqual(i.Memory.read(session.load(p)).evidence,[A])
            p.write_text('{"format":"ike-chat-1","turns":[[1,"x"]]}')
            with self.assertRaises(ValueError):
                session.load(p)

    def test_targeted_retry(self):
        answers=iter([A.text,B.text])
        prompts=[]
        def draft(prompt):
            prompts.append(prompt)
            return next(answers)
        with patch.object(i,"gather",return_value=([A,B],[],["evaporation","condensation"])):
            body,mode,_,_=i.answer("evaporation and condensation","research",[],draft,lambda:False)
            self.assertEqual(mode,"Research synthesis")
            self.assertIn(B.text,prompts[1])
            self.assertNotIn(A.text,prompts[1])
            self.assertIn("[2]",body)
