import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from ancestor.live_controller import LiveController, deduction, calculation
from ancestor.ledger import LearningLedger
from ancestor.governance import Constitution
from ancestor.public_training_setup import OWNER_THREE_AXIOMS


class ReviewTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.c = c = object.__new__(LiveController)
        c.ledger = LearningLedger(Path(temp.name) / "events")
        c.constitution = Constitution(OWNER_THREE_AXIOMS)
        c.digest = c.constitution.digest()
        c.documents = {"WORK-001": "Test work"}
        self.sentence = "A tidal clock measures the movement of water."
        c.passages = (("WORK-001:EXTRACT-000001", "WORK-001", self.sentence),)

    def run_chat(self, question, *answers):
        draft = Mock(side_effect=[(a, {"tokens_generated": 2}) for a in answers])
        replies, metrics = self.c.review(question, draft)
        text = list(replies)
        self.assertEqual(len(text), 1)
        self.assertEqual(len(self.c.ledger.events()), 1)
        self.assertEqual(draft.call_count, len(answers))
        return text[0], metrics

    def test_no_leak(self):
        text, stats = self.run_chat("Quote the tidal clock", "fabricated", self.sentence)
        self.assertNotIn("fabricated", text)
        self.assertIn(self.sentence, text)
        self.assertIn("WORK-001:EXTRACT-000001", text)
        self.assertEqual(stats["attempts"], 2)

    def test_source_fallback(self):
        text, stats = self.run_chat("cite WORK-001", "wrong", "wrong again")
        self.assertIn(self.sentence, text)
        self.assertIn("fallback", stats["review"])
        self.assertNotIn(self.sentence, str(self.c.ledger.events()))

    def test_missing(self):
        self.assertIn("couldn't locate", self.run_chat("cite WORK-999")[0])

    def test_unsupported(self):
        text, stats = self.run_chat("Who wrote this?", "According to Smith", "https://fake.invalid")
        self.assertEqual(stats["review"], "Withheld")
        self.assertNotIn("fake", text)

    def test_math(self):
        self.assertEqual(self.run_chat("Give only the number: what is 17 times 19?", "4", "3")[0], "323")
        self.assertIsNone(calculation("2 + 3 * 4"))

    def test_logic(self):
        self.assertIn("does not follow", self.run_chat("A -> B; B; therefore A")[0])
        self.assertIn("A → B → C", deduction("If A then B. B -> C. A. Therefore C."))
        self.assertIsNone(deduction("If A or B then C; A; therefore C"))

    def test_cancel(self):
        replies, _ = self.c.review("Hi", None, lambda: True)
        self.assertEqual(list(replies), [])

    def test_governance(self):
        self.c.digest = "changed"
        with self.assertRaises(ValueError):
            list(self.c.review("Hi", None)[0])

    def test_runtime(self):
        import importlib.util
        if importlib.util.find_spec("torch") is None:
            self.skipTest("requires torch")
        from ancestor.father_son import FatherSonRuntime
        tok = Mock()
        tok.encode.side_effect = lambda s, **kw: list(s)
        runtime = FatherSonRuntime(Mock(), tok, controller=self.c, use_prefix_cache=False)
        runtime._stream_once = Mock(side_effect=[
            ((s for s in ["2 + 2 = 6"]), {"tokens_generated": 4}),
            ((s for s in ["2 + 2 = 4"]), {"tokens_generated": 4})])
        stream, stats = runtime.stream("old question\ncurrent", question="explain addition")
        self.assertEqual(list(stream), ["2 + 2 = 4"])
        self.assertEqual(stats["attempts"], 2)
        self.assertEqual(stats["review"], "Unverified draft")

    def test_wrapped_lines(self):
        self.c.passages = (("one", "WORK-001", "A tidal clock measures"),
                           ("two", "WORK-001", "the movement of water."))
        key, _, text = self.c.search("quote the tidal clock")
        self.assertEqual(text, self.sentence)
        self.assertEqual(key, "one to two")
