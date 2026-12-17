"""Exercise conversation sequences through the live controller with no language model."""
import unittest
from unittest.mock import patch
import test_live_controller as fixtures
from ancestor.turn_plan import independent


class TurnPlanTests(unittest.TestCase):

    def setUp(self):
        fixtures.ReviewTests.setUp(self)
        self.turns = []

    def ask(self, q):
        stream, self.stats = self.c.review(q, None, turns=self.turns)
        result = "".join(stream)
        self.turns.append((q, result))
        self.assertEqual(self.stats["attempts"], 0)
        return result

    def test_interruption_and_recomputed_chain(self):
        self.assertEqual(self.ask("Hey what's 17 times 19?"), "323")
        self.ask("thanks")
        self.assertEqual(self.ask("now add 5"), "328")
        self.assertEqual(self.ask("multiply that by 2"), "656")
        self.assertEqual(self.ask("what's that minus 4?"), "652")
        self.assertIn("656 - 4 = 652", self.ask("why?"))

    def test_correction(self):
        self.ask("What is 17 times 19?")
        self.assertEqual(self.ask("No, I meant 18 instead of 17"), "342")
        self.assertEqual(self.ask("then add 2"), "344")
        self.ask("What is 5 times 5?")
        self.assertIn("Which number", self.ask("use 6 instead of 5"))

    def test_no_guessing(self):
        for previous in [("Write a poem", "123"), ("what is 5+2", "72"), ("add 5", "20")]:
            self.turns = [previous]
            self.assertIn("Which calculation", self.ask("now add 1"))
        self.turns = []
        self.assertIn("Which items", self.ask("the second one"))

    def test_mixed_tasks_and_recall(self):
        answer = self.ask("What's 12 times 3? And who are you?")
        self.assertIn("1. 36", answer)
        self.assertIn("2. I’m IKE", answer)
        self.assertEqual(len(self.c.ledger.events()), 1)
        self.assertEqual(self.stats["tasks"], ["calculation", "identity_inquiry"])
        self.ask("thanks")
        self.assertIn("I’m IKE", self.ask("What was the second one?"))

    def test_two_social_requests(self):
        answer = self.ask("Hey hows it going? What's your name and what can you do?")
        self.assertIn("I’m IKE", answer)
        self.assertIn("I can", answer)

    def test_protected_content(self):
        for q in ['Translate "who are you and what is 1+2?"', "Source: X. Question: Who are you?",
                  "What is 1+2? Explain why.", "What is a clock? Where is Pluto?",
                  "Write a function and calculate 4+5", "/research ice and who are you?"]:
            self.assertFalse(independent(q), q)

    def test_clarification_both_orders(self):
        self.c.online = True
        with patch("ancestor.routing.collect", side_effect=AssertionError), patch("ancestor.inquiry.answer", side_effect=AssertionError):
            for first, second in [("what is", "a tidal clock"), ("tidal clock", "explain it")]:
                self.turns = []
                self.ask(first)
                self.assertIn("movement of water", self.ask(second))
                self.assertTrue(self.stats["resolved_clarification"])
                self.assertFalse(self.stats["web_lookup"])

    def test_new_question_overrides_previous_context(self):
        self.ask("what is")
        self.assertIn("doing", self.ask("how are you?"))
        self.assertIn("Reformed Protestant", self.ask("what do you believe?"))

    def test_resume_after_gratitude(self):
        from ancestor.dialogue import followup
        topic = ("Explain prices", "Market prices [WORK-001:1]")
        self.assertEqual(followup("elaborate", [topic, ("thanks","Anytime.")])[1], topic[0])

    def test_cancelled(self):
        stream, _ = self.c.review("What is 3+4? Who are you?", None, cancelled=lambda:True)
        self.assertEqual(list(stream), [])
        self.assertEqual(list(self.c.ledger.events()), [])


