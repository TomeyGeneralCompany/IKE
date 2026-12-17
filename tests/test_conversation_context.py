"""Behavioral tests for indirect requests and cross-topic recall."""
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
import test_live_controller as fixtures
from ancestor import inquiry, session, turn_plan
from ancestor.evidence import Record


class ConversationContextTests(unittest.TestCase):
    def setUp(self):
        fixtures.ReviewTests.setUp(self)
        self.c.online = True
        self.turns = []
        for target in ("ancestor.routing.collect", "ancestor.research.run", "ancestor.inquiry.gather"):
            guard = patch(target, side_effect=AssertionError("unexpected web access"))
            guard.start()
            self.addCleanup(guard.stop)

    def ask(self, text):
        stream, self.stats = self.c.review(text, None, turns=self.turns)
        answer = "".join(stream)
        self.assertFalse(self.stats["attempts"])
        self.turns.append((text, answer))
        return answer

    def test_indirect_requests(self):
        for q in ("I'd like to know what is 17 times 19", "Would you mind calculating 17 times 19?",
                  "Any chance you could calculate 17 times 19?", "It would help if you could calculate 17 times 19"):
            with self.subTest(q=q):
                self.assertEqual(self.ask(q), "323")
        self.assertIn("Reformed Protestant", self.ask("I was wondering what you believe"))
        self.assertIn("Reformed Protestant", self.ask("Could you tell me what your worldview is?"))
        self.assertIn("movement of water", self.ask("I don't understand a tidal clock"))

    def test_keep_openers_and_commands(self):
        for q in ("Can you help me?", "Could you /research my account?", "Would you mind not writing code?",
                  'Translate "would you mind calculating 1+2?"'):
            self.assertEqual(turn_plan.direct_request(q), q)
        self.assertEqual(self.ask("Can you help me?"), "Of course. What’s on your mind?")

    def test_long_history_and_saved_session(self):
        self.turns = [("What is a tidal clock?", "The first answer. [WORK-001:1]")]
        self.turns.extend((f"What is 1+{i}?", str(1+i)) for i in range(60))
        with TemporaryDirectory() as d:
            f = Path(d)/"history.json"
            session.save(f, self.turns)
            self.turns = session.load(f)
        self.assertEqual(self.ask("What did we say about tidal clocks?"), self.turns[0][1])
        self.ask("thanks")
        self.assertIn("movement of water", self.ask("elaborate"))
        self.assertTrue(self.stats["resumed_topic"])
        self.assertNotIn("tidal clock", str(self.c.ledger.events()).lower())

    def test_ambiguous_topic_and_selection(self):
        self.turns = [("Describe clock design", "First answer"), ("Explain clock repair", "Second answer")]
        choices = self.ask("Back to the clock")
        self.assertIn("1. Explain clock repair", choices)
        self.assertIn("2. Describe clock design", choices)
        self.assertEqual(self.ask("the second one"), "First answer")

    def test_match_user_question_only(self):
        self.turns = [("What is a calendar?", "A calendar is unlike a tidal clock.")]
        self.assertIn("Which earlier question", self.ask("back to the tidal clock"))
        self.turns = []
        self.assertIn("Which earlier question", self.ask("What did we say about calendars?"))

    def test_named_sources(self):
        self.turns = [("Describe a tidal clock", "The answer. [WORK-001:1]"), ("2+2", "4")]
        self.assertEqual(self.ask("Back to tidal clock, sources?"), "[WORK-001:1]")

    def test_implicit_shortening(self):
        self.turns = [("Describe a tidal clock", "A tidal clock tracks the tides. More details here. [WORK-001:1]")]
        self.ask("thanks")
        self.assertEqual(self.ask("That's too long"), "A tidal clock tracks the tides. [WORK-001:1]")

    def test_archived_sources_keep_offline_flag(self):
        record = Record("0123456789abcdef · paragraph 2","Title\nhttps://example.org/doc\n2026\n/tmp/copy.pdf",
                        "Evaporation converts liquid water into vapor.")
        answer = inquiry.render("Earlier result","Research synthesis",(record,))
        turns = [("/offline Look up evaporation", answer)]
        self.assertTrue(inquiry.Memory.read(turns).offline)
        self.assertFalse(inquiry.answer("evaporation","Elaborate",turns,None,lambda:False)[3])

    def test_github_history_is_scoped_and_chronological(self):
        import json
        from ancestor.github_chat import messages
        user = {"id": 7, "login": "user"}
        rows = []
        for i in range(105):
            author = user if i != 102 else {"id": 9, "login":"someone-else"}
            rows.append({"id":2*i, "user":author, "body":f"/ike q{i}"})
            rows.append({"id":2*i+1, "user":{"id":99,"login":"github-actions[bot]"},
                         "body":f"<!-- ike:{2*i} -->\n<pre>reply{i}</pre>"})
        with patch.object(Path, "read_text", return_value=json.dumps(rows)):
            history, _ = messages("issue_comment", {"comment":{"id":208,"body":"/ike next","user":user}})
        self.assertEqual(len(history), 96)
        self.assertEqual(history[-1], ("q103","reply103"))
        self.assertNotIn(("q102","reply102"), history)
        self.assertNotIn(("q104","reply104"), history)
