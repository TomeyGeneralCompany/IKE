from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ancestor.categorizer import (
    categorize,
    generate_social_response,
    has_order,
    split_clauses,
    tokenize,
)
from ancestor.governance import Constitution
from ancestor.ledger import LearningLedger
from ancestor.live_controller import LiveController
from ancestor.public_training_setup import OWNER_THREE_AXIOMS


class WordOrderAndNegationTests(unittest.TestCase):
    def test_word_order_distinguishes_social_from_substantive(self):
        self.assertEqual(categorize("Good morning").category, "social_greeting")
        self.assertEqual(categorize("Morning traffic is good today").category, "general_statement")

        self.assertEqual(categorize("How are you?").category, "social_checkin")
        self.assertEqual(categorize("How are bridges engineered?").category, "knowledge_question")

        self.assertEqual(categorize("You there?").category, "presence_check")
        self.assertEqual(categorize("There are youtubers making documentaries").category, "general_statement")

        self.assertEqual(categorize("I appreciate the help, thanks a bunch").category, "social_gratitude")
        self.assertEqual(categorize("How does currency appreciate over time?").category, "knowledge_question")

        self.assertEqual(categorize("See you tomorrow!").category, "social_farewell")
        self.assertEqual(categorize("What will the weather be tomorrow?").category, "web_research")

        self.assertEqual(categorize("Who are you?").category, "identity_inquiry")
        self.assertEqual(categorize("Who was Julius Caesar?").category, "knowledge_question")

        self.assertEqual(categorize("What can you help me with?").category, "capability_inquiry")
        self.assertEqual(categorize("Can you help me debug this Python traceback?").category, "coding_technical")

    def test_negation_flips_mood_polarity_in_word_order(self):
        checkin_turns = [("hey", "Good morning. How are you doing?")]

        pos_not_bad = categorize("Not bad at all", checkin_turns)
        self.assertEqual(pos_not_bad.category, "social_mood_positive")
        self.assertIn("Glad", generate_social_response(pos_not_bad, checkin_turns) or "")

        pos_cant_complain = categorize("Can't complain, how about you?", checkin_turns)
        self.assertEqual(pos_cant_complain.category, "social_mood_positive")
        reply = generate_social_response(pos_cant_complain, checkin_turns) or ""
        self.assertIn("Glad", reply)
        self.assertIn("doing well", reply)

        neg_not_great = categorize("Not doing too great today", checkin_turns)
        self.assertEqual(neg_not_great.category, "social_mood_negative")
        self.assertIn("long day", generate_social_response(neg_not_great, checkin_turns) or "")

        neg_wiped = categorize("Honestly I feel completely wiped out")
        self.assertEqual(neg_wiped.category, "social_mood_negative")

        # Negative-sounding adjective inside an external knowledge question stays knowledge_question
        self.assertEqual(categorize("Why was the battle so brutal?").category, "knowledge_question")
        self.assertEqual(categorize("The rough terrain slowed the convoy").category, "general_statement")

    def test_has_order_bounded_gaps_and_tokenization(self):
        toks = tokenize("Can't complain right now")
        ok, _, _ = has_order(toks, "NEGATION", "=complain", max_gap=2)
        self.assertTrue(ok)
        ok_wrong_order, _, _ = has_order(toks, "=complain", "NEGATION", max_gap=2)
        self.assertFalse(ok_wrong_order)


class ClausePrefaceAndAllCategoriesTests(unittest.TestCase):
    def test_social_preface_stripped_before_substantive_tasks(self):
        cases = [
            ("Hey buddy, how are you? Write a Python script to parse JSON files", "coding_technical", "social_checkin", "Write a Python script to parse JSON files"),
            ("Morning Ike! Draft a short thank-you email to my neighbor", "writing_editing", "social_greeting", "Draft a short thank-you email to my neighbor"),
            ("Hey man, what is the latest news on inflation?", "web_research", "social_greeting", "what is the latest news on inflation?"),
            ("Hi, A -> B; B; therefore A", "logic_verification", "social_greeting", "A -> B; B; therefore A"),
            ("Hey Ike, what is 144 divided by 12?", "calculation", "social_greeting", "what is 144 divided by 12?"),
            ("Good morning Ike, /research nuclear fusion", "command_research", "social_greeting", "/research nuclear fusion"),
        ]
        for text, expected_cat, expected_preface, expected_payload in cases:
            with self.subTest(text=text):
                cat = categorize(text)
                self.assertEqual(cat.category, expected_cat)
                self.assertEqual(cat.preface_category, expected_preface)
                self.assertEqual(cat.payload, expected_payload)
                self.assertIsNone(generate_social_response(cat))

    def test_non_social_categories_and_response_plans(self):
        c_code = categorize("Write a Python function to reverse a linked list")
        self.assertEqual(c_code.category, "coding_technical")
        self.assertEqual(c_code.family, "technical")
        self.assertFalse(c_code.response_plan.allow_web)
        self.assertFalse(c_code.response_plan.allow_library)
        self.assertTrue(bool(c_code.response_plan.prompt_directive))

        c_write = categorize("Rewrite this paragraph in a calmer tone")
        self.assertEqual(c_write.category, "writing_editing")
        self.assertEqual(c_write.family, "creative")
        self.assertFalse(c_write.response_plan.allow_web)
        self.assertTrue(bool(c_write.response_plan.prompt_directive))

        c_calc = categorize("What is 25 times 16?")
        self.assertEqual(c_calc.category, "calculation")
        self.assertEqual(c_calc.family, "analytical")
        self.assertFalse(c_calc.response_plan.allow_web)

        c_logic = categorize("Premises: All metals conduct heat. Copper is a metal. Claim: Copper conducts heat.")
        self.assertEqual(c_logic.category, "logic_verification")
        self.assertFalse(c_logic.response_plan.allow_web)

        c_lib = categorize("Quote WORK-001:4")
        self.assertEqual(c_lib.category, "library_excerpt")
        self.assertTrue(c_lib.response_plan.allow_library)
        self.assertFalse(c_lib.response_plan.allow_web)

        c_cmd = categorize("/research solid state batteries")
        self.assertEqual(c_cmd.category, "command_research")
        self.assertTrue(c_cmd.response_plan.allow_web)

        c_help = categorize("Got a quick question for you")
        self.assertEqual(c_help.category, "help_opener")
        self.assertIn("mind", generate_social_response(c_help) or "")

    def test_context_gated_followups_and_acknowledgments(self):
        prior_evidence = [("Why is mercantilism flawed?", "Market prices compare capital uses. [WORK-001:1]")]

        # Context enables follow-up classification
        self.assertEqual(categorize("Where did you get that?", prior_evidence).category, "followup_citation")
        self.assertEqual(categorize("Tell me more about that", prior_evidence).category, "followup_elaborate")
        self.assertEqual(categorize("How does that connect to what I asked?", prior_evidence).category, "followup_challenge")
        self.assertEqual(categorize("how is an engineering document related to the question?", prior_evidence).category, "followup_challenge")
        self.assertEqual(categorize("Makes total sense, got it", prior_evidence).category, "social_acknowledgment")

        # Without context, bare questions are NOT misclassified as contextual follow-ups
        self.assertNotEqual(categorize("Where did you get that?").category, "followup_citation")
        self.assertNotEqual(categorize("Makes total sense, got it").category, "social_acknowledgment")

        # Even WITH context, fresh substantive questions stay knowledge_question
        self.assertEqual(
            categorize("What connects supply and demand in a free market?", prior_evidence).category,
            "knowledge_question",
        )
        self.assertEqual(
            categorize("Does it make sense to invest in bonds?", prior_evidence).category,
            "knowledge_question",
        )

    def test_split_clauses_preserves_logic_arrows(self):
        self.assertEqual(split_clauses("A -> B; B; therefore A"), ["A -> B; B; therefore A"])
        self.assertEqual(split_clauses("Hi, A -> B; B; therefore A"), ["Hi", "A -> B; B; therefore A"])


class ControllerCategorizationIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.c = c = object.__new__(LiveController)
        c.ledger = LearningLedger(Path(self.tmp.name) / "events")
        c.constitution = Constitution(OWNER_THREE_AXIOMS)
        c.digest = c.constitution.digest()
        c.documents = {"WORK-001": "Test work"}
        c.passages = (("WORK-001:EXTRACT-000001", "WORK-001", "A tidal clock measures the movement of water."),)

    def test_unpunctuated_and_compound_calculations(self):
        for text, expected in [
            ("hey hows it going what is 17 times 19?", "323"),
            ("How are you? What is 2+5? What is 6 times 3?", "1. 7\n2. 18"),
            ("hey man what is 12 minus 4 and what is 9 plus 4", "1. 8\n2. 13"),
        ]:
            with self.subTest(text=text):
                chunks, stats = self.c.review(text, None)
                self.assertEqual("".join(chunks), expected)
                self.assertEqual(stats["attempts"], 0)
                self.assertEqual(stats["category"], "calculation")

    def test_keep_second_task_and_quoted_text(self):
        for payload in ['Write a Python function.\nPrint "Hi! How are you?"',
                        "What is inflation? How is it measured?",
                        "What is 2+2? Explain why.", "/pdf https://example.com/file.pdf",
                        "Source: A. Question: A?", "Explain gravity and compare it to magnetism."]:
            with self.subTest(payload=payload):
                self.assertEqual(categorize("hey hows it going " + payload).payload, payload)
        from ancestor.live_controller import calculation_list
        self.assertIsNone(calculation_list("What is 2+2? Explain why."))

    def test_no_accidental_small_talk(self):
        for q in ("How are things made?", "How is it going to work?", "How are you feeling about this?",
                  "How are you going to fix the printer?", "I was wondering why prices rise"):
            with self.subTest(q=q):
                self.assertEqual(categorize(q).category, "knowledge_question")
        q = "How are you going to fix it?"
        self.assertEqual(categorize(q).category, "clarification")
        self.assertEqual(categorize(q, [("The printer jams", "Check the rollers.")]).category,
                         "knowledge_question")

    def test_unclear_turns_do_not_retrieve_or_generate(self):
        self.c.online = True
        with patch("ancestor.evidence.review", side_effect=AssertionError), \
             patch("ancestor.routing.collect", side_effect=AssertionError), \
             patch("ancestor.inquiry.answer", side_effect=AssertionError):
            for text, fragment in [("hmm", "what"), ("what is", "what"),
                                   ("hey hows it going", "doing"),
                                   ("I just got home", "tell me more"),
                                   ("How are you going to fix it?", "which problem")]:
                with self.subTest(text=text):
                    chunks, stats = self.c.review(text, lambda _: self.fail("unexpected generation"))
                    self.assertIn(fragment, "".join(chunks).lower())
                    self.assertFalse(stats["sources"] or stats["web_lookup"] or stats["attempts"])

    def test_controller_records_category_stats_and_ledger_across_turns(self):
        turns: list[tuple[str, str]] = []

        # 1. Social greeting
        chunks, stats = self.c.review("Good morning Ike", None, turns=turns)
        reply1 = "".join(chunks)
        self.assertIn("Good morning", reply1)
        self.assertEqual(stats["category"], "social_greeting")
        self.assertEqual(stats["category_family"], "social")
        self.assertEqual(stats["response_strategy"], "direct_social")
        self.assertEqual(stats["review"], "Conversation")
        turns.append(("Good morning Ike", reply1))

        # 2. Negation-flipped positive mood with reciprocal check-in
        chunks, stats = self.c.review("Not bad at all, how about you?", None, turns=turns)
        reply2 = "".join(chunks)
        self.assertIn("Glad", reply2)
        self.assertIn("doing well", reply2)
        self.assertEqual(stats["category"], "social_mood_positive")
        turns.append(("Not bad at all, how about you?", reply2))

        # 3. Social preface + coding task: skips web lookup, adds coding prompt directive
        self.c.online = True
        seen_prompts: list[str] = []

        def fake_draft(prompt: str):
            seen_prompts.append(prompt)
            return ("```python\ndef add(a, b):\n    return a + b\n```", {"tokens_generated": 12})

        with patch("ancestor.routing.collect") as mock_collect:
            chunks, stats = self.c.review(
                "Hey buddy, write a Python function to add two numbers",
                fake_draft,
                turns=turns,
            )
            reply3 = "".join(chunks)
            mock_collect.assert_not_called()

        self.assertIn("def add", reply3)
        self.assertEqual(stats["category"], "coding_technical")
        self.assertEqual(stats["category_family"], "technical")
        self.assertEqual(stats["response_strategy"], "technical_prompt")
        self.assertTrue(seen_prompts and "runnable code" in seen_prompts[0])
        self.assertNotIn("Hey buddy", seen_prompts[0])
        turns.append(("Hey buddy, write a Python function to add two numbers", reply3))

        # 4. Contextual acknowledgment
        chunks, stats = self.c.review("Makes total sense, got it", None, turns=turns)
        self.assertEqual("".join(chunks), "Sounds good.")
        self.assertEqual(stats["category"], "social_acknowledgment")

        # 5. Ledger captured category metadata for every turn
        entries = self.c.ledger.events()
        self.assertGreaterEqual(len(entries), 4)
        self.assertEqual(entries[-2]["category"], "coding_technical")
        self.assertEqual(entries[-1]["category"], "social_acknowledgment")


if __name__ == "__main__":
    unittest.main()

