"""Paraphrase recall, ambiguity and near misses in the live routing path."""
import unittest
from unittest.mock import Mock
import test_live_controller as fixtures
from ancestor.context import ContextBuilder
from ancestor.topic_memory import find, WordSimilarity


class TopicMemoryTests(unittest.TestCase):
    def setUp(self):
        fixtures.ReviewTests.setUp(self)
        self.c.online = True

    def ask(self, text, history):
        draft = Mock(side_effect=AssertionError("unexpected generation"))
        stream, stats = self.c.review(text, draft, turns=history)
        answer = "".join(stream)
        draft.assert_not_called()
        self.assertFalse(stats["web_lookup"] or stats["search_count"])
        history.append((text, answer))
        return answer

    def test_disjoint_english_phrasing(self):
        pairs = [
            ("How can a firm lower expenses?", "cutting business costs"),
            ("What causes inflation?", "money buying less"),
            ("How do interest rates work?", "cost of borrowing"),
            ("Explain sola fide", "justification through faith alone"),
            ("Describe private ownership", "private property"),
            ("Why is unemployment rising?", "joblessness"),
            ("How can I reduce CPU latency?", "decreasing processor response time"),
            ("How do I troubleshoot an application?", "debugging software"),
            ("Tell me about automobile repairs", "fixing cars"),
            ("Describe photosynthesis", "plants making food from sunlight"),
            ("How do I buy a company?", "acquiring a firm"),
            ("What do you believe?", "guiding principles"),
        ]
        history = [(q, f"answer {i}") for i,(q,_) in enumerate(pairs)]
        history += [(f"Calculate {i}+1", str(i+1)) for i in range(65)]
        for i, (_,subject) in enumerate(pairs):
            with self.subTest(subject=subject):
                self.assertEqual(self.ask("What did we say about "+subject+"?", history.copy()), f"answer {i}")

    def test_opposite_direction_and_numbers(self):
        for q,topic in [("How to increase revenue", "decreasing sales revenue"),
                        ("Explain inflation", "falling prices"),
                        ("Alice paid Bob", "Bob paying Alice"),
                        ("Alice bought Bob", "Bob acquiring Alice"),
                        ("Company expenses for 2024", "business costs for 2025"),
                        ("Explain 1.5 percent", "1.6 percent"),
                        ("Why not buy a home?", "purchasing a house"),
                        ("How to uninstall software", "installing a program")]:
            with self.subTest(q=q):
                self.assertEqual(find(topic, [(q,"wrong")], lambda *_:[.99]).rows, [])
        self.assertTrue(ContextBuilder.topic_matches("Bob was hired by Alice", [("Alice employed Bob", "yes")]))

    def test_preserve_choice_and_source_intent(self):
        history = [("Explain mortgage terms", "Terms [WORK-002:2]"),
                   ("Explain mortgage fees", "Fees [WORK-001:1]")]
        self.assertIn("Which earlier", self.ask("Back to home loan, sources?", history))
        self.assertEqual(self.ask("second", history), "[WORK-002:2]")

    def test_tentative_never_auto_answers(self):
        self.c.word_similarity = Mock(return_value=[.65])
        history = [("Describe rainfall", "Earlier answer")]
        self.assertIn("Did you mean", self.ask("Back to precipitation", history))
        self.assertEqual(self.ask("yes", history), "Earlier answer")
        self.assertIn("What else", self.ask("no", history[:-1]))

    def test_ignore_incidental_answer_words_and_low_scores(self):
        history = [("Describe gardening", "Interest rates and inflation")]
        self.assertFalse(find("cost of borrowing", history, lambda *_:[.15]).rows)

    def test_actual_tensor_alignment(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch unavailable")
        tokenizer = Mock()
        ids = {" rain":[0], " precipitation":[1,2], " temperature":[3]}
        tokenizer.encode.side_effect = lambda word, **kwargs: ids[word]
        table = torch.tensor([[1.,0.],[1.,0.],[1.,0.],[0.,1.]])
        score = WordSimilarity(tokenizer, table)
        self.assertEqual(score(("rain",), [("precipitation",),("temperature",)]), [1.,0.])
