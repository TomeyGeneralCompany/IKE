"""Tests for zero-retraining CPU inference boosts (DoLa, Prompt-Lookup, /think, /code)."""
from __future__ import annotations

import importlib.util
import unittest

from ancestor.inference_boost import (
    best_of_n_select,
    extract_python_code,
    run_deliberation,
    score_candidate_answer,
    verify_and_repair_python,
)
from ancestor.live_controller import LiveController

HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestExtractPythonCode(unittest.TestCase):
    def test_extracts_fenced_python(self):
        raw = "Here is the script:\n```python\nx = 2 + 2\nprint(x)\n```\nDone."
        self.assertEqual(extract_python_code(raw), "x = 2 + 2\nprint(x)")

    def test_extracts_bare_python(self):
        raw = "def square(n):\n    return n * n\nprint(square(5))"
        self.assertEqual(extract_python_code(raw), raw)

    def test_ignores_plain_prose(self):
        self.assertEqual(extract_python_code("The weather is mild today."), "")


class TestVerifyAndRepairPython(unittest.TestCase):
    def test_valid_code_passes_without_repair(self):
        called = []
        reply, meta = verify_and_repair_python(
            "compute sum",
            "```python\nprint(sum([1, 2, 3, 4]))\n```",
            lambda p: (called.append(p) or ""),
        )
        self.assertTrue(meta["checked"])
        self.assertTrue(meta["passed"])
        self.assertEqual(meta["repairs"], 0)
        self.assertEqual(called, [])
        self.assertIn("sum", reply)

    def test_repairs_syntax_error_with_exact_feedback(self):
        prompts = []

        def fake_gen(prompt: str) -> str:
            prompts.append(prompt)
            return "```python\ndef double(n):\n    return n * 2\nprint(double(6))\n```"

        broken = "```python\ndef double(n)\n    return n * 2\n```"
        repaired, meta = verify_and_repair_python("double a number", broken, fake_gen, max_repairs=1)
        self.assertTrue(meta["checked"])
        self.assertTrue(meta["passed"])
        self.assertEqual(meta["repairs"], 1)
        self.assertEqual(len(prompts), 1)
        self.assertIn("SyntaxError", prompts[0])
        self.assertIn("def double(n):", repaired)

    def test_repairs_runtime_exception(self):
        prompts = []

        def fake_gen(prompt: str) -> str:
            prompts.append(prompt)
            return "```python\nnums = [10, 20, 30]\nprint(sum(nums) / len(nums))\n```"

        broken = "```python\nnums = []\nprint(sum(nums) / len(nums))\n```"
        _, meta = verify_and_repair_python("average list", broken, fake_gen, max_repairs=1)
        self.assertTrue(meta["passed"])
        self.assertEqual(meta["repairs"], 1)
        self.assertIn("ZeroDivisionError", prompts[0])

    def test_non_code_returns_untouched(self):
        reply, meta = verify_and_repair_python("explain", "Just plain text.", lambda p: "")
        self.assertFalse(meta["checked"])
        self.assertFalse(meta["passed"])
        self.assertEqual(reply, "Just plain text.")


class TestCandidateScoring(unittest.TestCase):
    def test_prefers_complete_grounded_answer_over_truncated(self):
        q = "How does physical core pinning improve CPU token speed?"
        good = (
            "Physical core pinning keeps PyTorch threads on real CPU cores instead of "
            "hyper-threaded siblings, reducing cache contention and improving token speed."
        )
        truncated = "Physical core pinning keeps PyTorch threads on real CPU cores instead of"
        self.assertGreater(
            score_candidate_answer(q, good),
            score_candidate_answer(q, truncated),
        )
        self.assertEqual(best_of_n_select(q, [truncated, good]), good)

    def test_penalizes_repetition_loops_and_boilerplate(self):
        q = "Summarize the charter terms."
        clean = "The charter traded heirloom seeds for one full year of coal output between both houses."
        loop = "The charter terms are good and the charter terms are good and the charter terms are good and the charter terms are good."
        refusal = "As an AI, I cannot verify the charter terms because I don't have access to them."
        self.assertGreater(score_candidate_answer(q, clean), score_candidate_answer(q, loop))
        self.assertGreater(score_candidate_answer(q, clean), score_candidate_answer(q, refusal))


class TestRunDeliberation(unittest.TestCase):
    def test_three_pass_deliberation_with_math_verification(self):
        prompts = []
        outputs = [
            "1. Verify 144 * 25.\n2. Explain the factor split.\n3. State the result clearly.",
            "Multiplying 144 by 25 gives 3600 because 144 divided by 4 is 36 and 36 times 100 is 3600.",
            "144 * 25 equals 3600. Dividing 144 by 4 gives 36, and multiplying 36 by 100 yields 3600 directly.",
        ]

        def fake_gen(prompt: str) -> str:
            prompts.append(prompt)
            return outputs[len(prompts) - 1]

        answer, meta = run_deliberation("What is 144 * 25?", fake_gen)
        self.assertEqual(len(prompts), 3)
        self.assertIn("144 * 25 = 3600", meta["math_notes"])
        self.assertIn("144 * 25 = 3600", prompts[0])
        self.assertIn("3600", answer)

    def test_best_of_n_preserves_better_draft_over_bad_polish(self):
        outputs = [
            "1. Define DoLa.\n2. Contrast layers.\n3. Summarize benefit.",
            "DoLa contrasts final layer logits against an intermediate layer so factual tokens rank higher with zero extra weights.",
            "DoLa contrasts final layer logits against",  # truncated bad polish
        ]
        idx = [0]

        def fake_gen(_prompt: str) -> str:
            res = outputs[idx[0]]
            idx[0] += 1
            return res

        answer, _meta = run_deliberation("How does DoLa improve factual recall?", fake_gen)
        self.assertTrue(answer.endswith("zero extra weights."))

    def test_deliberation_auto_repairs_embedded_python(self):
        outputs = [
            "1. Write fibonacci helper.\n2. Print fib(6).",
            "```python\ndef fib(n)\n    return n if n < 2 else fib(n-1) + fib(n-2)\n```",
            "```python\ndef fib(n)\n    return n if n < 2 else fib(n-1) + fib(n-2)\n```",
            "```python\ndef fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)\nprint(fib(6))\n```",
        ]
        idx = [0]

        def fake_gen(_prompt: str) -> str:
            res = outputs[idx[0]]
            idx[0] += 1
            return res

        answer, meta = run_deliberation("Write a Python fibonacci function.", fake_gen)
        self.assertTrue(meta["code_verification"]["passed"])
        self.assertEqual(meta["code_verification"]["repairs"], 1)
        self.assertIn("def fib(n):", answer)


class TestLiveControllerBoostCommands(unittest.TestCase):
    def test_think_command_runs_deliberation(self):
        from pathlib import Path
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            ctrl = LiveController.startup(home=Path(td))
            calls = [
                ("1. Step one.\n2. Step two.", {"tokens_generated": 8}),
                ("The local bridge runs on loopback port 11435 with strict JSON rails.", {"tokens_generated": 14}),
                ("The local IKE bridge runs on 127.0.0.1:11435 using strict JSON schema rails.", {"tokens_generated": 16}),
            ]
            i = [0]

            def draft(_prompt: str):
                res = calls[i[0]]
                i[0] += 1
                return res

            gen, stats = ctrl.review("/think How does the local IKE bridge work?", draft)
            reply = "".join(gen)
            self.assertIn("11435", reply)
            self.assertEqual(stats.get("response_strategy"), "test_time_deliberation")
            self.assertEqual(stats.get("attempts"), 3)
            self.assertEqual(stats.get("tokens_generated"), 38)

    def test_code_command_verifies_and_repairs(self):
        from pathlib import Path
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            ctrl = LiveController.startup(home=Path(td))
            calls = [
                ("```python\nprint(1 / 0)\n```", {"tokens_generated": 6}),
                ("```python\nprint(10 // 2)\n```", {"tokens_generated": 7}),
            ]
            i = [0]

            def draft(_prompt: str):
                res = calls[i[0]]
                i[0] += 1
                return res

            gen, stats = ctrl.review("/code divide ten by two", draft)
            reply = "".join(gen)
            self.assertIn("10 // 2", reply)
            self.assertEqual(stats.get("response_strategy"), "sandbox_code_repair")
            self.assertEqual(stats.get("attempts"), 2)
            self.assertEqual(stats.get("tokens_generated"), 13)


@unittest.skipUnless(HAS_TORCH, "requires torch")
class TestRailSpecDefaults(unittest.TestCase):
    def test_default_rails_enable_cpu_boosts(self):
        from ancestor.father_son import DEFAULT_RAILS
        self.assertGreater(DEFAULT_RAILS["direct"].dola_alpha, 0.0)
        self.assertTrue(DEFAULT_RAILS["direct"].prompt_lookup)
        self.assertGreater(DEFAULT_RAILS["deep"].dola_alpha, 0.0)
        self.assertTrue(DEFAULT_RAILS["deep"].prompt_lookup)
        self.assertTrue(DEFAULT_RAILS["code"].prompt_lookup)
        self.assertGreater(DEFAULT_RAILS["chat"].dola_alpha, 0.0)
        self.assertGreater(DEFAULT_RAILS["agent"].dola_alpha, 0.0)

    def test_custom_railspec_preserves_zero_defaults(self):
        from ancestor.father_son import RailSpec
        custom = RailSpec("custom", "sys", 0.0, 1.0, 40, 1.0, 64, ())
        self.assertEqual(custom.dola_alpha, 0.0)
        self.assertFalse(custom.prompt_lookup)


@unittest.skipUnless(HAS_TORCH, "requires torch")
class TestNativeEngineDoLaAndPromptLookup(unittest.TestCase):
    def test_prompt_lookup_draft_matches_latest_ngram(self):
        from ancestor.native_engine import find_prompt_lookup_draft

        history = [10, 20, 30, 40, 50, 60, 70, 20, 30]
        draft = find_prompt_lookup_draft(history, max_draft=4)
        self.assertEqual(draft, [40, 50, 60, 70])

    def test_dola_and_prompt_lookup_greedy_equivalence(self):
        import torch
        from ancestor.native_engine import LMConfig, SovereignLM, stream_generate

        torch.manual_seed(0)
        cfg = LMConfig(vocab_size=64, n_layers=4, d_model=32, n_heads=4, n_kv_heads=2, d_ff=64, max_seq_len=64)
        model = SovereignLM(cfg).eval()

        class DummyTok:
            def __init__(self):
                self.eos_id = 1

            def encode(self, _text):
                return [5, 6, 7, 8, 9, 5, 6]

            def decode(self, ids):
                return " ".join(str(i) for i in ids)

        tok = DummyTok()
        out_plain = "".join(stream_generate(model, tok, "x", max_new_tokens=8, temperature=0.0, prompt_lookup=False))
        out_pld = "".join(stream_generate(model, tok, "x", max_new_tokens=8, temperature=0.0, prompt_lookup=True))
        self.assertEqual(out_plain, out_pld)

        # DoLa forward pass produces valid logits shape
        idx = torch.tensor([[5, 6, 7, 8]], dtype=torch.long)
        logits, _ = model.forward(idx, dola_layer=2, dola_alpha=0.25)
        self.assertEqual(tuple(logits.shape), (1, 4, 64))


if __name__ == "__main__":
    unittest.main()
