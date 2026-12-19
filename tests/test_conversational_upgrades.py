"""Regression tests for synthesis grounding, incremental KV reuse, top-p chat sampling, and conversational training mix."""
from __future__ import annotations

import importlib.util
import json
import threading
import unittest
import urllib.request

from ancestor.base_transfer import (
    CAPABILITY_CODE_PROBES,
    CAPABILITY_ENGLISH_PROBES,
    CAPABILITY_MATH_PROBES,
)
from ancestor.replay import conversational_examples
from ancestor.synthesis import explain, issue
from ancestor.web_ui import IkeWebState, create_server

HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestSynthesisUpgrades(unittest.TestCase):
    def test_clipped_multisentence_draft_keeps_all_complete_sentences(self):
        source = (
            "Prices carry information about scarcity and demand. "
            "Entrepreneurs use those prices to coordinate capital across time. "
            "Suppressing prices hides relative scarcity from producers."
        )
        clipped = (
            "Prices carry information about scarcity and demand. "
            "Entrepreneurs use those prices to coordinate capital across time. "
            "Suppressing prices hides relative"
        )
        from types import SimpleNamespace
        record = SimpleNamespace(key="WORK-001:1", title="Economics — Prices", text=source)
        out = explain("How do prices coordinate production?", [record], lambda _p: clipped, lambda: False, False)
        self.assertIsNotNone(out)
        self.assertIn("Prices carry information about scarcity and demand.", out)
        self.assertIn("Entrepreneurs use those prices to coordinate capital across time.", out)
        self.assertNotIn("hides relative", out)

    def test_grounded_analytical_bridge_passes_and_offtopic_still_fails(self):
        source = (
            "Prices communicate scarcity across buyers and producers. "
            "When ceilings hold prices below market levels, shortages emerge."
        )
        good = (
            "Prices communicate scarcity across buyers and producers. "
            "In practice, holding prices below market levels produces shortages."
        )
        self.assertIsNone(issue(good, source))
        self.assertIsNotNone(issue("Prices are fixed. Penguins swim.", "Prices are fixed."))
        self.assertIsNotNone(issue("Prices rose by 50 percent.", "Prices rose."))
        self.assertIsNotNone(issue("The lamp is not on.", "The lamp is on."))


class TestConversationalTrainingMix(unittest.TestCase):
    def test_conversational_examples_format_and_probe_disjointness(self):
        rows = conversational_examples()
        self.assertGreaterEqual(len(rows), 12)
        ids = [r["source_id"] for r in rows]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(any("Conversation so far:" in r["instruction"] and "Current question:" in r["instruction"] for r in rows))
        self.assertTrue(any("\n\n" in r["response"] for r in rows))

        probes = {
            p["prompt"].strip().casefold()
            for p in (*CAPABILITY_CODE_PROBES, *CAPABILITY_MATH_PROBES, *CAPABILITY_ENGLISH_PROBES)
        }
        for row in rows:
            self.assertEqual(row["kind"], "qa")
            self.assertNotIn(row["instruction"].strip().casefold(), probes)


class TestWebUIRailForwarding(unittest.TestCase):
    def test_api_chat_forwards_valid_rail_and_ignores_unknown(self):
        seen = []

        class _CaptureRuntime:
            _prefix_tokens = 2

            class model:
                class config:
                    num_hidden_layers = 4
                    hidden_size = 64
                    intermediate_size = 128
                    num_attention_heads = 4
                    num_key_value_heads = 2

            def stream(self, prompt: str, rail=None):
                seen.append((prompt, rail))
                return iter(["ok"]), {"tokens_generated": 1, "stopped_by": "eos"}

        state = IkeWebState(runtime=_CaptureRuntime(), model_label="test.ike", int8=False)
        server = create_server(state, host="127.0.0.1", port=0)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            for payload in ({"prompt": "Hello", "rail": "chat"}, {"prompt": "Hello", "rail": "bogus"}):
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/chat",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as r:
                    self.assertEqual(r.status, 200)
                    r.read()
        finally:
            server.shutdown()
            server.server_close()

        self.assertEqual(seen, [("Hello", "chat"), ("Hello", None)])


@unittest.skipUnless(HAS_TORCH, "requires torch")
class TestIncrementalKVCacheAndSampling(unittest.TestCase):
    def _tiny_runtime(self, *, use_prefix_cache: bool = True):
        import torch
        from ancestor.father_son import FatherSonRuntime
        from ancestor.native_engine import SovereignConfig, SovereignLM
        from ancestor.tokenizer import ByteBPE

        torch.manual_seed(42)
        tok = ByteBPE.train(["hello world Conversation so far: User: IKE: Current question: compare prices and value"])
        cfg = SovereignConfig(
            vocab_size=tok.vocab_size,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=512,
        )
        model = SovereignLM(cfg).eval()
        return FatherSonRuntime(model, tok, max_seq_len=512, use_prefix_cache=use_prefix_cache)

    def test_rail_routing_and_budgets(self):
        from ancestor.father_son import DEFAULT_RAILS

        rt = self._tiny_runtime()
        self.assertIn("chat", DEFAULT_RAILS)
        self.assertGreater(DEFAULT_RAILS["chat"].temperature, 0.0)
        self.assertLess(DEFAULT_RAILS["chat"].top_p, 1.0)
        self.assertGreaterEqual(DEFAULT_RAILS["direct"].max_new_tokens, 280)
        self.assertGreaterEqual(DEFAULT_RAILS["deep"].max_new_tokens, 480)
        self.assertEqual(rt.select_rail("Hello").name, "direct")
        self.assertEqual(rt.select_rail("Compare Austrian and Chicago price theory").name, "deep")
        self.assertEqual(rt.select_rail("Walk me through debugging memory leaks").name, "deep")
        self.assertEqual(rt.select_rail("Write a 3-sentence paragraph explaining how a compass works.").name, "direct")
        self.assertEqual(rt.select_rail("Give only the number: 4 plus 5 equals").name, "concise")
        self.assertEqual(rt.select_rail("Write a Python function add(a, b)").name, "code")

    def test_multiturn_incremental_kv_reuse_matches_uncached_exactly(self):
        from ancestor.father_son import RailSpec, conversation_prompt

        cached = self._tiny_runtime(use_prefix_cache=True)
        uncached = self._tiny_runtime(use_prefix_cache=False)
        uncached.model.load_state_dict(cached.model.state_dict())

        spec = RailSpec(name="direct", max_new_tokens=10, temperature=0.0, repetition_penalty=1.0)
        turns = [("What are prices?", "Prices convey scarcity.")]

        # Turn 2 populates the Conversation so far prefix in KV cache.
        p2, _ = conversation_prompt(cached, "Why do ceilings fail?", turns, mode=spec)
        r2_cached = cached.ask(p2, rail=spec)
        r2_uncached = uncached.ask(p2, rail=spec)
        self.assertEqual(r2_cached.text, r2_uncached.text)
        self.assertEqual(r2_cached.kv_reused_tokens, cached._prefix_tokens)

        # Turn 3 shares the entire Turn 1 + prefix history with Turn 2's KV cache!
        turns.append(("Why do ceilings fail?", r2_cached.text or "Shortages appear."))
        p3, _ = conversation_prompt(cached, "What happens next?", turns, mode=spec)
        r3_cached = cached.ask(p3, rail=spec)
        r3_uncached = uncached.ask(p3, rail=spec)
        self.assertEqual(r3_cached.text, r3_uncached.text)
        self.assertGreater(r3_cached.kv_reused_tokens, cached._prefix_tokens)

    def test_continuation_window_reuses_entire_previous_kv_and_matches_uncached(self):
        from ancestor.father_son import RailSpec

        cached = self._tiny_runtime(use_prefix_cache=True)
        uncached = self._tiny_runtime(use_prefix_cache=False)
        uncached.model.load_state_dict(cached.model.state_dict())

        spec = RailSpec(name="direct", max_new_tokens=6, temperature=0.0, repetition_penalty=1.0)
        it1, st1 = cached._stream_once("Explain trade", spec)
        first = "".join(it1)
        self.assertEqual(st1["kv_reused_tokens"], cached._prefix_tokens)

        it2_c, st2_c = cached._stream_once("Explain trade", spec, previous=first)
        second_c = "".join(it2_c)
        it2_u, _ = uncached._stream_once("Explain trade", spec, previous=first)
        second_u = "".join(it2_u)
        self.assertEqual(second_c, second_u)
        self.assertGreater(st2_c["kv_reused_tokens"], cached._prefix_tokens)

    def test_top_p_nucleus_sampling_filters_tail(self):
        import torch
        from ancestor.native_engine import _sample_next_token

        logits = torch.full((1, 1, 16), -10.0)
        logits[0, 0, 3] = 5.0
        logits[0, 0, 7] = 4.0
        torch.manual_seed(0)
        picks = {
            _sample_next_token(logits, [], temperature=0.8, top_p=0.9, repetition_penalty=1.0)
            for _ in range(30)
        }
        self.assertTrue(picks.issubset({3, 7}))

        # End-to-end chat rail generation runs cleanly with temperature + top_p.
        rt = self._tiny_runtime()
        resp = rt.ask("Hello there", rail="chat")
        self.assertEqual(resp.rail, "chat")
        self.assertGreaterEqual(resp.tokens_generated, 0)


if __name__ == "__main__":
    unittest.main()
