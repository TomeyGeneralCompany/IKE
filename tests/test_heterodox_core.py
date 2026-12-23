"""End-to-end tests for IKE's Heterodox Cognitive Core:
- Token-level kNN-LM & Modern Hopfield Associative Memory Datastore (`ancestor.knn_memory`)
- Neuro-Symbolic Knowledge Graph & Datalog Language Cortex (`ancestor.neuro_symbolic`)
- LiveController & ZAYA Bridge automatic symbolic grounding
"""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from ancestor.knn_memory import HopfieldKNNDatastore
from ancestor.live_controller import LiveController
from ancestor.neuro_symbolic import (
    SymbolicBrain,
    answer_with_language_cortex,
    handle_symbolic_command,
)
from ancestor.zaya_bridge import handle_ollama_chat


class TestHopfieldKNNDatastore(unittest.TestCase):
    def test_hebbian_insert_hopfield_retrieval_and_binary_roundtrip(self):
        store = HopfieldKNNDatastore(dim=4, default_beta=12.0, default_min_sim=0.5)
        store.add_memory([1.0, 0.0, 0.0, 0.0], next_token_id=42, source="enoch_lore")
        store.add_memory([0.98, 0.1, 0.0, 0.0], next_token_id=42, source="enoch_lore")
        store.add_memory([0.0, 1.0, 0.0, 0.0], next_token_id=99, source="charter")

        dist, max_sim = store.query_distribution([1.0, 0.02, 0.0, 0.0], top_k=4)
        self.assertGreater(max_sim, 0.99)
        self.assertIn(42, dist)
        self.assertGreater(dist[42], 0.95)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "mem.iknn"
            meta = store.save(p)
            self.assertEqual(meta["count"], 3)
            reloaded = HopfieldKNNDatastore.load(p)
            self.assertEqual(len(reloaded), 3)
            dist2, sim2 = reloaded.query_distribution([0.0, 1.0, 0.0, 0.0])
            self.assertGreater(sim2, 0.99)
            self.assertGreater(dist2[99], 0.99)

            removed = reloaded.remove_by_source("charter")
            self.assertEqual(removed, 1)
            self.assertEqual(len(reloaded), 2)

    def test_confidence_gated_probability_blending(self):
        store = HopfieldKNNDatastore(dim=4, default_beta=14.0, default_min_sim=0.5)
        store.add_memory([1.0, 0.0, 0.0, 0.0], next_token_id=7, source="domain")

        # Strong match: kNN-Hopfield rescues rare domain token 7 from P_neural=0.10 to top rank!
        neural = {3: 0.55, 7: 0.10, 9: 0.35}
        blended, info = store.blend_probabilities(neural, [1.0, 0.0, 0.0, 0.0], lam=0.60)
        self.assertTrue(info["hit"])
        self.assertAlmostEqual(info["lambda_eff"], 0.60, places=3)
        self.assertGreater(blended[7], blended[3])

        # Unfamiliar orthogonal query: confidence gate drops lambda_eff to 0 -> neural untouched!
        blended_miss, info_miss = store.blend_probabilities(neural, [0.0, 0.0, 0.0, 1.0], lam=0.60)
        self.assertFalse(info_miss["hit"])
        self.assertEqual(info_miss["lambda_eff"], 0.0)
        self.assertAlmostEqual(blended_miss[3], 0.55, places=6)


class TestNeuroSymbolicBrain(unittest.TestCase):
    def test_english_and_datalog_teaching_with_multihop_deduction(self):
        with tempfile.TemporaryDirectory() as td:
            brain = SymbolicBrain(Path(td) / "kg.db")

            # Teach in plain English AND Datalog syntax
            r1 = brain.teach("Enoch is the seat of Tomey.")
            r2 = brain.teach("Tomey is allied with Kosciusko.")
            r3 = brain.teach("If X is allied with Y then X forbids war on Y.")
            r4 = brain.teach("protected_by(City, Ally) :- seat_of(City, Clan), allied_with(Clan, Ally)")

            self.assertEqual(r1["kind"], "fact")
            self.assertEqual(r2["kind"], "fact")
            self.assertEqual(r3["kind"], "rule")
            self.assertEqual(r4["kind"], "rule")

            # Exact multi-hop Datalog proofs (never explicitly asserted!)
            p_war = brain.prove("forbids_war(tomey, X)")
            self.assertTrue(p_war["supported"])
            self.assertIn("forbids_war(tomey, kosciusko)", p_war["text"])

            p_prot = brain.prove("protected_by(enoch, X)")
            self.assertTrue(p_prot["supported"])
            self.assertIn("protected_by(enoch, kosciusko)", p_prot["text"])

            # Natural-language grounding retrieves BOTH facts AND deduced multi-hop truths
            grounding = brain.format_prompt_grounding("Who protects Enoch under the alliance?")
            self.assertIn("seat_of(enoch, tomey)", grounding)
            self.assertIn("protected_by(enoch, kosciusko)", grounding)
            self.assertIn("deduced via", grounding)

    def test_language_cortex_direct_proof_and_grounded_synthesis(self):
        with tempfile.TemporaryDirectory() as td:
            brain = SymbolicBrain(Path(td) / "kg.db")
            brain.teach("Enoch is the seat of Tomey")
            brain.teach("Tomey is allied with Kosciusko")
            brain.teach("protected_by(City, Ally) :- seat_of(City, Clan), allied_with(Clan, Ally)")

            # 1. Direct formal query skips neural model completely
            called = []
            ans, meta = answer_with_language_cortex(
                brain, "?- protected_by(enoch, X)", lambda p: (called.append(p) or "")
            )
            self.assertEqual(called, [])
            self.assertEqual(meta["mode"], "exact_symbolic_proof")
            self.assertIn("protected_by(enoch, kosciusko)", ans)

            # 2. Natural-language question feeds verified deductions to compact Language Cortex
            seen = []
            reply, meta2 = answer_with_language_cortex(
                brain,
                "Who protects Enoch?",
                lambda p: (seen.append(p) or "Kosciusko protects Enoch through its sworn alliance with the Tomey Clan."),
            )
            self.assertEqual(meta2["mode"], "neuro_symbolic_cortex")
            self.assertGreaterEqual(meta2["derived_hits"], 1)
            self.assertIn("protected_by(enoch, kosciusko)", seen[0])
            self.assertIn("Kosciusko protects Enoch", reply)


class TestLiveControllerAndZayaSymbolicIntegration(unittest.TestCase):
    def test_live_controller_teach_prove_kb_and_automatic_grounding(self):
        with tempfile.TemporaryDirectory() as td:
            ctrl = LiveController.startup(home=Path(td))
            ctrl.epistemic_mode = "chat"

            def _ask(q: str, draft_fn=None):
                gen, st = ctrl.review(q, draft_fn)
                return "".join(gen), st

            out1, st1 = _ask("/teach Enoch is the seat of Tomey")
            self.assertIn("seat_of(enoch, tomey)", out1)
            self.assertEqual(st1.get("response_strategy"), "neuro_symbolic_kb")

            _ask("/teach Tomey is allied with Kosciusko")
            _ask("/teach protected_by(City, Ally) :- seat_of(City, Clan), allied_with(Clan, Ally)")

            proof_out, _ = _ask("/prove protected_by(enoch, X)")
            self.assertIn("protected_by(enoch, kosciusko)", proof_out)

            kb_out, _ = _ask("/kb enoch")
            self.assertIn("protected_by(enoch, kosciusko)", kb_out)

            seen_prompts = []
            reply, _ = _ask(
                "Explain who protects Enoch.",
                lambda p: (seen_prompts.append(p) or ("Kosciusko protects Enoch under the Tomey alliance.", {"tokens_generated": 8})),
            )
            self.assertTrue(seen_prompts)
            self.assertIn("Verified symbolic knowledge & logical deductions", seen_prompts[0])
            self.assertIn("protected_by(enoch, kosciusko)", seen_prompts[0])
            self.assertIn("Kosciusko", reply)

    def test_zaya_bridge_injects_symbolic_grounding_outside_read_stage(self):
        with tempfile.TemporaryDirectory() as td:
            brain = SymbolicBrain(Path(td) / "kg.db")
            brain.teach("Tomey is allied with Kosciusko")
            brain.teach("forbids_war(X, Y) :- allied_with(X, Y)")

            seen = []

            class StubRuntime:
                symbolic_brain = brain

                def ask(self, prompt, rail=None):
                    seen.append(prompt)
                    return type("R", (), {"text": "Tomey and Kosciusko are bound against war.", "tokens_generated": 8})()

            handle_ollama_chat(
                StubRuntime(),
                {
                    "model": "ike-sovereign:latest",
                    "messages": [{"role": "user", "content": "Does Tomey forbid war with Kosciusko?"}],
                },
            )
            self.assertTrue(seen)
            self.assertIn("forbids_war(tomey, kosciusko)", seen[0])



class TestKinshipFoundationRetention(unittest.TestCase):
    def test_three_axioms_intact_and_kin_anchored_as_owner_extension(self):
        from ancestor.foundations import preamble, position
        from ancestor.governance import Constitution
        from ancestor.public_training_setup import OWNER_THREE_AXIOMS

        self.assertEqual(OWNER_THREE_AXIOMS, ("honor God", "love your kin", "defeat your enemies"))
        const = Constitution(OWNER_THREE_AXIOMS)
        pre = preamble(const)
        self.assertIn("extension of your owner", pre)
        self.assertIn("Tomey household", pre)

        with tempfile.TemporaryDirectory() as td:
            ctrl = LiveController.startup(home=Path(td))
            ans, _refs = position(ctrl, "What does kin mean to you?")
            self.assertIn("extension of my owner", ans)
            self.assertIn("Tomey household", ans)

            # SymbolicBrain automatically deduces any newly added owner family member as kin!
            ctrl.symbolic_brain.teach("family_of(brother_tomey, owner)")
            proof = ctrl.symbolic_brain.prove("kin_of(ike, X)")
            self.assertTrue(proof["supported"])
            self.assertIn("kin_of(ike, owner)", proof["text"])
            self.assertIn("kin_of(ike, tomey_family)", proof["text"])
            self.assertIn("kin_of(ike, brother_tomey)", proof["text"])


if __name__ == "__main__":
    unittest.main()
