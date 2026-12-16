"""Tests for zero-HuggingFace SovereignLM, .ike binary format, structural surgery & Father-Son runtime."""

from __future__ import annotations

import json
from pathlib import Path
import re
import struct
import tempfile
import unittest

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_minimal_bpe_tokenizer_dict() -> dict:
    """Build a valid Byte-Level BPE tokenizer.json dict for pure-Python SovereignTokenizer tests."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = dict(zip(bs, [chr(c) for c in cs]))
    vocab = {b2u[b]: b for b in range(256)}
    merges = ["h e", "he l", "hel l", "hell o", "Ġ w", "Ġw o", "Ġwo r", "Ġwor l", "Ġworl d"]
    next_id = 256
    for m in merges:
        a, b = m.split(" ")
        vocab[a + b] = next_id
        next_id += 1
    return {
        "version": "1.0",
        "normalizer": {"type": "NFC"},
        "added_tokens": [
            {"id": 300, "content": "<|endoftext|>", "special": True},
            {"id": 301, "content": "<|im_end|>", "special": True},
        ],
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": merges,
        },
    }


class TestZeroHuggingFaceAudit(unittest.TestCase):
    def test_zero_hf_imports_in_ancestor_package(self):
        pat = re.compile(
            r"^\s*(?:import|from)\s+(?:transformers|safetensors|tokenizers|huggingface_hub)\b",
            re.MULTILINE,
        )
        for py in sorted((REPO_ROOT / "ancestor").glob("*.py")):
            text = py.read_text(encoding="utf-8")
            self.assertIsNone(
                pat.search(text),
                f"Unexpected HuggingFace import in {py.name}; runtime must be 100% zero-HF",
            )

    def test_zero_hf_dependencies_in_pyproject(self):
        pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8").lower()
        for pkg in ("transformers", "safetensors", "tokenizers", "huggingface-hub", "huggingface_hub"):
            self.assertNotIn(pkg, pyproject, f"Forbidden HuggingFace package {pkg!r} found in pyproject.toml")


@unittest.skipUnless(HAS_TORCH, "PyTorch required for SovereignLM & .ike tensor tests")
class TestNativeEngineIkeAndSurgery(unittest.TestCase):
    def _tiny_cfg(self, *, layers: int = 2, intermediate: int = 64, vocab_size: int = 320):
        from ancestor.native_engine import SovereignConfig

        return SovereignConfig(
            vocab_size=vocab_size,
            hidden_size=32,
            intermediate_size=intermediate,
            num_hidden_layers=layers,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
            max_position_embeddings=256,
            tie_word_embeddings=True,
            eos_token_id=300,
        )

    def test_pure_python_sovereign_tokenizer_and_pretokenizer(self):
        from ancestor.native_engine import SovereignTokenizer, _pretokenize_byte_bpe

        chunks = _pretokenize_byte_bpe("I don't see 14 apples:\n\n### Response:\n")
        self.assertEqual("".join(chunks), "I don't see 14 apples:\n\n### Response:\n")
        self.assertIn("'t", chunks)
        self.assertIn("1", chunks)
        self.assertIn("4", chunks)

        tok = SovereignTokenizer(_make_minimal_bpe_tokenizer_dict(), eos_token_id=300)
        sample = "hello world! 14 + 9 = 23.<|endoftext|>"
        ids = tok.encode(sample, add_special_tokens=True)
        self.assertIn(300, ids)
        self.assertIn(300, tok.stop_token_ids)
        self.assertIn(301, tok.stop_token_ids)
        self.assertEqual(tok.decode(ids, skip_special_tokens=True), "hello world! 14 + 9 = 23.")
        self.assertEqual(tok.decode(ids, skip_special_tokens=False), sample)

        # Round-trip JSON bytes embedding
        tok2 = SovereignTokenizer.from_json_bytes(tok.to_json_bytes(), eos_token_id=300)
        self.assertEqual(tok2.encode(sample), ids)

    def test_pure_python_safetensors_reader(self):
        from ancestor.native_engine import _tensor_to_raw_bytes, read_safetensors_file

        t_f32 = torch.tensor([[1.25, -2.5], [3.0, 0.125]], dtype=torch.float32)
        t_bf16 = torch.tensor([0.5, -1.0, 2.0, 4.0], dtype=torch.bfloat16)
        t_i64 = torch.tensor([7, 13, 23], dtype=torch.int64)

        b1 = _tensor_to_raw_bytes(t_f32)
        b2 = _tensor_to_raw_bytes(t_bf16)
        b3 = _tensor_to_raw_bytes(t_i64)
        header = {
            "__metadata__": {"owner": "Tomey General Company, LLC"},
            "w_f32": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, len(b1)]},
            "w_bf16": {"dtype": "BF16", "shape": [4], "data_offsets": [len(b1), len(b1) + len(b2)]},
            "w_i64": {"dtype": "I64", "shape": [3], "data_offsets": [len(b1) + len(b2), len(b1) + len(b2) + len(b3)]},
        }
        hb = json.dumps(header).encode("utf-8")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "model.safetensors"
            p.write_bytes(struct.pack("<Q", len(hb)) + hb + b1 + b2 + b3)
            loaded = read_safetensors_file(p)
            self.assertTrue(torch.equal(loaded["w_f32"], t_f32))
            self.assertTrue(torch.equal(loaded["w_bf16"], t_bf16))
            self.assertTrue(torch.equal(loaded["w_i64"], t_i64))

    def test_static_kv_cache_and_prefix_snapshot_match_full_forward(self):
        from ancestor.native_engine import SovereignLM

        torch.manual_seed(7)
        model = SovereignLM(self._tiny_cfg())
        model.eval()
        ids = torch.tensor([[12, 34, 56, 78, 90, 23, 45, 67]], dtype=torch.long)

        with torch.inference_mode():
            full_logits, _ = model(ids)
            cache = model.make_kv_cache(max_seq_len=64)
            step_logits = []
            for t in range(ids.shape[1]):
                lg, _ = model(ids[:, t:t + 1], kv_cache=cache)
                step_logits.append(lg)
            cached_logits = torch.cat(step_logits, dim=1)
            self.assertLess((full_logits - cached_logits).abs().max().item(), 1e-5)

            cache2 = model.make_kv_cache(max_seq_len=64)
            _lg_p, _ = model(ids[:, :3], kv_cache=cache2)
            self.assertEqual(cache2.snapshot_prefix(), 3)
            _lg_junk, _ = model(torch.tensor([[9, 8, 7]], dtype=torch.long), kv_cache=cache2)
            self.assertEqual(cache2.restore_prefix(), 3)
            suffix_logits, _ = model(ids[:, 3:], kv_cache=cache2)
            self.assertLess((full_logits[:, 3:, :] - suffix_logits).abs().max().item(), 1e-5)

    def test_structural_surgery_full_param_training_ike_roundtrip_and_father_son(self):
        from ancestor.architecture_surgery import (
            SovereignBF16AdamW,
            SurgerySpec,
            measure_weight_rewrite,
            rewrite_architecture,
            snapshot_weight_fingerprints,
        )
        from ancestor.context import ContextBuilder
        from ancestor.controller import Controller
        from ancestor.corpus import Corpus
        from ancestor.father_son import FatherSonRuntime
        from ancestor.governance import Constitution
        from ancestor.ledger import LearningLedger
        from ancestor.native_engine import (
            SovereignLM,
            SovereignTokenizer,
            load_ike_model,
            load_sovereign_lm,
            quantize_int8_cpu,
            save_ike_model,
        )
        from ancestor.public_training_setup import OWNER_THREE_AXIOMS
        from ancestor.tokenizer import ByteBPE

        torch.manual_seed(11)
        orig_model = SovereignLM(self._tiny_cfg(layers=6, intermediate=64, vocab_size=320))
        tok = SovereignTokenizer(_make_minimal_bpe_tokenizer_dict(), eos_token_id=300)

        calib = [
            tok.encode("hello world! Honor God and love your kin."),
            tok.encode("Clear definitions keep serious argument anchored to reality."),
        ]
        pruned_model, surgery_report = rewrite_architecture(
            orig_model,
            calib,
            spec=SurgerySpec(
                target_layers=4,
                target_intermediate_size=48,
                protect_first_layers=1,
                protect_last_layers=1,
                calibration_samples=2,
            ),
        )
        self.assertEqual(pruned_model.config.num_hidden_layers, 4)
        self.assertEqual(pruned_model.config.intermediate_size, 48)
        self.assertEqual(len(surgery_report["dropped_layers"]), 2)
        self.assertLess(surgery_report["params_after"], surgery_report["params_before"])

        # Unfreeze 100% of parameters and run full-parameter training with SovereignBF16AdamW
        for p in pruned_model.parameters():
            p.requires_grad = True
        before_fp = snapshot_weight_fingerprints(pruned_model)
        opt = SovereignBF16AdamW(pruned_model.parameters(), lr=5e-3, weight_decay=0.01)

        inp = torch.tensor([tok.encode("hello world! 14 plus 9 equals 23.")], dtype=torch.long)
        lbl = inp.clone()
        first_loss = None
        last_loss = None
        for _ in range(8):
            opt.zero_grad(set_to_none=True)
            _lg, loss = pruned_model(inp, labels=lbl)
            if first_loss is None:
                first_loss = float(loss.item())
            loss.backward()
            opt.step()
            last_loss = float(loss.item())

        self.assertLess(last_loss, first_loss)
        audit = measure_weight_rewrite(pruned_model, before_fp)
        self.assertEqual(audit["mutated_tensors"], audit["total_tensors"])
        self.assertEqual(audit["mutated_pct"], 100.0)
        self.assertEqual(audit["trainable_pct"], 100.0)

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            ike_path = td_path / "ike-sovereign.ike"
            info = save_ike_model(pruned_model, tok, ike_path, dtype=torch.float32, lineage={"test": True})
            self.assertGreater(info["bytes"], 1024)

            reloaded, reloaded_tok, header = load_ike_model(ike_path, device="cpu", dtype=torch.float32, verify_sha256=True)
            self.assertEqual(header["format"], "ike-sovereign-v1")
            self.assertEqual(reloaded.config.num_hidden_layers, 4)
            self.assertEqual(reloaded.config.intermediate_size, 48)
            with torch.inference_mode():
                lg_a, _ = pruned_model(inp)
                lg_b, _ = reloaded(inp)
                self.assertLess((lg_a - lg_b).abs().max().item(), 1e-6)

            # Verify generic load_sovereign_lm loads .ike directly
            reloaded2, _tok2 = load_sovereign_lm(ike_path, device="cpu", dtype=torch.float32)
            self.assertEqual(reloaded2.config.num_hidden_layers, 4)

            # Verify Father-Son runtime + int8 + Father ledger on reloaded .ike model
            src = td_path / "work.txt"
            src.write_text("1. Honor God.\n2. Love your kin.", encoding="utf-8")
            corpus = Corpus(td_path / "corpus")
            corpus.ingest_text(src, "WORK-001", "Test Work")
            constitution = Constitution(OWNER_THREE_AXIOMS)
            ledger = LearningLedger(td_path / "ledger.jsonl")
            controller = Controller(corpus, ContextBuilder(ByteBPE([]), constitution, 1024), ledger, constitution)
            controller.authorize_transfer_session("Qwen/Qwen3-0.6B-Base", constitution.digest())

            rt = FatherSonRuntime(reloaded, reloaded_tok, controller=controller, max_seq_len=128)
            resp = rt.ask("Give only the number: 7 plus 5 equals")
            self.assertEqual(resp.rail, "concise")

            q_model = quantize_int8_cpu(reloaded)
            q_rt = FatherSonRuntime(q_model, reloaded_tok, controller=controller, max_seq_len=128)
            q_resp = q_rt.ask("hello world")
            self.assertEqual(q_resp.rail, "direct")

            controller.record_sovereign_rewrite(
                layers_before=6,
                layers_after=4,
                ffn_before=64,
                ffn_after=48,
                params_before=surgery_report["params_before"],
                params_after=surgery_report["params_after"],
                full_param_steps=8,
                mutated_tensors=audit["mutated_tensors"],
                total_tensors=audit["total_tensors"],
                ike_sha256=info["payload_sha256"],
            )
            event_types = [e["type"] for e in ledger.events()]
            self.assertIn("SOVEREIGN_REWRITE_RECORDED", event_types)

            # Verify SHA-256 tamper detection on .ike binary
            corrupted = bytearray(ike_path.read_bytes())
            corrupted[-1] ^= 0xFF
            ike_path.write_bytes(bytes(corrupted))
            with self.assertRaises(ValueError):
                load_ike_model(ike_path, verify_sha256=True)



class TestCapabilityBenchmarkIntegrity(unittest.TestCase):
    def test_zero_overlap_between_replay_and_unseen_capability_probes(self):
        from ancestor.base_transfer import (
            CAPABILITY_CODE_PROBES,
            CAPABILITY_ENGLISH_PROBES,
            CAPABILITY_MATH_PROBES,
            UNSEEN_PROBES,
            _english_fluency_records,
        )

        replay_prompts = {
            r.get("instruction", "").strip().casefold()
            for r in _english_fluency_records()
            if r.get("instruction")
        }
        replay_text = " ".join(
            (r.get("instruction", "") + " " + r.get("response", "") + " " + r.get("text", ""))
            for r in _english_fluency_records()
        ).casefold()

        for probe in CAPABILITY_CODE_PROBES:
            self.assertNotIn(probe["prompt"].strip().casefold(), replay_prompts)
            self.assertNotIn(f"def {probe['func_name']}(", replay_text)
        for probe in CAPABILITY_MATH_PROBES:
            self.assertNotIn(probe["prompt"].strip().casefold(), replay_prompts)
        for probe in CAPABILITY_ENGLISH_PROBES:
            self.assertNotIn(probe["prompt"].strip().casefold(), replay_prompts)
        for _cat, prompt, _exp in UNSEEN_PROBES:
            self.assertNotIn(prompt.strip().casefold(), replay_prompts)

    def test_python_code_probe_evaluator_passes_good_and_catches_bad(self):
        from ancestor.base_transfer import _evaluate_python_code_probe

        good = "```python\ndef fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n```"
        res_good = _evaluate_python_code_probe(good, "fib", ("assert fib(0) == 0", "assert fib(6) == 8"))
        self.assertTrue(res_good["syntax_ok"])
        self.assertTrue(res_good["passed"])
        self.assertEqual(res_good["tests_passed"], 2)

        bad = "def fib(n):\n    return n + 1"
        res_bad = _evaluate_python_code_probe(bad, "fib", ("assert fib(0) == 0", "assert fib(6) == 8"))
        self.assertTrue(res_bad["syntax_ok"])
        self.assertFalse(res_bad["passed"])
        self.assertEqual(res_bad["tests_passed"], 0)

        broken = "def fib(n\n    return n"
        res_broken = _evaluate_python_code_probe(broken, "fib", ("assert fib(0) == 0",))
        self.assertFalse(res_broken["syntax_ok"])
        self.assertFalse(res_broken["passed"])

if __name__ == "__main__":
    unittest.main()
