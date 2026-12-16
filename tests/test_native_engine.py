"""Tests for proprietary zero-transformers SovereignLM and Father-Son runtime."""
from __future__ import annotations

from pathlib import Path
import re
import tempfile
import unittest

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

REPO_ROOT = Path(__file__).resolve().parents[1]


class _ByteTokenizer:
    eos_token_id = 0
    pad_token_id = 0
    stop_token_ids = frozenset({0})

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = [1 + (b % 120) for b in text.encode("utf-8")]
        return ([125] + ids) if add_special_tokens else ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(chr(32 + (i % 90)) for i in ids if i != 0)


class TestZeroTransformersAudit(unittest.TestCase):
    def test_no_transformers_imports_in_ancestor_package(self):
        pat = re.compile(r"^\s*(?:import|from)\s+transformers\b", re.MULTILINE)
        for py in sorted((REPO_ROOT / "ancestor").glob("*.py")):
            text = py.read_text(encoding="utf-8")
            self.assertIsNone(
                pat.search(text),
                f"Unexpected `transformers` import in {py.name}; runtime must use native_engine",
            )


@unittest.skipUnless(HAS_TORCH, "PyTorch required for SovereignLM tensor tests")
class TestNativeEngineAndFatherSon(unittest.TestCase):
    def _tiny_cfg(self):
        from ancestor.native_engine import SovereignConfig

        return SovereignConfig(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
            max_position_embeddings=256,
            tie_word_embeddings=True,
            eos_token_id=0,
        )

    def test_static_kv_cache_and_prefix_snapshot_match_full_forward(self):
        from ancestor.native_engine import SovereignLM

        torch.manual_seed(7)
        model = SovereignLM(self._tiny_cfg())
        model.eval()
        ids = torch.tensor([[12, 34, 56, 78, 90, 23, 45, 67]], dtype=torch.long)

        with torch.inference_mode():
            full_logits, _ = model(ids)

            # 1) Token-by-token decode via StaticKVCache must match uncached forward
            cache = model.make_kv_cache(max_seq_len=64)
            step_logits = []
            for t in range(ids.shape[1]):
                lg, _ = model(ids[:, t:t + 1], kv_cache=cache)
                step_logits.append(lg)
            cached_logits = torch.cat(step_logits, dim=1)
            self.assertLess((full_logits - cached_logits).abs().max().item(), 1e-5)

            # 2) Father prefix snapshot/restore must match uncached forward identically
            cache2 = model.make_kv_cache(max_seq_len=64)
            _lg_p, _ = model(ids[:, :3], kv_cache=cache2)
            self.assertEqual(cache2.snapshot_prefix(), 3)
            # Pollute cache with dummy continuation, then restore prefix and run real suffix
            _lg_junk, _ = model(torch.tensor([[9, 8, 7]], dtype=torch.long), kv_cache=cache2)
            self.assertEqual(cache2.restore_prefix(), 3)
            suffix_logits, _ = model(ids[:, 3:], kv_cache=cache2)
            self.assertLess((full_logits[:, 3:, :] - suffix_logits).abs().max().item(), 1e-5)

    def test_lora_train_merge_int8_and_father_son_controller_rails(self):
        from ancestor.base_transfer import LoRAConfig, inject_lora, merge_lora
        from ancestor.context import ContextBuilder
        from ancestor.controller import Controller
        from ancestor.corpus import Corpus
        from ancestor.father_son import FatherSonRuntime
        from ancestor.governance import Constitution
        from ancestor.ledger import LearningLedger
        from ancestor.native_engine import SovereignLM, quantize_int8_cpu
        from ancestor.public_training_setup import OWNER_THREE_AXIOMS
        from ancestor.tokenizer import ByteBPE

        torch.manual_seed(11)
        model = SovereignLM(self._tiny_cfg())
        cfg = LoRAConfig(r=4, alpha=8.0, dropout=0.0)
        info = inject_lora(model, cfg)
        # 2 layers * 7 linear projections = 14 wrapped LoRA layers
        self.assertEqual(info["wrapped_layers"], 14)

        inp = torch.tensor([[12, 34, 56, 78, 90]], dtype=torch.long)
        lbl = inp.clone()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-2)
        first_loss = None
        last_loss = None
        for _ in range(10):
            opt.zero_grad()
            _logits, loss = model(inp, labels=lbl)
            if first_loss is None:
                first_loss = float(loss.item())
            loss.backward()
            opt.step()
            last_loss = float(loss.item())
        self.assertLess(last_loss, first_loss)

        merged = merge_lora(model)
        self.assertEqual(merged, 14)

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            src = td_path / "work.txt"
            src.write_text("1. Honor God.\n2. Love your kin.", encoding="utf-8")
            corpus = Corpus(td_path / "corpus")
            corpus.ingest_text(src, "WORK-001", "Test Work")
            constitution = Constitution(OWNER_THREE_AXIOMS)
            ledger = LearningLedger(td_path / "ledger.jsonl")
            controller = Controller(corpus, ContextBuilder(ByteBPE([]), constitution, 1024), ledger, constitution)
            controller.authorize_transfer_session("Qwen/Qwen3-0.6B-Base", constitution.digest())

            tok = _ByteTokenizer()
            rt = FatherSonRuntime(model, tok, controller=controller, max_seq_len=128)
            self.assertGreater(rt._prefix_tokens, 0)
            resp = rt.ask("Give only the number: 7 plus 5 equals")
            self.assertEqual(resp.rail, "concise")
            self.assertGreaterEqual(resp.tokens_generated, 0)

            q_model = quantize_int8_cpu(model)
            q_rt = FatherSonRuntime(q_model, tok, controller=controller, max_seq_len=128)
            q_resp = q_rt.ask("Hello")
            self.assertEqual(q_resp.rail, "direct")

            controller.record_transfer_checkpoint(step=10, train_loss=last_loss, val_loss=last_loss, resumed=False)
            controller.record_transfer_exam(
                step=10,
                avg_tok_per_sec=resp.tok_per_sec,
                avg_ttft_ms=resp.ttft_ms,
                exact_pass=1,
                exact_total=1,
            )
            event_types = [e["type"] for e in ledger.events()]
            self.assertIn("OPTION_A_SESSION_AUTHORIZED", event_types)
            self.assertIn("OPTION_A_CHECKPOINT", event_types)
            self.assertIn("OPTION_A_EXAM_RECORDED", event_types)


if __name__ == "__main__":
    unittest.main()
