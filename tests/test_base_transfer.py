"""Tests for Option A: raw -Base LoRA transfer, owner dataset builder, and weight merge."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from ancestor.base_transfer import (
    LoRAConfig,
    assert_raw_base_model_id,
    build_owner_sft_dataset,
    encode_sft_example,
    extract_lora_state,
    format_prompt,
    get_linear_lora_class,
    inject_lora,
    UNSEEN_PROBES,
    _lora_config_matches,
    load_adapter_checkpoint,
    load_adapter_json_bundle,
    load_lora_state,
    merge_lora,
    save_adapter_checkpoint,
    save_adapter_json_bundle,
    write_ollama_modelfile,
)
from ancestor.governance import Constitution
from ancestor.public_training_setup import OWNER_THREE_AXIOMS

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

REPO_ROOT = Path(__file__).resolve().parents[1]


class _ToyTokenizer:
    eos_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = [1 + (b % 120) for b in text.encode("utf-8")]
        return ([125] + ids) if add_special_tokens else ids


class TestBaseTransferDatasetAndGuards(unittest.TestCase):
    def test_raw_base_guard_blocks_instruct_and_rlhf_models(self):
        self.assertEqual(assert_raw_base_model_id("Qwen/Qwen3-0.6B-Base"), "Qwen/Qwen3-0.6B-Base")
        self.assertEqual(assert_raw_base_model_id("Qwen/Qwen3-1.7B-Base"), "Qwen/Qwen3-1.7B-Base")
        self.assertEqual(assert_raw_base_model_id("Qwen/Qwen3-4B-Base"), "Qwen/Qwen3-4B-Base")
        for blocked in (
            "Qwen/Qwen3-4B-Instruct",
            "Qwen/Qwen2.5-3B-Instruct",
            "org/model-chat",
            "org/model-rlhf-v1",
            "org/model-dpo",
        ):
            with self.assertRaises(ValueError):
                assert_raw_base_model_id(blocked)

    def test_build_owner_sft_dataset_from_all_twelve_real_works(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "dataset"
            manifest = build_owner_sft_dataset(REPO_ROOT / "published_library", out)
            from ancestor.public_library import PUBLISHED_SOURCES
            from ancestor.reformed_economics import studies
            expected = {entry[0] for entry in PUBLISHED_SOURCES} | {"WORK-012"} | {r[0] for r in studies()}
            self.assertEqual(manifest["documents"], len(expected))
            self.assertGreater(manifest["train_examples"], 1000)
            self.assertGreater(manifest["val_examples"], 50)
            self.assertGreater(manifest["qa_examples"], 500)
            self.assertGreater(manifest["continuation_examples"], 500)

            train_lines = (out / "owner_sft_train.jsonl").read_text(encoding="utf-8").splitlines()
            actual = {json.loads(line)["source_id"].split(":")[0] for line in train_lines}
            self.assertTrue(expected <= actual)
            sample_records = [json.loads(line) for line in train_lines[:200]]
            # Confirm zero corporate AI disclaimers leaked into owner training targets
            for rec in sample_records:
                text = (rec.get("response") or rec.get("text") or "").lower()
                self.assertNotIn("as an ai", text)
                self.assertNotIn("as a large language model", text)

            # Verify prompt masking on QA vs unmasked continuation
            tok = _ToyTokenizer()
            qa_rec = next(r for r in sample_records if r["kind"] == "qa")
            ids, labels = encode_sft_example(qa_rec, tok, max_length=256)
            self.assertEqual(len(ids), len(labels))
            self.assertEqual(labels[0], -100)
            self.assertTrue(any(lbl != -100 for lbl in labels))

            cont_rec = next(r for r in sample_records if r["kind"] == "continuation")
            c_ids, c_labels = encode_sft_example(cont_rec, tok, max_length=256)
            self.assertEqual(c_ids, c_labels)

            mf = write_ollama_modelfile(out, gguf_filename="ike-q4.gguf")
            mf_text = mf.read_text(encoding="utf-8")
            self.assertIn("FROM ./ike-q4.gguf", mf_text)
            self.assertIn("### Instruction:", mf_text)
            self.assertIn("### Response:", mf_text)
            self.assertTrue(format_prompt("Hello").startswith("### Instruction:\nHello"))

            # Verify unseen generalization probes never leak into training instructions
            train_instructions = {
                json.loads(line).get("instruction", "").strip().casefold()
                for line in train_lines
            }
            for _cat, probe_prompt, _exp in UNSEEN_PROBES:
                self.assertNotIn(probe_prompt.strip().casefold(), train_instructions)


@unittest.skipUnless(HAS_TORCH, "PyTorch required for LoRA tensor tests")
class TestOriginalPyTorchLoRA(unittest.TestCase):
    def test_inject_train_checkpoint_and_lossless_merge(self):
        torch.manual_seed(42)

        class ToyBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = nn.Linear(16, 16, bias=False)
                self.v_proj = nn.Linear(16, 16, bias=True)
                self.down_proj = nn.Linear(16, 8, bias=True)
                self.untouched = nn.Linear(8, 8)

            def forward(self, x):
                h = torch.relu(self.q_proj(x) + self.v_proj(x))
                return self.untouched(torch.relu(self.down_proj(h)))

        model = ToyBlock()
        x = torch.randn(4, 16)
        target = torch.randn(4, 8)
        with torch.no_grad():
            base_out = model(x).clone()
            orig_q_weight = model.q_proj.weight.detach().clone()

        cfg = LoRAConfig(r=4, alpha=8.0, dropout=0.0, target_modules=("q_proj", "v_proj", "down_proj"))
        info = inject_lora(model, cfg)
        self.assertEqual(info["wrapped_layers"], 3)
        self.assertFalse(model.untouched.weight.requires_grad)

        # Zero-init B means initial output matches base weights exactly
        with torch.no_grad():
            init_out = model(x)
        self.assertLess((init_out - base_out).abs().max().item(), 1e-6)

        # Train ONLY LoRA params and verify loss drops while base weights stay frozen
        trainable = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=5e-2)
        initial_loss = None
        final_loss = None
        for step in range(15):
            opt.zero_grad()
            loss = ((model(x) - target) ** 2).mean()
            if initial_loss is None:
                initial_loss = loss.item()
            loss.backward()
            opt.step()
            final_loss = loss.item()
        self.assertLess(final_loss, initial_loss * 0.6)
        self.assertTrue(torch.equal(model.q_proj.base.weight.detach(), orig_q_weight))

        # Verify SHA-256 adapter checkpoint save/load + tamper detection
        constitution = Constitution(OWNER_THREE_AXIOMS)
        with tempfile.TemporaryDirectory() as td:
            ckpt_path = Path(td) / "best_adapter.pt"
            save_adapter_checkpoint(
                ckpt_path,
                model=model,
                base_model_id="Qwen/Qwen3-0.6B-Base",
                lora_cfg=cfg,
                constitution=constitution,
                step=15,
                train_loss=final_loss,
                val_loss=final_loss,
                optimizer=opt,
            )
            loaded = load_adapter_checkpoint(
                ckpt_path,
                expected_base_model_id="Qwen/Qwen3-0.6B-Base",
                expected_constitution_hash=constitution.digest(),
            )
            self.assertEqual(loaded["step"], 15)
            with self.assertRaises(ValueError):
                load_adapter_checkpoint(ckpt_path, expected_base_model_id="Qwen/Qwen3-1.7B-Base")

            # Tamper with file and verify SHA-256 catches it
            ckpt_path.write_bytes(ckpt_path.read_bytes() + b"x")
            with self.assertRaises(ValueError):
                load_adapter_checkpoint(ckpt_path)

            # Verify compact JSON adapter bundle round-trip + SHA-256 tamper rejection
            bundle_path = Path(td) / "option-a-adapter.json"
            save_adapter_json_bundle(
                bundle_path,
                model=model,
                base_model_id="Qwen/Qwen3-0.6B-Base",
                lora_cfg=cfg,
                constitution=constitution,
                step=15,
                train_loss=final_loss,
                val_loss=final_loss,
            )
            loaded_bundle = load_adapter_json_bundle(
                bundle_path,
                expected_base_model_id="Qwen/Qwen3-0.6B-Base",
                expected_constitution_hash=constitution.digest(),
            )
            self.assertEqual(loaded_bundle["step"], 15)
            self.assertTrue(_lora_config_matches(loaded_bundle["lora_config"], cfg))
            self.assertEqual(len(loaded_bundle["lora_state"]), 6)
            with self.assertRaises(ValueError):
                load_adapter_json_bundle(bundle_path, expected_constitution_hash="0" * 64)
            bad = json.loads(bundle_path.read_text(encoding="utf-8"))
            bad["payload_sha256"] = "f" * 64
            bundle_path.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_adapter_json_bundle(bundle_path)

            # Reload state into model and verify merge_lora is mathematically exact
            with torch.no_grad():
                pre_merge_out = model(x).clone()
            state_copy = extract_lora_state(model)
            self.assertEqual(load_lora_state(model, state_copy), 3)
            merged_count = merge_lora(model)
            self.assertEqual(merged_count, 3)
            LinearLoRA = get_linear_lora_class()
            self.assertFalse(any(isinstance(m, LinearLoRA) for m in model.modules()))
            with torch.no_grad():
                post_merge_out = model(x)
            self.assertLess((post_merge_out - pre_merge_out).abs().max().item(), 1e-5)


if __name__ == "__main__":
    unittest.main()
