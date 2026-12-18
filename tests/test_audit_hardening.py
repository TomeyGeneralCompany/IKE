"""Regression tests for IKE runtime hardening and Qwen remnant removal."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request
import zipfile

import torch

from ancestor import model_store as store
from ancestor.architecture_surgery import sovereignize_model
from ancestor.byte_transplant import train_byte_bpe, transplant
from ancestor.father_son import FatherSonRuntime, conversation_prompt
from ancestor.native_engine import (
    Int8WeightLinear,
    SovereignConfig,
    SovereignLM,
    SovereignTokenizer,
    _BYTES_TO_UNICODE,
    _apply_int8_weight_only_fallback,
    load_ike_model,
    save_ike_model,
)
from ancestor.tokenizer import ByteBPE
from ancestor.topic_memory import ContextualSimilarity, WordSimilarity
from ancestor.web_ui import IkeWebState, create_server


def _build_tiny_byte_bpe_v2():
    torch.manual_seed(11)
    vocab = {_BYTES_TO_UNICODE[b]: b for b in range(256)}
    eos_id = 256
    tok_dict = {
        "version": "1.0",
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
        "added_tokens": [{"id": eos_id, "content": "<|endoftext|>", "special": True}],
    }
    donor_tok = SovereignTokenizer(tok_dict, eos_token_id=eos_id)
    cfg = SovereignConfig(
        vocab_size=257,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        max_position_embeddings=256,
        tie_word_embeddings=True,
        eos_token_id=eos_id,
        bos_token_id=eos_id,
    )
    donor_model = SovereignLM(cfg)
    texts = [
        "Honor God, serve family, and pursue honest commerce.",
        "John Calvin taught clear doctrine grounded in Scripture.",
        "Sound money protects households from debasement.",
    ] * 4
    bpe = train_byte_bpe(texts, limit=300)
    model, tok, _ = transplant(donor_model, donor_tok, bpe, preserve_norm=True)
    model, _ = sovereignize_model(model, verification_seqs=[tok.encode(texts[0])], seed=1729)
    return model, tok


class TestAuditHardening(unittest.TestCase):
    def test_model_store_installs_modern_multi_file_sovereign_zip_and_rejects_unsafe(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            payload = b"IKE\x00MODLsovereign-v2-payload"
            digest = hashlib.sha256(payload).hexdigest()
            zpath = root / "ike-chat-model.zip"
            with zipfile.ZipFile(zpath, "w") as zf:
                zf.writestr(store.NAME, payload)
                zf.writestr(store.NAME + ".sha256", f"{digest}  {store.NAME}\n")
                zf.writestr("ike-byte-bpe.json", "{}")
                zf.writestr("ike-sovereign-manifest.json", "{}")
                zf.writestr("option-a-summary.json", "{}")
                zf.writestr("ike-capability-exam.json", "{}")
            target = root / "installed" / store.NAME
            self.assertEqual(store.install(zpath, target), target)
            self.assertEqual(target.read_bytes(), payload)

            bad_zip = root / "bad.zip"
            with zipfile.ZipFile(bad_zip, "w") as zf:
                zf.writestr(store.NAME, payload)
                zf.writestr(store.NAME + ".sha256", f"{digest}  {store.NAME}\n")
                zf.writestr("unexpected.exe", b"nope")
            with self.assertRaises(ValueError):
                store.install(bad_zip, root / "bad_out" / store.NAME)

    def test_model_store_fetch_supports_1_part_and_3_part_releases(self):
        data = b"IKE\x00MODL" + b"abcdefghijkl"
        digest = hashlib.sha256(data).hexdigest()
        with tempfile.TemporaryDirectory() as td:
            # 1-part release
            t1 = Path(td) / "one" / store.NAME
            m1 = f"{digest}  {store.NAME} {len(data)} 1".encode()
            with patch.object(store, "cache_path", return_value=t1), \
                    patch.object(store, "asset", side_effect=[io.BytesIO(m1), io.BytesIO(data)]) as get1:
                self.assertEqual(store.fetch(lambda _: None), t1)
                self.assertEqual(t1.read_bytes(), data)
                self.assertEqual(get1.call_count, 2)

            # 3-part release
            t3 = Path(td) / "three" / store.NAME
            m3 = f"{digest}  {store.NAME} {len(data)}".encode()
            with patch.object(store, "cache_path", return_value=t3), \
                    patch.object(store, "asset", side_effect=[
                        io.BytesIO(m3), io.BytesIO(data[:8]), io.BytesIO(data[8:14]), io.BytesIO(data[14:])
                    ]) as get3:
                self.assertEqual(store.fetch(lambda _: None), t3)
                self.assertEqual(t3.read_bytes(), data)
                self.assertEqual(get3.call_count, 4)

    def test_word_similarity_handles_empty_query_and_empty_candidates(self):
        model, tok = _build_tiny_byte_bpe_v2()
        sim = WordSimilarity(tok, model.model.embed_tokens.weight)
        self.assertEqual(sim([], [["law"], []]), [0.0, 0.0])
        res = sim(["calvin"], [["scripture"], []])
        self.assertEqual(len(res), 2)
        self.assertEqual(res[1], 0.0)
        cs = ContextualSimilarity(tok, model)
        self.assertEqual(cs(["law"], [["grace"], []])[1], 0.0)

    def test_cancelled_controller_stream_populates_default_stats(self):
        model, tok = _build_tiny_byte_bpe_v2()
        rt = FatherSonRuntime.live(model, tok)
        chunks, stats = rt.stream("Explain honest commerce.", cancelled=lambda: True)
        self.assertEqual("".join(chunks), "")
        for key in ("tokens_generated", "ttft_ms", "elapsed_s", "tok_per_sec", "stopped_by", "review"):
            self.assertIn(key, stats)

    def test_web_ui_reports_v2_metadata_packs_turns_and_guards_headers(self):
        model, tok = _build_tiny_byte_bpe_v2()
        rt = FatherSonRuntime.live(model, tok)
        packed, _ = conversation_prompt(rt, "Follow up?", [("First Q", "First A")], None)
        self.assertIn("First Q", packed)
        self.assertIn("Follow up?", packed)

        state = IkeWebState(runtime=rt, model_label="ike-sovereign.ike", int8=False)
        info = state.info_payload()
        self.assertIn("v2", info["container_format"])
        self.assertIn("ByteBPE", info["tokenizer_kind"])

        srv = create_server(state, host="127.0.0.1", port=0)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/chat",
                data=json.dumps({
                    "prompt": "What is 17 times 19?",
                    "online": False,
                    "turns": [["Earlier", "Answer"]],
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as r:
                body = r.read().decode("utf-8")
                self.assertIn("323", body)
                self.assertIn('"done": true', body)

            bad = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/chat",
                data=b"[]",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(bad, timeout=5)
            self.assertEqual(ctx.exception.code, 400)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_native_engine_defaults_and_int8_fallback_and_byte_bpe_digest(self):
        cfg = SovereignConfig()
        self.assertEqual(cfg.vocab_size, 65536)
        self.assertEqual(cfg.eos_token_id, 0)
        self.assertEqual(cfg.model_type, "ike_sovereign_v2")
        src = Path(__file__).resolve().parents[1] / "ancestor" / "native_engine.py"
        text = src.read_text(encoding="utf-8")
        self.assertNotIn("<|im_end|>", text)
        self.assertNotIn("151643", text)
        self.assertNotIn("151936", text)

        model, tok = _build_tiny_byte_bpe_v2()
        with tempfile.TemporaryDirectory() as td:
            ike_path = Path(td) / "test.ike"
            save_ike_model(model, tok, ike_path, dtype=torch.float32)
            loaded, rtok, hdr = load_ike_model(ike_path, device="cpu", dtype=torch.float32)
            self.assertIsInstance(rtok, ByteBPE)
            self.assertEqual(hdr["tokenizer"]["digest"], tok.digest())

            # Verify pure-PyTorch Int8WeightLinear fallback produces finite close logits
            inp = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
            with torch.inference_mode():
                ref_logits, _ = loaded(inp)
                _apply_int8_weight_only_fallback(loaded)
                self.assertIsInstance(loaded.model.layers[0].mlp.down_proj, Int8WeightLinear)
                q_logits, _ = loaded(inp)
            self.assertTrue(torch.isfinite(q_logits).all())
            self.assertLess((ref_logits - q_logits).abs().mean().item(), 0.25)

    def test_launcher_checks_z3_dependency(self):
        launcher = Path(__file__).resolve().parents[1] / "talk_to_ike.py"
        self.assertIn("z3", launcher.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
