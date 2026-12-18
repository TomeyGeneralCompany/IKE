"""Regression tests for IKE runtime hardening and Qwen remnant removal."""

from __future__ import annotations

import hashlib
import io
import json
import os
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
                down = loaded.model.layers[0].mlp.down_proj
                head = loaded.lm_head
                _apply_int8_weight_only_fallback(loaded)
                self.assertIs(loaded.model.layers[0].mlp.down_proj, down)
                self.assertIs(loaded.lm_head, head)
                self.assertEqual(down.weight.dtype, torch.float32)
                self.assertTrue(any(isinstance(m, Int8WeightLinear) for m in loaded.model.layers[0].mlp.modules()))
                q_logits, _ = loaded(inp)
            self.assertTrue(torch.isfinite(q_logits).all())
            self.assertLess((ref_logits - q_logits).abs().mean().item(), 0.25)

    def test_launcher_checks_z3_dependency(self):
        launcher = Path(__file__).resolve().parents[1] / "talk_to_ike.py"
        self.assertIn("z3", launcher.read_text(encoding="utf-8"))


class TestIkeV2SovereignArchitecture(unittest.TestCase):
    def test_zero_qwen_special_tokens_or_vocab_sizes_in_ancestor(self):
        anc_dir = Path(__file__).resolve().parents[1] / "ancestor"
        forbidden = ("<|im_end|>", "<|im_start|>", "151936", "151643")
        for py in sorted(anc_dir.glob("*.py")):
            text = py.read_text(encoding="utf-8")
            for needle in forbidden:
                self.assertNotIn(needle, text, f"Found {needle!r} in {py.name}")

    def test_unfuse_and_refuse_roundtrip_is_exact(self):
        from ancestor.architecture_surgery import fuse_sovereign_projections, unfuse_sovereign_projections

        tok = ByteBPE.train(["sovereign architecture test"], target_base_vocab_size=268)
        cfg = SovereignConfig(
            vocab_size=tok.vocab_size,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            tie_word_embeddings=False,
            attention_bias=True,
            bos_token_id=tok.eos_token_id,
            eos_token_id=tok.eos_token_id,
            model_type="ike_sovereign_v2",
            fused_projections=True,
            use_qk_norm=True,
        )
        model = SovereignLM.from_scratch(cfg, seed=7)
        inp = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
        with torch.inference_mode():
            ref_logits, _ = model(inp)
        unfuse_sovereign_projections(model)
        self.assertFalse(model.config.fused_projections)
        self.assertTrue(hasattr(model.model.layers[0].self_attn, "q_proj"))
        with torch.inference_mode():
            unfused_logits, _ = model(inp)
        self.assertLess((ref_logits - unfused_logits).abs().max().item(), 1e-5)
        fuse_sovereign_projections(model)
        self.assertTrue(model.config.fused_projections)
        with torch.inference_mode():
            refused_logits, _ = model(inp)
        self.assertLess((ref_logits - refused_logits).abs().max().item(), 1e-5)

    def test_rewrite_and_sovereignize_work_natively_on_fused_v2(self):
        from ancestor.architecture_surgery import SurgerySpec, rewrite_architecture, sovereignize_model

        tok = ByteBPE.train(["liberty and voluntary exchange in a constitutional republic"], target_base_vocab_size=272)
        cfg = SovereignConfig(
            vocab_size=tok.vocab_size,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            tie_word_embeddings=False,
            bos_token_id=tok.eos_token_id,
            eos_token_id=tok.eos_token_id,
            model_type="ike_sovereign_v2",
            fused_projections=True,
        )
        model = SovereignLM.from_scratch(cfg, seed=11)
        cal = [tok.encode("liberty and voluntary exchange"), tok.encode("constitutional republic")]

        # Out-of-place fused v2 pruning
        pruned, rep = rewrite_architecture(
            model,
            cal,
            SurgerySpec(target_layers=3, target_intermediate_size=48, protect_first_layers=1, protect_last_layers=1),
            in_place=False,
        )
        self.assertTrue(pruned.config.fused_projections)
        self.assertEqual(pruned.config.model_type, "ike_sovereign_v2")
        self.assertEqual(rep["layers_after"], 3)
        self.assertEqual(rep["ffn_after"], 48)

        # In-place fused v2 pruning
        pruned_ip, rep_ip = rewrite_architecture(
            pruned,
            cal,
            SurgerySpec(target_layers=2, target_intermediate_size=32, protect_first_layers=1, protect_last_layers=0),
            in_place=True,
        )
        self.assertTrue(pruned_ip.config.fused_projections)
        self.assertEqual(rep_ip["layers_after"], 2)
        self.assertEqual(rep_ip["ffn_after"], 32)

        # Re-sovereignize an already-fused v2 model losslessly
        sov_model, sov_rep = sovereignize_model(
            pruned_ip,
            verification_seqs=cal,
            seed=2026,
            untie_head=True,
            rotate_basis=True,
            fuse_projections=True,
        )
        self.assertTrue(sov_model.config.fused_projections)
        self.assertIsNotNone(sov_rep["basis_transform"])
        self.assertLess(sov_rep["verification"]["max_logit_abs_diff"], 1e-4)
        self.assertLess(abs(sov_rep["verification"]["embed_cosine_vs_pre_transform"]), 0.7)

    def test_scratch_no_qk_norm_v2_roundtrip_audit_and_incremental_utf8_stream(self):
        from ancestor.divergence_audit import audit_model_divergence
        from ancestor.native_engine import stream_generate

        tok = ByteBPE.train(["Truth — logic → clarity"], target_base_vocab_size=266)
        cfg = SovereignConfig(
            vocab_size=tok.vocab_size,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            tie_word_embeddings=False,
            bos_token_id=tok.eos_token_id,
            eos_token_id=tok.eos_token_id,
            model_type="ike_sovereign_v2",
            fused_projections=True,
            use_qk_norm=False,
        )
        model = SovereignLM.from_scratch(cfg, seed=19)
        self.assertIsNone(model.model.layers[0].self_attn.q_norm)
        self.assertIsNone(model.model.layers[0].self_attn.k_norm)

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "scratch-v2.ike"
            save_ike_model(model, tok, path, dtype=torch.float32, lineage={"cycle": 1, "from_scratch": True})
            reloaded, rtok, hdr = load_ike_model(path, device="cpu", dtype=torch.float32)
            self.assertFalse(reloaded.config.use_qk_norm)
            self.assertIsNone(reloaded.model.layers[0].self_attn.q_norm)
            self.assertEqual(reloaded.ike_meta["payload_sha256"], hdr["payload_sha256"])
            self.assertEqual(reloaded.ike_meta["lineage"]["cycle"], 1)

            # Divergence audit handles use_qk_norm=False without crashing
            audit = audit_model_divergence(reloaded, model)
            self.assertIn("summary", audit)

            # Force a deterministic multi-byte UTF-8 sequence ("—→") via incremental ByteBPE streaming
            target_bytes = "ok —→!".encode("utf-8")
            seq_iter = iter(list(target_bytes) + [rtok.eos_token_id])
            with patch("ancestor.native_engine._sample_next_token", side_effect=lambda *a, **k: next(seq_iter)):
                stream, stats = stream_generate(reloaded, rtok, [1, 2], max_new_tokens=32, stop_strings=())
                emitted = "".join(stream)
            self.assertEqual(emitted, "ok —→!")
            self.assertEqual(stats["stopped_by"], "eos")

            # Web UI info_payload surfaces payload_sha256 & lineage from ike_meta
            runtime = FatherSonRuntime(reloaded, rtok)
            state = IkeWebState(runtime=runtime, model_label="scratch-v2.ike")
            info = state.info_payload()
            self.assertEqual(info["payload_sha256"], hdr["payload_sha256"])
            self.assertEqual(info["lineage"]["from_scratch"], True)

    def test_lora_inject_and_merge_on_fused_v2_model(self):
        from ancestor.base_transfer import LoRAConfig, inject_lora, merge_lora

        model, _tok = _build_tiny_byte_bpe_v2()
        info = inject_lora(model, LoRAConfig(r=4, alpha=8.0))
        self.assertGreaterEqual(info["wrapped_layers"], 4)
        self.assertTrue(any("qkv_proj" in n for n in info["layer_names"]))
        self.assertTrue(any("gate_up_proj" in n for n in info["layer_names"]))
        merged = merge_lora(model)
        self.assertEqual(merged, info["wrapped_layers"])

    def test_model_store_sovereign_and_env_priority(self):
        from ancestor import model_store as store

        with tempfile.TemporaryDirectory() as home:
            root = Path(home) / ".ike" / "models"
            legacy = root / store.NAME
            preview = root / "v2-preview" / store.NAME
            sovereign = root / "sovereign" / store.NAME
            custom = Path(home) / "custom-ike.ike"
            with patch("pathlib.Path.home", return_value=Path(home)), patch.dict(os.environ, {"IKE_MODEL_PATH": ""}):
                self.assertIsNone(store.resolve_installed_model())
                root.mkdir(parents=True)
                legacy.touch()
                self.assertEqual(store.resolve_installed_model(), legacy)
                preview.parent.mkdir(parents=True)
                preview.touch()
                self.assertEqual(store.resolve_installed_model(), preview)
                sovereign.parent.mkdir(parents=True)
                sovereign.touch()
                self.assertEqual(store.resolve_installed_model(), sovereign)
                custom.touch()
                with patch.dict(os.environ, {"IKE_MODEL_PATH": str(custom)}):
                    self.assertEqual(store.resolve_installed_model(), custom)


    def test_build_sovereign_byte_bpe_preserves_exact_english_segmentation_and_logits(self):
        from ancestor.byte_transplant import build_sovereign_byte_bpe, transplant
        from ancestor.native_engine import SovereignTokenizer, _build_bytes_to_unicode

        b2u, _ = _build_bytes_to_unicode()
        vocab = {}
        merges = []

        def add_tok(s):
            if s not in vocab:
                vocab[s] = len(vocab)
            return vocab[s]

        for b in range(256):
            add_tok(b2u[b])

        def add_chain(word):
            raw = "".join(b2u[b] for b in word.encode("utf-8"))
            cur = raw[0]
            for nxt in raw[1:]:
                m = cur + nxt
                if m not in vocab:
                    merges.append(f"{cur} {nxt}")
                    add_tok(m)
                cur = m

        for w in (
            "A", " visitor", " entered", " the", " workshop", " on", " a", " rainy", " afternoon",
            "Clear", " definitions", " keep", " serious", " argument", " anchored", " to", " reality",
            "def", " fib", "return", "你好世界", "Москва", "مرحبا",
        ):
            add_chain(w)
        eos_id = len(vocab)
        donor = SovereignTokenizer(
            {
                "version": "1.0",
                "normalizer": {"type": "NFC"},
                "pre_tokenizer": {"type": "ByteLevel"},
                "added_tokens": [{"id": eos_id, "content": "<|endoftext|>", "special": True}],
                "model": {"type": "BPE", "vocab": vocab, "merges": merges},
            },
            eos_token_id=eos_id,
        )
        cfg = SovereignConfig(
            vocab_size=eos_id + 1,
            hidden_size=48,
            intermediate_size=96,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=12,
            tie_word_embeddings=True,
            bos_token_id=eos_id,
            eos_token_id=eos_id,
        )
        model = SovereignLM.from_scratch(cfg, seed=13).eval()
        probe = "A visitor entered the workshop on a rainy afternoon. Clear definitions keep serious argument anchored to reality."
        donor_ids = donor.encode(probe, add_special_tokens=False)
        with torch.inference_mode():
            donor_logits, _ = model(torch.tensor([donor_ids], dtype=torch.long))

        native_bpe = build_sovereign_byte_bpe(donor, ["Clear definitions keep serious argument."], limit=420)
        new_model, new_tok, rep = transplant(model, donor, native_bpe, preserve_norm=True)
        self.assertEqual(rep["composed_rows"], 0)
        self.assertEqual(rep["exact_rows"], new_tok.base_vocab_size)
        # Foreign multi-byte tokens must be stripped out of merges
        expanded = new_tok._expansions()
        self.assertNotIn("你好世界".encode("utf-8"), expanded)
        self.assertNotIn("Москва".encode("utf-8"), expanded)
        # English segmentation must match donor piece-for-piece
        new_ids = new_tok.encode(probe)
        self.assertEqual(
            [donor.decode([i]) for i in donor_ids],
            [new_tok.decode([i]) for i in new_ids],
        )
        # Logits on every kept English token must match donor logits exactly
        with torch.inference_mode():
            new_logits, _ = new_model(torch.tensor([new_ids], dtype=torch.long))
        for pos, (oid, nid) in enumerate(zip(donor_ids[1:], new_ids[1:])):
            self.assertAlmostEqual(
                float(donor_logits[0, pos, oid]),
                float(new_logits[0, pos, nid]),
                places=4,
            )

    def test_quantize_int8_cpu_preserves_top1_on_outlier_rotated_fused_v2(self):
        from ancestor.architecture_surgery import sovereignize_model
        from ancestor.native_engine import quantize_int8_cpu

        cfg = SovereignConfig(
            vocab_size=512,
            hidden_size=128,
            intermediate_size=384,
            num_hidden_layers=4,
            num_attention_heads=8,
            num_key_value_heads=4,
            head_dim=16,
            tie_word_embeddings=True,
            fused_projections=False,
        )
        model = SovereignLM.from_scratch(cfg, seed=42)
        with torch.no_grad():
            model.model.norm.weight[:4].fill_(15.0)
            for layer in model.model.layers:
                layer.input_layernorm.weight[:4].fill_(12.0)
                layer.post_attention_layernorm.weight[:4].fill_(12.0)
                layer.self_attn.q_proj.weight.mul_(4.0)
                layer.self_attn.k_proj.weight.mul_(4.0)
                layer.self_attn.v_proj.weight.mul_(0.25)
                layer.mlp.up_proj.weight[:4].mul_(15.0)
                layer.mlp.gate_proj.weight[:4].mul_(15.0)
                layer.mlp.down_proj.weight[:, :4].mul_(0.05)

        inp = torch.randint(1, 256, (1, 32))
        model_sov, _ = sovereignize_model(model, verification_seqs=[inp[0].tolist()], seed=2026)
        model_sov.eval().float()
        with torch.inference_mode():
            ref, _ = model_sov(inp)
        q_model = quantize_int8_cpu(model_sov, inplace=False)
        with torch.inference_mode():
            q_out, _ = q_model(inp)
        top1 = float((q_out.argmax(-1) == ref.argmax(-1)).float().mean().item())
        self.assertGreaterEqual(top1, 0.90)
        self.assertLess(float((q_out - ref).abs().mean().item()), 0.15)


if __name__ == "__main__":
    unittest.main()


