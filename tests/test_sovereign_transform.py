from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from ancestor.architecture_surgery import (
    SovereignBF16AdamW,
    SurgerySpec,
    measure_weight_rewrite,
    partition_parameter_blocks,
    rewrite_architecture,
    snapshot_weight_fingerprints,
    sovereignize_model,
)
from ancestor.base_transfer import sovereignize_checkpoint
from ancestor.context import ContextBuilder
from ancestor.controller import Controller
from ancestor.corpus import Corpus
from ancestor.father_son import FatherSonRuntime
from ancestor.governance import Constitution
from ancestor.ledger import LearningLedger
from ancestor.native_engine import (
    SovereignConfig,
    SovereignLM,
    SovereignTokenizer,
    _build_bytes_to_unicode,
    load_ike_model,
    quantize_int8_cpu,
    save_ike_model,
)
from ancestor.public_training_setup import OWNER_THREE_AXIOMS
from ancestor.tokenizer import ByteBPE
from ancestor.topic_memory import ContextualSimilarity
from ancestor.vocab_surgery import VocabSurgerySpec, prune_sovereign_vocab


def _make_multilingual_bpe_dict() -> tuple[dict, int]:
    """Build a realistic Byte-Level BPE tokenizer containing English, code, CJK, Cyrillic, Arabic, and Qwen specials."""
    b2u, _ = _build_bytes_to_unicode()
    vocab: dict[str, int] = {}
    merges: list[str] = []

    def add_tok(s: str) -> int:
        if s not in vocab:
            vocab[s] = len(vocab)
        return vocab[s]

    for b in range(33, 127):
        add_tok(b2u[b])
    for b in range(0, 33):
        add_tok(b2u[b])
    for b in range(127, 256):
        add_tok(b2u[b])

    def enc_str(text: str) -> str:
        return "".join(b2u[b] for b in text.encode("utf-8"))

    def add_chain(word: str) -> None:
        raw = enc_str(word)
        cur = raw[0]
        for nxt in raw[1:]:
            merged = cur + nxt
            if merged not in vocab:
                merges.append(f"{cur} {nxt}")
                add_tok(merged)
            cur = merged

    for w in (
        "hello", " world", "Clear", " definitions", " keep", " argument", " anchored",
        "def", " fib", "return", " Python", " function", " Honor", " God", " truth",
        "14", " plus", " equals", "—", "¶15", "→",
    ):
        add_chain(w)

    for foreign in (
        "你好世界", "深度学习", "人工智能", "Москва", "привет", "مرحبا", "العربية", "🚀🔥",
    ):
        add_chain(foreign)

    eos_id = len(vocab)
    im_end_id = eos_id + 1
    im_start_id = eos_id + 2
    added_tokens = [
        {"id": eos_id, "content": "<|endoftext|>", "special": True},
        {"id": im_end_id, "content": "<|im_end|>", "special": True},
        {"id": im_start_id, "content": "<|im_start|>", "special": True},
    ]
    tok_dict = {
        "version": "1.0",
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {"type": "ByteLevel"},
        "added_tokens": added_tokens,
        "model": {"type": "BPE", "vocab": vocab, "merges": merges},
    }
    return tok_dict, eos_id


def _tiny_cfg(
    *,
    vocab_size: int,
    layers: int = 4,
    hidden: int = 64,
    intermediate: int = 128,
    heads: int = 4,
    kv_heads: int = 2,
    attention_bias: bool = False,
) -> SovereignConfig:
    return SovereignConfig(
        vocab_size=vocab_size,
        hidden_size=hidden,
        intermediate_size=intermediate,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        head_dim=hidden // heads,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        max_position_embeddings=256,
        tie_word_embeddings=True,
        attention_bias=attention_bias,
    )


class TestVocabAndBasisSovereignTransform(unittest.TestCase):
    def test_vocab_pruning_preserves_bpe_closure_and_exact_kept_logits(self):
        torch.manual_seed(7)
        tok_dict, eos_id = _make_multilingual_bpe_dict()
        orig_vocab_size = eos_id + 3
        orig_tok = SovereignTokenizer(tok_dict, eos_token_id=eos_id)
        model = SovereignLM(_tiny_cfg(vocab_size=orig_vocab_size))
        model.eval()

        english_sample = "Clear definitions keep argument anchored. def fib(n): return n"
        old_ids = orig_tok.encode(english_sample, add_special_tokens=False)
        with torch.inference_mode():
            old_logits, _ = model(torch.tensor([old_ids], dtype=torch.long))

        pruned_model, new_tok, rep = prune_sovereign_vocab(
            model,
            orig_tok,
            corpus_texts=[english_sample, "Honor God and seek truth."],
            spec=VocabSurgerySpec(target_vocab_size=340),
        )
        self.assertFalse(rep["skipped"])
        self.assertLess(pruned_model.config.vocab_size, orig_vocab_size)
        self.assertEqual(pruned_model.config.vocab_size, rep["vocab_after"])
        self.assertEqual(rep["pad_rows"], 0)
        self.assertNotIn("<|im_end|>", new_tok._vocab)
        self.assertNotIn("<|endoftext|>", new_tok._vocab)
        self.assertIn("<|ike_eos|>", new_tok._vocab)
        self.assertIn("<|ike_end|>", new_tok._vocab)
        self.assertEqual(new_tok.eos_token_id, new_tok._vocab["<|ike_eos|>"])

        for sample in (english_sample, "Honor God — ¶15 → truth", "你好世界 Москва 🚀"):
            encoded = new_tok.encode(sample, add_special_tokens=False)
            self.assertEqual(new_tok.decode(encoded, skip_special_tokens=True), sample)

        new_ids = new_tok.encode(english_sample, add_special_tokens=False)
        self.assertEqual(len(new_ids), len(old_ids))
        with torch.inference_mode():
            new_logits, _ = pruned_model(torch.tensor([new_ids], dtype=torch.long))
        old_to_new = {
            orig_tok._vocab[t]: new_tok._vocab[t]
            for t in new_tok._vocab
            if t in orig_tok._vocab
        }
        old_cols = torch.tensor(list(old_to_new.keys()), dtype=torch.long)
        new_cols = torch.tensor(list(old_to_new.values()), dtype=torch.long)
        max_diff = (old_logits[:, :, old_cols] - new_logits[:, :, new_cols]).abs().max().item()
        self.assertLess(max_diff, 1e-5)

    def test_orthogonal_basis_transform_and_fusion_exact_in_fp32_and_bf16(self):
        for dt, bias in ((torch.float32, False), (torch.float32, True), (torch.bfloat16, False)):
            with self.subTest(dtype=str(dt), attention_bias=bias):
                torch.manual_seed(19)
                model = SovereignLM(_tiny_cfg(vocab_size=320, layers=4, hidden=64, intermediate=128, heads=8, kv_heads=2, attention_bias=bias)).to(dtype=dt)
                with torch.no_grad():
                    model.model.norm.weight.uniform_(0.6, 1.8)
                    for layer in model.model.layers:
                        layer.input_layernorm.weight.uniform_(0.6, 1.8)
                        layer.post_attention_layernorm.weight.uniform_(0.6, 1.8)
                        if bias:
                            layer.self_attn.q_proj.bias.normal_(0, 0.1)
                            layer.self_attn.k_proj.bias.normal_(0, 0.1)
                            layer.self_attn.v_proj.bias.normal_(0, 0.1)
                            layer.self_attn.o_proj.bias.normal_(0, 0.1)

                seqs = [[3, 12, 44, 7, 19, 88, 5], [10, 22, 6, 15, 71, 4, 9]]
                model, rep = sovereignize_model(model, verification_seqs=seqs, seed=20260401)
                self.assertTrue(model.config.fused_projections)
                self.assertFalse(model.config.tie_word_embeddings)
                self.assertEqual(model.config.model_type, "ike_sovereign_v2")
                self.assertIsNotNone(model.lm_head)
                self.assertEqual(rep["verification"]["top1_agreement_pct"], 100.0)
                if dt == torch.float32:
                    self.assertLess(rep["verification"]["max_logit_abs_diff"], 1e-4)
                self.assertLess(abs(rep["verification"]["embed_cosine_vs_pre_transform"]), 0.18)
                self.assertLess(abs(rep["verification"]["layer0_down_cosine_vs_pre_transform"]), 0.18)

                inp = torch.tensor([seqs[0]], dtype=torch.long)
                model.eval()
                with torch.inference_mode():
                    full_lg, _ = model(inp)
                    cache = model.make_kv_cache(max_seq_len=64)
                    prefill_lg, _ = model(inp[:, :-2], kv_cache=cache)
                    step1_lg, _ = model(inp[:, -2:-1], kv_cache=cache)
                    step2_lg, _ = model(inp[:, -1:], kv_cache=cache)
                    cached_lg = torch.cat((prefill_lg, step1_lg, step2_lg), dim=1)
                    tol = 1e-4 if dt == torch.float32 else 0.5
                    self.assertLess((full_lg.float() - cached_lg.float()).abs().max().item(), tol)

    def test_full_end_to_end_pipeline_ike_v2_training_runtime_similarity_and_int8(self):
        torch.manual_seed(31)
        tok_dict, eos_id = _make_multilingual_bpe_dict()
        orig_vocab = eos_id + 3
        tok = SovereignTokenizer(tok_dict, eos_token_id=eos_id)
        model = SovereignLM(_tiny_cfg(vocab_size=orig_vocab, layers=6, hidden=64, intermediate=128, heads=4, kv_heads=2))

        corpus_samples = [
            "Clear definitions keep argument anchored to truth.",
            "def fib(n): return n",
            "Honor God and love your kin.",
        ]
        model, tok, vocab_rep = prune_sovereign_vocab(
            model, tok, corpus_texts=corpus_samples, spec=VocabSurgerySpec(target_vocab_size=340)
        )

        calib = [tok.encode(s, add_special_tokens=False) for s in corpus_samples]
        model, surg_rep = rewrite_architecture(
            model,
            calib,
            spec=SurgerySpec(target_layers=4, target_intermediate_size=96, protect_first_layers=1, protect_last_layers=1, calibration_samples=3),
            in_place=True,
        )
        self.assertEqual(model.config.num_hidden_layers, 4)
        self.assertEqual(model.config.intermediate_size, 96)

        model, sov_rep = sovereignize_model(model, verification_seqs=calib, seed=777)
        self.assertEqual(sov_rep["verification"]["top1_agreement_pct"], 100.0)
        self.assertLess(sov_rep["verification"]["max_logit_abs_diff"], 1e-4)

        before_fp = snapshot_weight_fingerprints(model)
        blocks = partition_parameter_blocks(model, num_blocks=2)
        self.assertEqual(
            len({id(p) for b in blocks for _, p in b}),
            len(list(model.parameters())),
        )
        inp = torch.tensor([tok.encode(corpus_samples[0], add_special_tokens=False) + [tok.eos_token_id]], dtype=torch.long)
        model.train()
        first_loss = None
        last_loss = None
        for block in blocks:
            for p in model.parameters():
                p.requires_grad = False
            active = [p for _, p in block]
            for p in active:
                p.requires_grad = True
            opt = SovereignBF16AdamW(active, lr=4e-3, weight_decay=0.01)
            for _ in range(4):
                opt.zero_grad(set_to_none=True)
                _, loss = model(inp, labels=inp)
                if first_loss is None:
                    first_loss = float(loss.item())
                loss.backward()
                opt.step()
                last_loss = float(loss.item())
        for p in model.parameters():
            p.requires_grad = True
        self.assertLess(last_loss, first_loss)
        audit = measure_weight_rewrite(model, before_fp)
        self.assertEqual(audit["mutated_pct"], 100.0)
        self.assertGreater((model.model.embed_tokens.weight - model.lm_head.weight).abs().max().item(), 1e-4)

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            ike_v2 = td_path / "ike-sovereign-v2.ike"
            info = save_ike_model(model, tok, ike_v2, dtype=torch.float32, lineage={"vocab": vocab_rep, "basis": sov_rep})
            self.assertEqual(info["format"], "ike-sovereign-v2")

            reloaded, rtok, hdr = load_ike_model(ike_v2, device="cpu", dtype=torch.float32, verify_sha256=True)
            self.assertEqual(hdr["format"], "ike-sovereign-v2")
            tensor_keys = list(hdr["tensors"].keys())
            self.assertIn("tok_emb", tensor_keys)
            self.assertIn("out_head", tensor_keys)
            self.assertIn("blk.0.attn.qkv.w", tensor_keys)
            self.assertIn("blk.0.ffn.gate_up", tensor_keys)
            for legacy in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "model.layers."):
                self.assertFalse(any(legacy in k for k in tensor_keys), f"Found legacy key {legacy} in {tensor_keys}")

            reloaded.eval()
            model.eval()
            with torch.inference_mode():
                lg_orig, _ = model(inp)
                lg_reloaded, _ = reloaded(inp)
                self.assertLess((lg_orig - lg_reloaded).abs().max().item(), 1e-6)

            sim = ContextualSimilarity(rtok, reloaded)
            scores = sim.sentences("Clear definitions", ["Clear definitions keep argument anchored", "def fib(n)"])
            self.assertIsNotNone(scores)
            self.assertEqual(len(scores), 2)

            src = td_path / "work.txt"
            src.write_text("1. Honor God.\n2. Love your kin.", encoding="utf-8")
            corpus = Corpus(td_path / "corpus")
            corpus.ingest_text(src, "WORK-001", "Test Work")
            constitution = Constitution(OWNER_THREE_AXIOMS)
            ledger = LearningLedger(td_path / "ledger.jsonl")
            controller = Controller(corpus, ContextBuilder(ByteBPE([]), constitution, 1024), ledger, constitution)
            rt = FatherSonRuntime(reloaded, rtok, controller=controller, max_seq_len=128)
            resp = rt.ask("Clear definitions")
            self.assertEqual(resp.rail, "direct")
            q_model = quantize_int8_cpu(reloaded)
            q_rt = FatherSonRuntime(q_model, rtok, controller=controller, max_seq_len=128)
            q_resp = q_rt.ask("Honor God")
            self.assertEqual(q_resp.rail, "direct")

            v1_model = SovereignLM(_tiny_cfg(vocab_size=orig_vocab, layers=2, hidden=64, intermediate=96, heads=4, kv_heads=2))
            v1_tok = SovereignTokenizer(tok_dict, eos_token_id=eos_id)
            v1_path = td_path / "legacy-v1.ike"
            v2_out = td_path / "converted-v2.ike"
            save_ike_model(v1_model, v1_tok, v1_path, dtype=torch.float32)
            conv_rep = sovereignize_checkpoint(v1_path, v2_out, target_vocab_size=340, basis_seed=99)
            self.assertEqual(conv_rep["vocab_surgery"]["method"], "ike-byte-bpe-v1")
            self.assertEqual(conv_rep["format"], "ike-sovereign-v2")
            self.assertEqual(conv_rep["basis_sovereignization"]["verification"]["top1_agreement_pct"], 100.0)




class TestNativeByteBPE(unittest.TestCase):
    def test_byte_identity_untied_head_roundtrip_and_runtime(self):
        from ancestor.byte_transplant import transplant
        from ancestor.native_engine import stream_generate
        from dataclasses import replace
        from unittest.mock import patch
        raw,eos = _make_multilingual_bpe_dict()
        donor = SovereignTokenizer(raw, eos_token_id=eos)
        model = SovereignLM(replace(_tiny_cfg(vocab_size=eos+3,layers=2),tie_word_embeddings=False))
        table = ByteBPE([(120,121)])
        old_ids = donor.encode("xy")
        emb = model.model.embed_tokens.weight.clone()
        head = model.lm_head.weight.clone()
        model,tok,report = transplant(model,donor,table)
        torch.testing.assert_close(model.lm_head.weight[256], head[old_ids].mean(0))
        torch.testing.assert_close(model.model.embed_tokens.weight[256], emb[old_ids].mean(0))
        torch.testing.assert_close(model.model.embed_tokens.weight[tok.eos_token_id],emb[eos])
        self.assertGreaterEqual(report["exact_rows"],256)
        self.assertTrue(set(tok.encode("<|END|>")).isdisjoint(tok.stop_token_ids))
        sample = "".join(map(chr,range(128)))+" ∑ θεός → £ <|END|>\nprint(1)"
        self.assertEqual(tok.decode(tok.encode(sample)),sample)
        model,meta = sovereignize_model(model)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"native.ike"
            save_ike_model(model,tok,path,dtype=torch.float32)
            reloaded,rt,hdr = load_ike_model(path,dtype=torch.float32)
            self.assertIsInstance(rt,ByteBPE)
            self.assertEqual(rt.digest(),tok.digest())
            self.assertEqual(hdr["tokenizer"]["kind"],"ike-byte-bpe-v1")
            self.assertEqual(rt.decode(rt.encode(sample)),sample)
            with patch("ancestor.native_engine._sample_next_token",side_effect=[*rt.encode("Σ"),rt.eos_token_id]):
                it,stats = stream_generate(reloaded,rt,[97],max_new_tokens=5)
                self.assertEqual("".join(it),"Σ")
            quant = quantize_int8_cpu(reloaded)
            runtime = FatherSonRuntime(quant,rt)
            self.assertTrue(runtime._prefix_tokens)
            self.assertEqual(runtime.ask("Hello").rail,"direct")

    def test_spectrum_changes_without_logit_drift(self):
        from ancestor.architecture_surgery import balance_attention_spectra
        model = SovereignLM(_tiny_cfg(vocab_size=300,layers=2,attention_bias=True)).eval()
        inp = torch.tensor([[1,9,11,27]])
        with torch.no_grad():
            model.model.layers[0].self_attn.v_proj.weight.mul_(16)
            before = model(inp)[0]
            report = balance_attention_spectra(model)
            self.assertLess(report[0]["scale"],1)
            torch.testing.assert_close(model(inp)[0],before)


    def test_full_matrix_spectral_and_norm_divergence_with_zero_logit_drift(self):
        import copy
        from ancestor.divergence_audit import audit_model_divergence

        torch.manual_seed(77)
        model = SovereignLM(_tiny_cfg(vocab_size=320, layers=2, hidden=64, intermediate=128, heads=8, kv_heads=2, attention_bias=True))
        with torch.no_grad():
            model.model.norm.weight.uniform_(0.7, 1.5)
            for layer in model.model.layers:
                layer.input_layernorm.weight.uniform_(0.7, 1.5)
                layer.post_attention_layernorm.weight.uniform_(0.7, 1.5)
                layer.self_attn.q_norm.weight.uniform_(0.7, 1.5)
                layer.self_attn.k_norm.weight.uniform_(0.7, 1.5)
                layer.self_attn.q_proj.bias.normal_(0, 0.1)
                layer.self_attn.k_proj.bias.normal_(0, 0.1)
                layer.self_attn.v_proj.bias.normal_(0, 0.1)
                layer.self_attn.o_proj.bias.normal_(0, 0.1)

        reference = copy.deepcopy(model).eval()
        seqs = [[4, 15, 29, 8, 63, 12], [9, 31, 7, 14, 55, 2]]
        transformed, rep = sovereignize_model(model, verification_seqs=seqs, seed=20260401)
        self.assertEqual(rep["verification"]["top1_agreement_pct"], 100.0)
        self.assertLess(rep["verification"]["max_logit_abs_diff"], 1e-4)
        self.assertTrue(rep["basis_transform"]["reweight_norms"])
        self.assertTrue(rep["basis_transform"]["scale_vo_heads"])
        self.assertTrue(rep["basis_transform"]["reweight_qk_norms"])

        # Confirm RMSNorms are randomized positive diagonals rather than flat 1.0
        self.assertGreater(float(transformed.model.norm.weight.std().item()), 0.05)
        self.assertGreater(float(transformed.model.layers[0].input_layernorm.weight.std().item()), 0.05)
        self.assertGreater(float(transformed.model.layers[0].post_attention_layernorm.weight.std().item()), 0.05)

        audit = audit_model_divergence(transformed, reference)
        self.assertEqual(audit["summary"]["exact_identical_tensors"], 0)
        self.assertGreater(audit["summary"]["mean_spectrum_relative_l2_diff"], 0.05)
        self.assertGreater(audit["summary"]["min_norm_relative_l2_diff"], 0.05)
        for suffix in (
            "layer.0.attn.q_proj",
            "layer.0.attn.k_proj",
            "layer.0.attn.v_proj",
            "layer.0.attn.o_proj",
            "layer.0.mlp.gate_proj",
            "layer.0.mlp.up_proj",
            "layer.0.mlp.down_proj",
            "lm_head",
        ):
            self.assertGreater(audit["tensors"][suffix]["spectrum_relative_l2_diff"], 0.02, suffix)

    def test_preserve_norm_transplant_and_embedding_warmup(self):
        from ancestor.byte_transplant import transplant
        from ancestor.base_transfer import _run_embedding_warmup
        from dataclasses import replace

        torch.manual_seed(101)
        raw, eos = _make_multilingual_bpe_dict()
        donor = SovereignTokenizer(raw, eos_token_id=eos)
        model = SovereignLM(replace(_tiny_cfg(vocab_size=eos + 3, layers=2), tie_word_embeddings=False))
        table = ByteBPE([(120, 121), (256, 122)])  # "xy", "xyz"
        old_ids = donor.encode("xyz")
        self.assertGreater(len(old_ids), 1)
        expected_norm = float(model.model.embed_tokens.weight[old_ids].detach().float().norm(dim=-1).mean().item())

        model, tok, rep = transplant(model, donor, table, preserve_norm=True)
        self.assertTrue(rep["norm_preserved"])
        actual_norm = float(model.model.embed_tokens.weight[257].detach().float().norm().item())
        self.assertAlmostEqual(actual_norm, expected_norm, places=4)

        before_block = model.model.layers[0].mlp.down_proj.weight.detach().clone()
        before_emb = model.model.embed_tokens.weight.detach().clone()
        records = [{"kind": "continuation", "text": "Honor God and seek truth in xyz."}]
        warm = _run_embedding_warmup(
            model,
            tok,
            records,
            steps=4,
            grad_accum=1,
            max_length=64,
            lr=1e-2,
            device=torch.device("cpu"),
        )
        self.assertFalse(warm["skipped"])
        self.assertEqual(warm["steps"], 4)
        self.assertLess(warm["last_loss"], warm["first_loss"])
        self.assertTrue(torch.equal(model.model.layers[0].mlp.down_proj.weight.detach(), before_block))
        self.assertGreater((model.model.embed_tokens.weight.detach() - before_emb).abs().max().item(), 1e-5)

    def test_continuous_sovereign_training_cycles_and_divergence_audit(self):
        from ancestor.byte_transplant import transplant
        from ancestor.base_transfer import continue_sovereign_training
        from ancestor.divergence_audit import audit_checkpoint_files
        import json

        torch.manual_seed(202)
        raw, eos = _make_multilingual_bpe_dict()
        donor = SovereignTokenizer(raw, eos_token_id=eos)
        base_model = SovereignLM(_tiny_cfg(vocab_size=eos + 3, layers=2, hidden=64, intermediate=96, heads=4, kv_heads=2))
        table = ByteBPE.train(["Honor God and seek truth. Calvin, Hooker, Knox, Mises, Hayek, Friedman."], target_base_vocab_size=300)
        model, tok, vocab_rep = transplant(base_model, donor, table, preserve_norm=True)
        model, sov_rep = sovereignize_model(model, seed=20260401)

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            cycle0_path = td_path / "cycle0.ike"
            save_ike_model(
                model,
                tok,
                cycle0_path,
                dtype=torch.float32,
                lineage={"vocab_surgery": vocab_rep, "basis_sovereignization": sov_rep, "continuation_cycle": 0, "cumulative_full_param_steps": 4},
            )
            corpus_dir = td_path / "corpus"
            corpus = Corpus(corpus_dir)
            work_txt = td_path / "work.txt"
            work_txt.write_text(
                "1. Honor God.\n2. Love your kin.\n3. Seek truth.\n\n"
                "Clear definitions keep argument anchored to Scripture and sound economics.\n\n"
                "Prices carry local knowledge across voluntary exchange while law rests on God's order.\n",
                encoding="utf-8",
            )
            corpus.ingest_text(work_txt, "WORK-001", "Owner Principles")
            gov_path = td_path / "governance.json"
            Constitution(OWNER_THREE_AXIOMS).save_initial(gov_path)

            out1 = td_path / "cycle1"
            rep1 = continue_sovereign_training(
                resume_ike=cycle0_path,
                data_root=corpus_dir,
                governance_path=gov_path,
                output_dir=out1,
                steps=4,
                num_blocks=2,
                grad_accum=1,
                max_length=64,
                lr=5e-4,
                max_minutes=5,
                skip_public_replay=True,
                skip_exams=True,
            )
            self.assertTrue(rep1["zero_qwen_dependency"])
            self.assertEqual(rep1["continuation_cycle"], 1)
            self.assertEqual(rep1["cumulative_full_param_steps"], 8)
            self.assertEqual(rep1["weight_rewrite_audit"]["mutated_pct"], 100.0)
            self.assertTrue(rep1["ike_binary"]["roundtrip_verified"])

            out2 = td_path / "cycle2"
            rep2 = continue_sovereign_training(
                resume_ike=out1 / "ike-sovereign.ike",
                data_root=corpus_dir,
                governance_path=gov_path,
                output_dir=out2,
                steps=4,
                num_blocks=2,
                grad_accum=1,
                max_length=64,
                lr=5e-4,
                max_minutes=5,
                skip_public_replay=True,
                skip_exams=True,
            )
            self.assertEqual(rep2["continuation_cycle"], 2)
            self.assertEqual(rep2["cumulative_full_param_steps"], 12)
            self.assertEqual(rep2["parent_ike_sha256"], rep1["ike_binary"]["payload_sha256"])

            audit_rep = audit_checkpoint_files(out2 / "ike-sovereign.ike", cycle0_path)
            self.assertTrue(audit_rep["tokenizer"]["candidate_is_native_byte_bpe"])
            self.assertEqual(audit_rep["summary"]["exact_identical_tensors"], 0)
            self.assertGreater(audit_rep["summary"]["mean_spectrum_relative_l2_diff"], 0.0)

if __name__ == "__main__":
    unittest.main()
