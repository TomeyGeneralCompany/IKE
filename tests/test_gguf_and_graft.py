"""End-to-end tests for 4-bit GGUF v3 export, C++ runtime bridge, and zero-training weight grafting."""
from __future__ import annotations

from array import array
import json
import math
from pathlib import Path
import random
import tempfile
import unittest
import zlib

from ancestor.gguf_backend import (
    GGML_TYPE_F32,
    GGML_TYPE_Q4_0,
    GGML_TYPE_Q8_0,
    LlamaCppRuntime,
    _f32_to_raw_ike_bytes,
    _raw_ike_bytes_to_f32,
    dequantize_q4_0,
    dequantize_q8_0,
    export_control_vector_gguf,
    export_ike_to_gguf,
    quantize_f32_to_q4_0,
    quantize_f32_to_q8_0,
    read_gguf_header,
    read_ike_archive,
    write_ike_archive,
)
from ancestor.tokenizer import ByteBPE
from ancestor.weight_graft import (
    apply_closed_form_ffn_edit,
    compute_steering_vectors_from_activations,
    graft_task_vectors,
    splice_ike_layers,
)
from ancestor.zaya_bridge import handle_ollama_chat


def _make_synthetic_ike_v2(
    out_path: Path,
    *,
    seed: int = 1,
    bias_shift: float = 0.0,
    n_layers: int = 2,
    hidden: int = 64,
    inter: int = 128,
    n_heads: int = 4,
    n_kv: int = 2,
    head_dim: int = 16,
) -> Path:
    rng = random.Random(seed)
    tok = ByteBPE.train(["Enoch stands firm against Nimrod. " * 4], target_base_vocab_size=268)
    vocab = tok.vocab_size
    tok_blob = zlib.compress(tok.to_json_bytes(), level=6)
    tok_meta = {
        "kind": "ike-byte-bpe-v1",
        "vocab_size": vocab,
        "eos_token_id": tok.eos_token_id,
        "stop_token_ids": sorted(tok.stop_token_ids),
    }
    cfg = {
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv,
        "head_dim": head_dim,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "max_position_embeddings": 4096,
        "tie_word_embeddings": True,
        "attention_bias": False,
        "bos_token_id": tok.eos_token_id,
        "eos_token_id": tok.eos_token_id,
        "model_type": "ike_sovereign_v2",
        "fused_projections": True,
        "use_qk_norm": True,
    }

    def _mat(rows: int, cols: int, scale: float = 0.25) -> dict:
        vals = array("f", ((rng.uniform(-1.0, 1.0) * scale) + bias_shift for _ in range(rows * cols)))
        return {"dtype": "F32", "shape": [rows, cols], "raw": _f32_to_raw_ike_bytes(vals, "F32")}

    def _vec(n: int, val: float = 1.0) -> dict:
        vals = array("f", (val for _ in range(n)))
        return {"dtype": "F32", "shape": [n], "raw": _f32_to_raw_ike_bytes(vals, "F32")}

    q_dim = n_heads * head_dim
    kv_dim = n_kv * head_dim
    tensors = {
        "tok_emb": _mat(vocab, hidden),
        "final_norm": _vec(hidden, 1.0),
    }
    for i in range(n_layers):
        tensors[f"blk.{i}.norm_a"] = _vec(hidden, 1.0)
        tensors[f"blk.{i}.norm_f"] = _vec(hidden, 1.0)
        tensors[f"blk.{i}.attn.qkv.w"] = _mat(q_dim + 2 * kv_dim, hidden)
        tensors[f"blk.{i}.attn.out.w"] = _mat(hidden, q_dim)
        tensors[f"blk.{i}.attn.qn"] = _vec(head_dim, 1.0)
        tensors[f"blk.{i}.attn.kn"] = _vec(head_dim, 1.0)
        tensors[f"blk.{i}.ffn.gate_up"] = _mat(2 * inter, hidden)
        tensors[f"blk.{i}.ffn.down"] = _mat(hidden, inter)

    write_ike_archive(
        out_path,
        version=2,
        config=cfg,
        tok_meta=tok_meta,
        tok_blob=tok_blob,
        tensors=tensors,
    )
    return out_path


class TestGGUFQuantizationAndExport(unittest.TestCase):
    def test_q8_0_and_q4_0_quantize_roundtrip_accuracy(self):
        rng = random.Random(42)
        vals = array("f", (rng.uniform(-1.0, 1.0) for _ in range(256)))

        q8 = quantize_f32_to_q8_0(vals)
        self.assertEqual(len(q8), (256 // 32) * 34)
        dq8 = dequantize_q8_0(q8)
        max_err8 = max(abs(a - b) for a, b in zip(vals, dq8))
        self.assertLess(max_err8, 0.02)

        q4 = quantize_f32_to_q4_0(vals)
        self.assertEqual(len(q4), (256 // 32) * 18)
        dq4 = dequantize_q4_0(q4)
        max_err4 = max(abs(a - b) for a, b in zip(vals, dq4))
        self.assertLess(max_err4, 0.16)

    def test_export_ike_v2_to_gguf_q4_0_and_q8_0(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            ike_path = _make_synthetic_ike_v2(tdp / "tiny.ike")
            gguf_q4 = tdp / "tiny-q4_0.gguf"
            gguf_f32 = tdp / "tiny-f32.gguf"

            info_q4 = export_ike_to_gguf(ike_path, gguf_q4, quant="q4_0")
            info_f32 = export_ike_to_gguf(ike_path, gguf_f32, quant="f32")

            self.assertEqual(info_q4["quant"], "Q4_0")
            self.assertEqual(info_q4["architecture"], "qwen3")
            self.assertLess(info_q4["bytes"], info_f32["bytes"] * 0.45)

            hdr = read_gguf_header(gguf_q4)
            self.assertEqual(hdr["version"], 3)
            self.assertEqual(hdr["metadata"]["general.architecture"], "qwen3")
            self.assertEqual(hdr["metadata"]["qwen3.block_count"], 2)
            self.assertEqual(hdr["metadata"]["qwen3.embedding_length"], 64)
            self.assertEqual(len(hdr["metadata"]["tokenizer.ggml.tokens"]), hdr["metadata"]["qwen3.vocab_size"])

            tensors = hdr["tensors"]
            # Fused v2 tensors must be unfused into standard GGUF names
            for expected in (
                "token_embd.weight",
                "output_norm.weight",
                "blk.0.attn_q.weight",
                "blk.0.attn_k.weight",
                "blk.0.attn_v.weight",
                "blk.0.attn_output.weight",
                "blk.0.attn_q_norm.weight",
                "blk.0.attn_k_norm.weight",
                "blk.0.ffn_gate.weight",
                "blk.0.ffn_up.weight",
                "blk.0.ffn_down.weight",
            ):
                self.assertIn(expected, tensors)

            # 1D norms stay F32; 2D weights quantize to Q4_0 with reversed GGML dims [in, out]
            self.assertEqual(tensors["output_norm.weight"]["type_id"], GGML_TYPE_F32)
            self.assertEqual(tensors["blk.0.attn_q_norm.weight"]["type_id"], GGML_TYPE_F32)
            self.assertEqual(tensors["blk.0.ffn_down.weight"]["type_id"], GGML_TYPE_Q4_0)
            self.assertEqual(tensors["blk.0.ffn_down.weight"]["ggml_dims"], [128, 64])
            self.assertEqual(tensors["blk.0.ffn_down.weight"]["shape_row_major"], [64, 128])

    def test_llamacpp_runtime_works_directly_with_zaya_bridge(self):
        rt = LlamaCppRuntime(
            "/tmp/nonexistent.gguf",
            threads=4,
            inject_runner=lambda prompt, max_toks, temp, stops: '{"ok": true, "summary": "Grounded C++ reply."}',
        )
        res = handle_ollama_chat(
            rt,
            {
                "model": "ike-sovereign:latest",
                "messages": [{"role": "user", "content": "Return JSON status."}],
                "format": "json",
            },
        )
        parsed = json.loads(res["message"]["content"])
        self.assertTrue(parsed["ok"])
        self.assertEqual(rt.threads, 4)


class TestZeroTrainingWeightGrafting(unittest.TestCase):
    def test_ties_task_vector_grafting_updates_weights_and_preserves_integrity(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            base_p = _make_synthetic_ike_v2(tdp / "base.ike", seed=7, bias_shift=0.0)
            target_p = _make_synthetic_ike_v2(tdp / "target.ike", seed=7, bias_shift=0.0)
            donor1_p = _make_synthetic_ike_v2(tdp / "donor1.ike", seed=7, bias_shift=0.40)
            donor2_p = _make_synthetic_ike_v2(tdp / "donor2.ike", seed=7, bias_shift=0.20)
            out_p = tdp / "grafted.ike"

            rep = graft_task_vectors(
                target_p,
                [
                    {"base": base_p, "donor": donor1_p, "alpha": 0.5},
                    {"base": base_p, "donor": donor2_p, "alpha": 0.5},
                ],
                out_p,
                density=1.0,
            )
            self.assertGreater(rep["grafted_tensors"], 10)

            orig = read_ike_archive(target_p, verify_sha256=True)
            grafted = read_ike_archive(out_p, verify_sha256=True)
            # Both donors shifted positively (+0.40 * 0.5 = +0.20 and +0.20 * 0.5 = +0.10 -> mean = +0.15)
            w_orig = _raw_ike_bytes_to_f32(orig["tensors"]["blk.0.ffn.down"]["raw"], "F32")
            w_new = _raw_ike_bytes_to_f32(grafted["tensors"]["blk.0.ffn.down"]["raw"], "F32")
            avg_shift = sum(b - a for a, b in zip(w_orig, w_new)) / len(w_orig)
            self.assertAlmostEqual(avg_shift, 0.15, places=3)
            self.assertEqual(grafted["header"]["lineage"]["weight_grafts"][-1]["method"], "ties_task_vector")

    def test_pass_through_layer_splicing_expands_depth_and_scales_cloned_residuals(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            src_p = _make_synthetic_ike_v2(tdp / "shallow.ike", seed=3, n_layers=2)
            out_p = tdp / "deep.ike"

            rep = splice_ike_layers(src_p, out_p, duplicate_range=(0, 2), residual_scale=0.15)
            self.assertEqual(rep["original_layers"], 2)
            self.assertEqual(rep["new_layers"], 4)
            self.assertEqual(rep["cloned_layers"], 2)

            deep = read_ike_archive(out_p, verify_sha256=True)
            self.assertEqual(deep["config"]["num_hidden_layers"], 4)
            # Cloned layer 2's ffn.down must be 0.15x of original layer 0's ffn.down
            w0 = _raw_ike_bytes_to_f32(deep["tensors"]["blk.0.ffn.down"]["raw"], "F32")
            w2 = _raw_ike_bytes_to_f32(deep["tensors"]["blk.2.ffn.down"]["raw"], "F32")
            for a, b in zip(w0[:32], w2[:32]):
                self.assertAlmostEqual(b, a * 0.15, places=5)

    def test_closed_form_memit_ffn_edit_imprints_multiple_associations(self):
        rng = random.Random(11)
        out_dim, in_dim = 16, 32
        w = array("f", (rng.uniform(-0.2, 0.2) for _ in range(out_dim * in_dim)))
        keys = [[rng.uniform(-1.0, 1.0) for _ in range(in_dim)] for _ in range(3)]
        targets = [[rng.uniform(-1.0, 1.0) for _ in range(out_dim)] for _ in range(3)]

        w_new, stats = apply_closed_form_ffn_edit(w, out_dim, in_dim, keys, targets, ridge_lambda=1e-4)
        self.assertEqual(stats["facts_imprinted"], 3)
        self.assertGreater(stats["pre_residual_norm"], 1.0)
        self.assertLess(stats["post_residual_norm"], stats["pre_residual_norm"] * 0.01)

        # Direct matrix-vector verification: W_new @ keys[0] ~= targets[0]
        for r in range(out_dim):
            got = sum(w_new[r * in_dim + c] * keys[0][c] for c in range(in_dim))
            self.assertAlmostEqual(got, targets[0][r], places=2)

    def test_control_vector_computation_and_gguf_export(self):
        pos = {0: [[1.0, 0.0, 0.0, 0.0], [3.0, 0.0, 0.0, 0.0]], 1: [[0.0, 2.0, 0.0, 0.0]]}
        neg = {0: [[0.0, 0.0, 0.0, 0.0]], 1: [[0.0, 0.0, 0.0, 0.0]]}
        dirs = compute_steering_vectors_from_activations(pos, neg, normalize=True)
        self.assertAlmostEqual(math.sqrt(sum(x * x for x in dirs[0])), 1.0, places=5)
        self.assertAlmostEqual(dirs[0][0], 1.0, places=5)
        self.assertAlmostEqual(dirs[1][1], 1.0, places=5)

        with tempfile.TemporaryDirectory() as td:
            cv_path = Path(td) / "ike-steer.gguf"
            export_control_vector_gguf(dirs, cv_path, model_hint="qwen3")
            hdr = read_gguf_header(cv_path)
            self.assertEqual(hdr["metadata"]["general.architecture"], "controlvector")
            self.assertIn("direction.0", hdr["tensors"])
            self.assertIn("direction.1", hdr["tensors"])
            self.assertEqual(hdr["tensors"]["direction.0"]["type_id"], GGML_TYPE_F32)


if __name__ == "__main__":
    unittest.main()
