"""Mathematical weight, basis, norm, and singular-value spectrum divergence audit for IKE."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import torch
import torch.nn.functional as F

from .native_engine import SovereignLM, load_ike_model, load_sovereign_lm
from .tokenizer import ByteBPE


def _extract_named_matrices(model: SovereignLM) -> dict[str, torch.Tensor]:
    """Extract comparable logical projection & norm tensors from fused or unfused SovereignLM."""
    out: dict[str, torch.Tensor] = {}
    out["embed_tokens"] = model.model.embed_tokens.weight.detach().float().cpu()
    out["model.norm"] = model.model.norm.weight.detach().float().cpu()
    out["lm_head"] = (
        model.lm_head.weight.detach().float().cpu()
        if model.lm_head is not None
        else model.model.embed_tokens.weight.detach().float().cpu()
    )

    for idx, layer in enumerate(model.model.layers):
        p = f"layer.{idx}"
        out[f"{p}.input_layernorm"] = layer.input_layernorm.weight.detach().float().cpu()
        out[f"{p}.post_attention_layernorm"] = layer.post_attention_layernorm.weight.detach().float().cpu()

        attn = layer.self_attn
        if attn.q_norm is not None:
            out[f"{p}.attn.q_norm"] = attn.q_norm.weight.detach().float().cpu()
        if attn.k_norm is not None:
            out[f"{p}.attn.k_norm"] = attn.k_norm.weight.detach().float().cpu()
        if attn.fused:
            q_w, k_w, v_w = attn.qkv_proj.weight.detach().float().cpu().split(
                (attn._q_dim, attn._kv_dim, attn._kv_dim), dim=0
            )
            o_w = attn.out_proj.weight.detach().float().cpu()
        else:
            q_w = attn.q_proj.weight.detach().float().cpu()
            k_w = attn.k_proj.weight.detach().float().cpu()
            v_w = attn.v_proj.weight.detach().float().cpu()
            o_w = attn.o_proj.weight.detach().float().cpu()
        out[f"{p}.attn.q_proj"] = q_w
        out[f"{p}.attn.k_proj"] = k_w
        out[f"{p}.attn.v_proj"] = v_w
        out[f"{p}.attn.o_proj"] = o_w

        mlp = layer.mlp
        if mlp.fused:
            g_w, u_w = mlp.gate_up_proj.weight.detach().float().cpu().chunk(2, dim=0)
        else:
            g_w = mlp.gate_proj.weight.detach().float().cpu()
            u_w = mlp.up_proj.weight.detach().float().cpu()
        out[f"{p}.mlp.gate_proj"] = g_w
        out[f"{p}.mlp.up_proj"] = u_w
        out[f"{p}.mlp.down_proj"] = mlp.down_proj.weight.detach().float().cpu()

    return out


def _top_singular_values(mat: torch.Tensor, top_k: int = 32) -> torch.Tensor:
    """Compute top-k singular values efficiently (exact SVD for small matrices, low-rank SVD for large)."""
    m, n = mat.shape
    min_dim = min(m, n)
    if min_dim <= 256:
        s = torch.linalg.svdvals(mat)
        return s[: min(top_k, s.numel())]
    k = min(top_k, min_dim)
    # Deterministic low-rank randomized SVD via torch.svd_lowrank with fixed seed on CPU
    gen_state = torch.random.get_rng_state()
    try:
        torch.manual_seed(1729)
        _, s, _ = torch.svd_lowrank(mat, q=min(k + 8, min_dim), niter=4)
        return s[:k]
    finally:
        torch.random.set_rng_state(gen_state)


def audit_model_divergence(
    candidate: SovereignLM,
    reference: SovereignLM,
    *,
    sample_layers: tuple[int, ...] | None = None,
    top_k_sv: int = 32,
) -> dict:
    """Measure raw weight, norm, and singular-value spectral divergence between two SovereignLM models."""
    c_cfg, r_cfg = candidate.config, reference.config
    c_mats = _extract_named_matrices(candidate)
    r_mats = _extract_named_matrices(reference)

    common_layers = min(c_cfg.num_hidden_layers, r_cfg.num_hidden_layers)
    if sample_layers is None:
        if common_layers <= 6:
            chosen = tuple(range(common_layers))
        else:
            chosen = tuple(sorted({0, common_layers // 3, (2 * common_layers) // 3, common_layers - 1}))
    else:
        chosen = tuple(i for i in sample_layers if 0 <= i < common_layers)

    keys = ["embed_tokens", "lm_head", "model.norm"]
    for idx in chosen:
        p = f"layer.{idx}"
        keys.extend([
            f"{p}.input_layernorm",
            f"{p}.post_attention_layernorm",
            f"{p}.attn.q_norm",
            f"{p}.attn.k_norm",
            f"{p}.attn.q_proj",
            f"{p}.attn.k_proj",
            f"{p}.attn.v_proj",
            f"{p}.attn.o_proj",
            f"{p}.mlp.gate_proj",
            f"{p}.mlp.up_proj",
            f"{p}.mlp.down_proj",
        ])

    matrix_reports: dict[str, dict] = {}
    cos_vals: list[float] = []
    spec_vals: list[float] = []
    norm_rel_vals: list[float] = []
    exact_identical = 0

    for k in keys:
        if k not in c_mats or k not in r_mats:
            continue
        cm, rm = c_mats[k], r_mats[k]
        entry: dict = {
            "candidate_shape": list(cm.shape),
            "reference_shape": list(rm.shape),
            "shape_changed": tuple(cm.shape) != tuple(rm.shape),
        }
        if tuple(cm.shape) == tuple(rm.shape):
            diff = cm - rm
            ref_norm = float(rm.norm().item())
            rel_l2 = float(diff.norm().item()) / max(ref_norm, 1e-12)
            cos = float(F.cosine_similarity(cm.reshape(1, -1), rm.reshape(1, -1)).item())
            entry["cosine_similarity"] = round(cos, 6)
            entry["relative_l2_diff"] = round(rel_l2, 6)
            if rel_l2 < 1e-6:
                exact_identical += 1
            if cm.ndim == 2:
                cos_vals.append(abs(cos))
            else:
                norm_rel_vals.append(rel_l2)

        if cm.ndim == 2 and rm.ndim == 2:
            sc = _top_singular_values(cm, top_k=top_k_sv)
            sr = _top_singular_values(rm, top_k=top_k_sv)
            n = min(sc.numel(), sr.numel())
            if n > 0:
                sv_rel = float((sc[:n] - sr[:n]).norm().item()) / max(float(sr[:n].norm().item()), 1e-12)
                entry["spectrum_relative_l2_diff"] = round(sv_rel, 6)
                entry["top_sv_candidate"] = round(float(sc[0].item()), 4)
                entry["top_sv_reference"] = round(float(sr[0].item()), 4)
                spec_vals.append(sv_rel)

        matrix_reports[k] = entry

    return {
        "structural": {
            "layers_candidate": c_cfg.num_hidden_layers,
            "layers_reference": r_cfg.num_hidden_layers,
            "ffn_candidate": c_cfg.intermediate_size,
            "ffn_reference": r_cfg.intermediate_size,
            "vocab_candidate": c_cfg.vocab_size,
            "vocab_reference": r_cfg.vocab_size,
            "untied_lm_head": not c_cfg.tie_word_embeddings,
            "fused_projections": bool(c_cfg.fused_projections),
            "model_type": c_cfg.model_type,
        },
        "summary": {
            "sampled_layers": list(chosen),
            "tensors_checked": len(matrix_reports),
            "exact_identical_tensors": exact_identical,
            "mean_abs_weight_cosine": round(sum(cos_vals) / max(1, len(cos_vals)), 6),
            "max_abs_weight_cosine": round(max(cos_vals) if cos_vals else 0.0, 6),
            "mean_spectrum_relative_l2_diff": round(sum(spec_vals) / max(1, len(spec_vals)), 6),
            "min_spectrum_relative_l2_diff": round(min(spec_vals) if spec_vals else 0.0, 6),
            "mean_norm_relative_l2_diff": round(sum(norm_rel_vals) / max(1, len(norm_rel_vals)), 6),
            "min_norm_relative_l2_diff": round(min(norm_rel_vals) if norm_rel_vals else 0.0, 6),
        },
        "tensors": matrix_reports,
    }


def audit_checkpoint_files(
    ike_path: str | Path,
    reference_path_or_id: str | Path,
    *,
    top_k_sv: int = 32,
) -> dict:
    """Load an .ike binary and a reference (.ike or raw -Base model) and compute full divergence report."""
    cand_model, cand_tok, cand_hdr = load_ike_model(ike_path, device="cpu", dtype=torch.float32, verify_sha256=True)
    ref_p = Path(reference_path_or_id)
    if ref_p.is_file() and ref_p.suffix == ".ike":
        ref_model, ref_tok, _ = load_ike_model(ref_p, device="cpu", dtype=torch.float32, verify_sha256=True)
    else:
        ref_model, ref_tok = load_sovereign_lm(str(reference_path_or_id), device="cpu", dtype=torch.float32)

    report = audit_model_divergence(cand_model, ref_model, top_k_sv=top_k_sv)
    report["tokenizer"] = {
        "candidate_is_native_byte_bpe": isinstance(cand_tok, ByteBPE),
        "candidate_vocab_size": cand_tok.vocab_size,
        "candidate_digest": cand_tok.digest() if isinstance(cand_tok, ByteBPE) else None,
        "reference_is_native_byte_bpe": isinstance(ref_tok, ByteBPE),
        "reference_vocab_size": getattr(ref_tok, "vocab_size", None),
        "ike_format": cand_hdr.get("format"),
        "ike_payload_sha256": cand_hdr.get("payload_sha256"),
    }
    return report


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="ancestor.divergence_audit", description="Audit weight and spectral divergence of an .ike model")
    p.add_argument("--ike", required=True, help="Path to candidate .ike model")
    p.add_argument("--reference", required=True, help="Path to reference .ike model or raw -Base model ID/dir")
    p.add_argument("--top-k", type=int, default=32)
    p.add_argument("--out", default=None, help="Optional JSON output path")
    args = p.parse_args(argv)
    report = audit_checkpoint_files(args.ike, args.reference, top_k_sv=args.top_k)
    rendered = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).write_text(rendered, encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
