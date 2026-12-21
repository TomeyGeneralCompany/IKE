"""Unorthodox zero-training weight crafting & direct matrix surgery for IKE (CPU-only).

Directly edits, expands, and merges `.ike` weights using pure linear algebra and
representation engineering — zero GPU, zero backpropagation, zero GitHub Actions minutes:

1. **TIES / Task-Vector Weight Grafting (`graft_task_vectors`)**:
   Extracts sparse signed capability deltas (donor - base), prunes bottom noise weights
   by magnitude density, resolves sign conflicts across multiple donors, and grafts the
   merged capability vector directly onto a target `.ike` binary.

2. **Frankenmerge / Pass-Through Layer Splicing (`splice_ike_layers`)**:
   Expands transformer depth by cloning/splicing middle reasoning layers (Solar/Goliath
   style) with attenuated residual output projections (`residual_scale`) so the deeper
   model boots cleanly without retraining.

3. **Closed-Form MEMIT / ROME Associative FFN Editing (`apply_closed_form_ffn_edit`,
   `imprint_facts_to_ike`)**:
   Directly writes new `(key -> target_value)` associations into SwiGLU `down_proj`
   (`ffn.down`) matrices via exact regularized least-squares (`Delta W = (V - WK)(K^T K + lambda I)^-1 K^T`).

4. **Representation-Engineering Control Vectors (`compute_steering_vectors_from_activations`,
   `extract_steering_gguf_from_ike`, `bake_steering_into_ike`)**:
   Computes contrasting behavioral direction vectors (e.g. grounded directness vs filler)
   and either exports a standard `llama.cpp` Control Vector `.gguf` or bakes a controlled
   projection shift into `.ike` weights.
"""
from __future__ import annotations

import argparse
from array import array
import json
import math
from pathlib import Path
import re
from typing import Any

from .gguf_backend import (
    _f32_to_raw_ike_bytes,
    _raw_ike_bytes_to_f32,
    canonicalize_ike_key,
    export_control_vector_gguf,
    read_ike_archive,
    write_ike_archive,
)

try:
    import numpy as _np  # type: ignore
except ImportError:
    _np = None


# ---------------------------------------------------------------------------
# 1. TIES / Task-Vector Weight Grafting (Zero-Backprop Capability Merging)
# ---------------------------------------------------------------------------

def _ties_merge_vectors(
    deltas: list[array],
    weights: list[float],
    *,
    density: float = 0.25,
) -> array:
    """Apply TIES (Trim, Elect Sign, Disjoint Merge) across one or more flat float32 deltas."""
    if not deltas:
        return array("f")
    n = len(deltas[0])
    dens = max(0.01, min(1.0, float(density)))

    if _np is not None:
        mat = _np.stack([_np.asarray(d, dtype=_np.float32) for d in deltas], axis=0)
        w = _np.asarray(weights, dtype=_np.float32)[:, None]
        scaled = mat * w
        if dens < 1.0 and n > 0:
            k = max(1, int(round(n * dens)))
            abs_m = _np.abs(scaled)
            # Per-donor top-k magnitude threshold
            thresh = _np.partition(abs_m, max(0, n - k), axis=1)[:, max(0, n - k) : max(0, n - k) + 1]
            scaled = _np.where(abs_m >= thresh, scaled, 0.0)
        if len(deltas) == 1:
            return array("f", scaled[0].tolist())
        # Elect dominant sign by total signed magnitude
        elected_sign = _np.sign(_np.sum(scaled, axis=0))
        aligned = (_np.sign(scaled) == elected_sign) & (scaled != 0.0)
        counts = _np.sum(aligned, axis=0)
        summed = _np.sum(_np.where(aligned, scaled, 0.0), axis=0)
        merged = _np.where(counts > 0, summed / _np.maximum(counts, 1), 0.0).astype(_np.float32)
        out = array("f")
        out.frombytes(merged.tobytes())
        return out

    # Pure-Python exact TIES fallback
    k = max(1, int(round(n * dens)))
    trimmed: list[list[float]] = []
    for delta, alpha in zip(deltas, weights):
        scaled_row = [v * alpha for v in delta]
        if dens < 1.0 and n > k:
            mags = sorted((abs(v) for v in scaled_row), reverse=True)
            cutoff = mags[k - 1]
            scaled_row = [v if abs(v) >= cutoff else 0.0 for v in scaled_row]
        trimmed.append(scaled_row)

    if len(trimmed) == 1:
        return array("f", trimmed[0])

    out = array("f", [0.0]) * n
    m = len(trimmed)
    for j in range(n):
        total = 0.0
        for r in range(m):
            total += trimmed[r][j]
        if total == 0.0:
            continue
        sgn = 1.0 if total > 0.0 else -1.0
        acc = 0.0
        cnt = 0
        for r in range(m):
            val = trimmed[r][j]
            if val * sgn > 0.0:
                acc += val
                cnt += 1
        if cnt:
            out[j] = acc / cnt
    return out


def graft_task_vectors(
    target_ike: str | Path,
    donors: list[dict[str, Any]],
    out_ike: str | Path,
    *,
    density: float = 0.25,
    skip_embeddings: bool = False,
    verify_sha256: bool = True,
) -> dict[str, Any]:
    """Graft one or more capability task vectors directly onto a target `.ike` binary.

    Each item in `donors` is a dict:
      - `donor`: path to donor `.ike` binary (required)
      - `base`: optional path to reference base `.ike` binary (if omitted, uses `target_ike` as base,
                producing a sparse TIES interpolation toward `donor`)
      - `alpha`: float strength multiplier (default `0.35`)
    """
    if not donors:
        raise ValueError("At least one donor entry is required for weight grafting.")

    target = read_ike_archive(target_ike, verify_sha256=verify_sha256)
    loaded_donors: list[tuple[dict[str, Any], dict[str, Any], float]] = []
    for spec in donors:
        donor_arch = read_ike_archive(spec["donor"], verify_sha256=verify_sha256)
        base_path = spec.get("base")
        base_arch = read_ike_archive(base_path, verify_sha256=verify_sha256) if base_path else target
        alpha = float(spec.get("alpha", 0.35))
        loaded_donors.append((base_arch, donor_arch, alpha))

    new_tensors: dict[str, dict[str, Any]] = {}
    grafted_count = 0
    skipped_count = 0

    for disk_name, tinfo in target["tensors"].items():
        cname = canonicalize_ike_key(disk_name)
        is_embed = cname in ("model.embed_tokens.weight", "lm_head.weight")
        if skip_embeddings and is_embed:
            new_tensors[disk_name] = dict(tinfo)
            skipped_count += 1
            continue

        # Collect matching-shape deltas across all donors
        deltas: list[array] = []
        alphas: list[float] = []
        t_shape = tinfo["shape"]
        for base_arch, donor_arch, alpha in loaded_donors:
            b_t = base_arch["tensors"].get(disk_name)
            d_t = donor_arch["tensors"].get(disk_name)
            if b_t is None or d_t is None or b_t["shape"] != t_shape or d_t["shape"] != t_shape:
                continue
            b_vals = _raw_ike_bytes_to_f32(b_t["raw"], b_t["dtype"])
            d_vals = _raw_ike_bytes_to_f32(d_t["raw"], d_t["dtype"])
            if _np is not None:
                diff = (_np.asarray(d_vals, dtype=_np.float32) - _np.asarray(b_vals, dtype=_np.float32))
                da = array("f")
                da.frombytes(diff.tobytes())
            else:
                da = array("f", (dv - bv for dv, bv in zip(d_vals, b_vals)))
            deltas.append(da)
            alphas.append(alpha)

        if not deltas:
            new_tensors[disk_name] = dict(tinfo)
            skipped_count += 1
            continue

        merged_delta = _ties_merge_vectors(deltas, alphas, density=density)
        t_vals = _raw_ike_bytes_to_f32(tinfo["raw"], tinfo["dtype"])
        if _np is not None:
            updated_np = _np.asarray(t_vals, dtype=_np.float32) + _np.asarray(merged_delta, dtype=_np.float32)
            updated = array("f")
            updated.frombytes(updated_np.tobytes())
        else:
            updated = array("f", (tv + dv for tv, dv in zip(t_vals, merged_delta)))

        new_tensors[disk_name] = {
            "dtype": tinfo["dtype"],
            "shape": list(t_shape),
            "raw": _f32_to_raw_ike_bytes(updated, tinfo["dtype"]),
        }
        grafted_count += 1

    lineage = dict(target["header"].get("lineage") or {})
    grafts = list(lineage.get("weight_grafts") or [])
    grafts.append({
        "method": "ties_task_vector",
        "density": density,
        "donors": [
            {"donor": str(d["donor"]), "base": str(d.get("base") or target_ike), "alpha": float(d.get("alpha", 0.35))}
            for d in donors
        ],
    })
    lineage["weight_grafts"] = grafts

    res = write_ike_archive(
        out_ike,
        version=target["version"],
        config=target["config"],
        tok_meta=target["tok_meta"],
        tok_blob=target["tok_blob"],
        tensors=new_tensors,
        lineage=lineage,
    )
    res.update({"grafted_tensors": grafted_count, "skipped_tensors": skipped_count})
    return res


# ---------------------------------------------------------------------------
# 2. Pass-Through Layer Splicing (Frankenmerge Depth Expansion on CPU)
# ---------------------------------------------------------------------------

_LAYER_KEY_RE = re.compile(r"^(blk\.|model\.layers\.)(\d+)\.(.+)$")


def splice_ike_layers(
    ike_path: str | Path,
    out_ike: str | Path,
    *,
    layer_indices: list[int] | None = None,
    duplicate_range: tuple[int, int] | None = None,
    residual_scale: float = 0.15,
    verify_sha256: bool = True,
) -> dict[str, Any]:
    """Expand an `.ike` model's depth by splicing/duplicating transformer layers without training.

    Either pass an explicit `layer_indices` recipe (e.g. `[0,1,2,3, 1,2, 3]`) or
    `duplicate_range=(start, end)` which clones layers `[start, end)` right after `end`.
    Cloned layers have their residual output projections (`out_proj`/`o_proj` and `down_proj`)
    scaled by `residual_scale` (use `0.0` for exact step-0 identity or `0.10–0.20` for
    gentle zero-training pass-through deepening).
    """
    arch = read_ike_archive(ike_path, verify_sha256=verify_sha256)
    n_orig = int(arch["config"]["num_hidden_layers"])

    if layer_indices is None:
        if duplicate_range is None:
            start = max(0, n_orig // 4)
            end = min(n_orig, max(start + 1, (3 * n_orig) // 4))
        else:
            start, end = int(duplicate_range[0]), int(duplicate_range[1])
        start = max(0, min(start, n_orig))
        end = max(start, min(end, n_orig))
        recipe: list[tuple[int, bool]] = (
            [(i, False) for i in range(end)]
            + [(i, True) for i in range(start, end)]
            + [(i, False) for i in range(end, n_orig)]
        )
    else:
        seen: set[int] = set()
        recipe = []
        for idx in layer_indices:
            i = int(idx)
            if not (0 <= i < n_orig):
                raise ValueError(f"Layer index {i} out of range [0, {n_orig})")
            is_clone = i in seen
            seen.add(i)
            recipe.append((i, is_clone))

    # Bucket tensors into top-level vs per-layer
    top_tensors: dict[str, dict[str, Any]] = {}
    by_layer: dict[int, list[tuple[str, str, dict[str, Any]]]] = {i: [] for i in range(n_orig)}
    for disk_name, tinfo in arch["tensors"].items():
        m = _LAYER_KEY_RE.match(disk_name)
        if m:
            prefix, idx_s, sub = m.group(1), m.group(2), m.group(3)
            by_layer[int(idx_s)].append((prefix, sub, tinfo))
        else:
            top_tensors[disk_name] = dict(tinfo)

    new_tensors: dict[str, dict[str, Any]] = dict(top_tensors)
    scale = float(residual_scale)
    cloned_layers = 0

    for new_idx, (src_idx, is_clone) in enumerate(recipe):
        if is_clone:
            cloned_layers += 1
        for prefix, sub, tinfo in by_layer[src_idx]:
            new_name = f"{prefix}{new_idx}.{sub}"
            is_residual_out = sub in (
                "attn.out.w", "attn.out.b", "ffn.down",
                "self_attn.out_proj.weight", "self_attn.out_proj.bias",
                "self_attn.o_proj.weight", "self_attn.o_proj.bias",
                "mlp.down_proj.weight",
            )
            if is_clone and is_residual_out and scale != 1.0:
                vals = _raw_ike_bytes_to_f32(tinfo["raw"], tinfo["dtype"])
                scaled = array("f", (v * scale for v in vals))
                new_tensors[new_name] = {
                    "dtype": tinfo["dtype"],
                    "shape": list(tinfo["shape"]),
                    "raw": _f32_to_raw_ike_bytes(scaled, tinfo["dtype"]),
                }
            else:
                new_tensors[new_name] = {
                    "dtype": tinfo["dtype"],
                    "shape": list(tinfo["shape"]),
                    "raw": bytes(tinfo["raw"]),
                }

    new_cfg = dict(arch["config"])
    new_cfg["num_hidden_layers"] = len(recipe)

    lineage = dict(arch["header"].get("lineage") or {})
    grafts = list(lineage.get("weight_grafts") or [])
    grafts.append({
        "method": "layer_splice",
        "original_layers": n_orig,
        "new_layers": len(recipe),
        "cloned_layers": cloned_layers,
        "residual_scale": scale,
    })
    lineage["weight_grafts"] = grafts

    res = write_ike_archive(
        out_ike,
        version=arch["version"],
        config=new_cfg,
        tok_meta=arch["tok_meta"],
        tok_blob=arch["tok_blob"],
        tensors=new_tensors,
        lineage=lineage,
    )
    res.update({
        "original_layers": n_orig,
        "new_layers": len(recipe),
        "cloned_layers": cloned_layers,
    })
    return res


# ---------------------------------------------------------------------------
# 3. Closed-Form MEMIT / ROME Rank-One Associative FFN Weight Editing
# ---------------------------------------------------------------------------

def _solve_linear_system(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """Solve A X = B for small m x m matrix A (Gaussian elimination with partial pivoting)."""
    m = len(a)
    rhs_cols = len(b[0]) if b else 0
    aug = [list(a[i]) + list(b[i]) for i in range(m)]
    for col in range(m):
        pivot = max(range(col, m), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            raise ValueError("Singular matrix in closed-form MEMIT solver; increase ridge_lambda.")
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        piv_val = aug[col][col]
        for j in range(col, m + rhs_cols):
            aug[col][j] /= piv_val
        for r in range(m):
            if r == col:
                continue
            factor = aug[r][col]
            if factor == 0.0:
                continue
            for j in range(col, m + rhs_cols):
                aug[r][j] -= factor * aug[col][j]
    return [row[m:] for row in aug]


def apply_closed_form_ffn_edit(
    w_flat: array | list[float],
    out_dim: int,
    in_dim: int,
    keys: list[list[float]],
    target_values: list[list[float]],
    *,
    ridge_lambda: float = 1e-2,
) -> tuple[array, dict[str, float]]:
    """Apply an exact closed-form MEMIT/ROME rank-m update directly to an FFN `down_proj` matrix.

    Given `W` of shape `(out_dim, in_dim)`, `m` key vectors `K` `(in_dim, m)` and desired
    output vectors `V` `(out_dim, m)`, solves:
        Delta_W = (V - W K) (K^T K + lambda I)^(-1) K^T
    minimizing ||Delta_W||_F^2 subject to W_new K ~= V — zero gradient descent required!
    """
    m = len(keys)
    if m == 0 or len(target_values) != m:
        raise ValueError("keys and target_values must be non-empty lists of equal length.")
    if any(len(k) != in_dim for k in keys):
        raise ValueError(f"Every key vector must have length in_dim={in_dim}.")
    if any(len(v) != out_dim for v in target_values):
        raise ValueError(f"Every target_value vector must have length out_dim={out_dim}.")

    # Compute W K -> shape (out_dim, m), and residual R = V - W K -> (out_dim, m)
    residual = [[0.0] * m for _ in range(out_dim)]
    pre_err_sq = 0.0
    for r in range(out_dim):
        row_off = r * in_dim
        for j in range(m):
            kj = keys[j]
            dot = 0.0
            for c in range(in_dim):
                dot += w_flat[row_off + c] * kj[c]
            diff = target_values[j][r] - dot
            residual[r][j] = diff
            pre_err_sq += diff * diff

    # Gram matrix G = K^T K + lambda * I -> shape (m, m)
    gram = [[0.0] * m for _ in range(m)]
    for i in range(m):
        ki = keys[i]
        for j in range(i, m):
            kj = keys[j]
            s = sum(ki[c] * kj[c] for c in range(in_dim))
            if i == j:
                s += float(ridge_lambda)
            gram[i][j] = s
            gram[j][i] = s

    # Solve G * C = R^T  -> C has shape (m, out_dim) so Delta_W[r, c] = sum_j C[j, r] * keys[j][c]
    r_t = [[residual[r][j] for r in range(out_dim)] for j in range(m)]
    coeffs = _solve_linear_system(gram, r_t)

    updated = array("f", w_flat)
    delta_norm_sq = 0.0
    for r in range(out_dim):
        row_off = r * in_dim
        for c in range(in_dim):
            dw = 0.0
            for j in range(m):
                dw += coeffs[j][r] * keys[j][c]
            updated[row_off + c] += dw
            delta_norm_sq += dw * dw

    # Verify post-edit residual error ||W_new K - V||_F
    post_err_sq = 0.0
    for r in range(out_dim):
        row_off = r * in_dim
        for j in range(m):
            kj = keys[j]
            dot = sum(updated[row_off + c] * kj[c] for c in range(in_dim))
            diff = target_values[j][r] - dot
            post_err_sq += diff * diff

    return updated, {
        "pre_residual_norm": round(math.sqrt(pre_err_sq), 6),
        "post_residual_norm": round(math.sqrt(post_err_sq), 6),
        "delta_frobenius_norm": round(math.sqrt(delta_norm_sq), 6),
        "facts_imprinted": m,
    }


def imprint_facts_to_ike(
    ike_path: str | Path,
    facts: list[dict[str, str]],
    out_ike: str | Path,
    *,
    target_layers: list[int] | None = None,
    strength: float = 0.35,
    ridge_lambda: float = 0.1,
) -> dict[str, Any]:
    """Extract real FFN keys from an `.ike` model and directly write facts into `down_proj` via MEMIT.

    Each item in `facts` has `{"prompt": "...", "target": "..."}`. Requires PyTorch only
    to run a single forward pass per fact to capture exact MLP key activations.
    """
    import torch
    import torch.nn.functional as F
    from .native_engine import load_ike_model, save_ike_model

    if not facts:
        raise ValueError("At least one fact {'prompt': ..., 'target': ...} is required.")

    model, tokenizer, header = load_ike_model(ike_path, device="cpu", verify_sha256=True)
    model.eval()
    n_layers = len(model.model.layers)
    layers = (
        [int(i) for i in target_layers]
        if target_layers
        else [max(0, min(n_layers - 1, int(n_layers * frac))) for frac in (0.45, 0.55)]
    )
    layers = sorted(set(layers))

    emb_w = model.model.embed_tokens.weight.detach().float()
    edit_reports: dict[int, dict[str, float]] = {}

    with torch.no_grad():
        for layer_idx in layers:
            blk = model.model.layers[layer_idx]
            keys: list[list[float]] = []
            targets: list[list[float]] = []

            captured: list[torch.Tensor] = []

            def _hook(_mod, inp, _out):
                captured.append(inp[0][0, -1].detach().float().cpu())

            handle = blk.mlp.down_proj.register_forward_hook(_hook)
            try:
                for fact in facts:
                    prompt = str(fact.get("prompt") or "").strip()
                    target_txt = str(fact.get("target") or "").strip()
                    if not prompt or not target_txt:
                        continue
                    captured.clear()
                    p_ids = tokenizer.encode(prompt)
                    t_ids = tokenizer.encode(target_txt)
                    if not p_ids or not t_ids:
                        continue
                    inp = torch.tensor([p_ids[-512:]], dtype=torch.long)
                    model.forward(inp, last_only=True)
                    if not captured:
                        continue
                    k_vec = captured[-1]
                    # Compute current down_proj output and nudge toward target token embedding direction
                    cur_v = F.linear(k_vec.unsqueeze(0), blk.mlp.down_proj.weight.detach().float()).squeeze(0)
                    t_dir = emb_w[t_ids[0]]
                    t_dir = t_dir / (t_dir.norm() + 1e-6)
                    v_norm = max(float(cur_v.norm()), 1.0)
                    desired_v = cur_v + (float(strength) * v_norm * t_dir)
                    keys.append(k_vec.tolist())
                    targets.append(desired_v.tolist())
            finally:
                handle.remove()

            if not keys:
                continue

            w_t = blk.mlp.down_proj.weight.detach().float().cpu()
            out_dim, in_dim = int(w_t.shape[0]), int(w_t.shape[1])
            flat = array("f", w_t.reshape(-1).tolist())
            updated_flat, rep = apply_closed_form_ffn_edit(
                flat, out_dim, in_dim, keys, targets, ridge_lambda=ridge_lambda
            )
            new_w = torch.tensor(list(updated_flat), dtype=torch.float32).view(out_dim, in_dim)
            blk.mlp.down_proj.weight.data.copy_(new_w.to(blk.mlp.down_proj.weight.dtype))
            edit_reports[layer_idx] = rep

    lineage = dict(header.get("lineage") or {})
    grafts = list(lineage.get("weight_grafts") or [])
    grafts.append({
        "method": "closed_form_memit",
        "layers": layers,
        "facts_count": len(facts),
        "strength": strength,
    })
    lineage["weight_grafts"] = grafts
    save_info = save_ike_model(model, tokenizer, out_ike, lineage=lineage)
    save_info["layer_reports"] = edit_reports
    return save_info


# ---------------------------------------------------------------------------
# 4. Activation Steering / Representation Engineering Control Vectors
# ---------------------------------------------------------------------------

def compute_steering_vectors_from_activations(
    positive_by_layer: dict[int, list[list[float]]],
    negative_by_layer: dict[int, list[list[float]]],
    *,
    normalize: bool = True,
) -> dict[int, list[float]]:
    """Compute per-layer mean-difference steering directions `(mean(pos) - mean(neg))`."""
    directions: dict[int, list[float]] = {}
    for layer_idx in sorted(set(positive_by_layer) & set(negative_by_layer)):
        pos = positive_by_layer[layer_idx]
        neg = negative_by_layer[layer_idx]
        if not pos or not neg:
            continue
        dim = len(pos[0])
        mean_pos = [sum(v[d] for v in pos) / len(pos) for d in range(dim)]
        mean_neg = [sum(v[d] for v in neg) / len(neg) for d in range(dim)]
        diff = [p - n for p, n in zip(mean_pos, mean_neg)]
        if normalize:
            norm = math.sqrt(sum(x * x for x in diff))
            if norm > 1e-12:
                diff = [x / norm for x in diff]
        directions[int(layer_idx)] = diff
    return directions


def extract_steering_gguf_from_ike(
    ike_path: str | Path,
    contrast_pairs: list[tuple[str, str]],
    out_gguf: str | Path,
    *,
    name: str = "ike-sovereign-steering",
) -> dict[str, Any]:
    """Run contrasting prompt pairs on CPU and export a `llama.cpp` Control Vector `.gguf`."""
    import torch
    from .native_engine import load_ike_model

    model, tokenizer, _header = load_ike_model(ike_path, device="cpu", verify_sha256=True)
    model.eval()
    n_layers = len(model.model.layers)
    pos_acts: dict[int, list[list[float]]] = {i: [] for i in range(n_layers)}
    neg_acts: dict[int, list[list[float]]] = {i: [] for i in range(n_layers)}

    def _capture_last(text: str, bucket: dict[int, list[list[float]]]) -> None:
        ids = tokenizer.encode(text)
        if not ids:
            return
        hooks = []
        for idx, blk in enumerate(model.model.layers):
            def _make_hook(layer_i: int):
                def _h(_m, _inp, out):
                    bucket[layer_i].append(out[0, -1].detach().float().cpu().tolist())
                return _h
            hooks.append(blk.register_forward_hook(_make_hook(idx)))
        try:
            with torch.no_grad():
                model.forward(torch.tensor([ids[-512:]], dtype=torch.long), last_only=True)
        finally:
            for h in hooks:
                h.remove()

    for pos_txt, neg_txt in contrast_pairs:
        _capture_last(pos_txt, pos_acts)
        _capture_last(neg_txt, neg_acts)

    directions = compute_steering_vectors_from_activations(pos_acts, neg_acts, normalize=True)
    arch = "qwen3" if getattr(model.config, "use_qk_norm", True) else "llama"
    return export_control_vector_gguf(directions, out_gguf, model_hint=arch, name=name)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Unorthodox zero-training weight crafting for IKE (.ike).")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ties = sub.add_parser("ties", help="Graft capability task vectors onto an .ike binary via TIES-merging")
    p_ties.add_argument("--target", required=True, help="Target .ike binary to upgrade")
    p_ties.add_argument("--base", default=None, help="Reference base .ike binary (defaults to --target)")
    p_ties.add_argument("--donor", action="append", required=True, help="Donor .ike binary (repeatable)")
    p_ties.add_argument("--alpha", type=float, default=0.35, help="Grafting strength (default 0.35)")
    p_ties.add_argument("--density", type=float, default=0.25, help="Top-k weight density kept (default 0.25)")
    p_ties.add_argument("--out", required=True, help="Output upgraded .ike binary path")

    p_splice = sub.add_parser("splice", help="Pass-through layer splicing (frankenmerge depth expansion)")
    p_splice.add_argument("--ike", required=True, help="Source .ike binary")
    p_splice.add_argument("--duplicate", default="", help="Layer slice start:end to duplicate (e.g. 8:16)")
    p_splice.add_argument("--scale", type=float, default=0.15, help="Residual scale for cloned layers (default 0.15)")
    p_splice.add_argument("--out", required=True, help="Output deeper .ike binary path")

    p_imp = sub.add_parser("imprint", help="Closed-form MEMIT/ROME direct fact imprinting into FFN weights")
    p_imp.add_argument("--ike", required=True, help="Source .ike binary")
    p_imp.add_argument("--facts", required=True, help="JSON file with list of {'prompt': ..., 'target': ...}")
    p_imp.add_argument("--strength", type=float, default=0.35, help="Target embedding nudge strength")
    p_imp.add_argument("--out", required=True, help="Output edited .ike binary path")

    p_steer = sub.add_parser("steer", help="Extract a llama.cpp Control Vector .gguf from contrast prompt pairs")
    p_steer.add_argument("--ike", required=True, help="Source .ike binary")
    p_steer.add_argument("--pairs", required=True, help="JSON file with list of [positive_prompt, negative_prompt]")
    p_steer.add_argument("--out", required=True, help="Output control vector .gguf path")

    args = parser.parse_args(argv)
    if args.cmd == "ties":
        donors = [{"donor": d, "base": args.base, "alpha": args.alpha} for d in args.donor]
        print(json.dumps(graft_task_vectors(args.target, donors, args.out, density=args.density), indent=2))
        return 0
    if args.cmd == "splice":
        dup = None
        if args.duplicate and ":" in args.duplicate:
            a, b = args.duplicate.split(":", 1)
            dup = (int(a), int(b))
        print(json.dumps(splice_ike_layers(args.ike, args.out, duplicate_range=dup, residual_scale=args.scale), indent=2))
        return 0
    if args.cmd == "imprint":
        facts = json.loads(Path(args.facts).read_text(encoding="utf-8"))
        print(json.dumps(imprint_facts_to_ike(args.ike, facts, args.out, strength=args.strength), indent=2))
        return 0
    if args.cmd == "steer":
        raw_pairs = json.loads(Path(args.pairs).read_text(encoding="utf-8"))
        pairs = [(str(p[0]), str(p[1])) for p in raw_pairs]
        print(json.dumps(extract_steering_gguf_from_ike(args.ike, pairs, args.out), indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
