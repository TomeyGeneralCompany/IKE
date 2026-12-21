"""Structural architecture surgery & full-parameter training for Tomey General Company, LLC.

Performs calibration-guided structural pruning (ShortGPT Block-Influence depth reduction +
Wanda/activation-weighted SwiGLU FFN width reduction) into a genuinely distinct SovereignConfig
layout, followed by memory-efficient full-parameter AdamW training (100% of weights unfrozen)
and cryptographic weight-mutation verification.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import math
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .native_engine import SovereignConfig, SovereignLM, _tensor_to_raw_bytes


@dataclass(frozen=True)
class SurgerySpec:
    target_layers: int = 26
    target_intermediate_size: int = 5120
    allow_adjacent_drop: bool = False
    protect_first_layers: int = 3
    protect_last_layers: int = 3
    calibration_samples: int = 16
    calibration_max_length: int = 160


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def rewrite_architecture(
    model: SovereignLM,
    calibration_token_seqs: list[list[int]],
    spec: SurgerySpec | None = None,
    *,
    in_place: bool = False,
) -> tuple[SovereignLM, dict]:
    """Structurally reshape a SovereignLM via calibration-guided depth + SwiGLU width pruning."""
    cfg = model.config
    s = spec or SurgerySpec()
    orig_layers = cfg.num_hidden_layers
    orig_inter = cfg.intermediate_size

    target_layers = max(1, min(int(s.target_layers), orig_layers))
    target_inter = max(1, min(int(s.target_intermediate_size), orig_inter))

    prot_first = min(int(s.protect_first_layers), max(0, target_layers - 1))
    prot_last = min(int(s.protect_last_layers), max(0, target_layers - prot_first))
    prunable_indices = list(range(prot_first, max(prot_first, orig_layers - prot_last)))
    n_drop = orig_layers - target_layers
    if n_drop > len(prunable_indices):
        raise ValueError(
            f"Cannot drop {n_drop} layers when only {len(prunable_indices)} middle layers are prunable "
            f"(orig={orig_layers}, target={target_layers}, protect_first={prot_first}, protect_last={prot_last})."
        )

    device = model.model.embed_tokens.weight.device
    dtype = model.model.embed_tokens.weight.dtype
    params_before = count_parameters(model)

    # Single calibration pass collecting BOTH Block Influence (cosine similarity) and SwiGLU activations
    bi_cos_sum = [0.0 for _ in range(orig_layers)]
    bi_count = [0 for _ in range(orig_layers)]
    ffn_act_sum = [torch.zeros(orig_inter, dtype=torch.float32) for _ in range(orig_layers)]
    ffn_tokens = [0 for _ in range(orig_layers)]

    handles = []

    def _make_layer_hook(layer_idx: int):
        def _hook(_mod, args, output):
            h_in = args[0].detach().float()
            h_out = output.detach().float()
            cos = F.cosine_similarity(h_in, h_out, dim=-1).mean().item()
            bi_cos_sum[layer_idx] += cos
            bi_count[layer_idx] += 1
        return _hook

    def _make_ffn_hook(layer_idx: int):
        def _hook(_mod, args, _output):
            act = args[0].detach().float().abs()
            ffn_act_sum[layer_idx] += act.sum(dim=(0, 1)).cpu()
            ffn_tokens[layer_idx] += int(act.shape[0] * act.shape[1])
        return _hook

    model.eval()
    try:
        for i, layer in enumerate(model.model.layers):
            handles.append(layer.register_forward_hook(_make_layer_hook(i)))
            handles.append(layer.mlp.down_proj.register_forward_hook(_make_ffn_hook(i)))

        used_seqs = [seq[: s.calibration_max_length] for seq in calibration_token_seqs[: s.calibration_samples] if len(seq) >= 4]
        if not used_seqs:
            used_seqs = [[1, 2, 3, 4, 5, 6, 7, 8]]

        with torch.inference_mode():
            for seq in used_seqs:
                inp = torch.tensor([seq], dtype=torch.long, device=device)
                model(inp, last_only=True)
    finally:
        for h in handles:
            h.remove()

    # Phase A: ShortGPT Block Influence score per layer (lower = closer to identity = safest to drop)
    bi_scores = [
        round(1.0 - (bi_cos_sum[i] / max(1, bi_count[i])), 6)
        for i in range(orig_layers)
    ]
    ranked_prunable = sorted(prunable_indices, key=lambda idx: (bi_scores[idx], idx))
    picked: list[int] = []
    for idx in ranked_prunable:
        if len(picked) >= n_drop:
            break
        if not s.allow_adjacent_drop and any(abs(idx - p) <= 1 for p in picked):
            continue
        picked.append(idx)
    if len(picked) < n_drop:
        for idx in ranked_prunable:
            if len(picked) >= n_drop:
                break
            if idx not in picked:
                picked.append(idx)
    dropped_layers = sorted(picked)
    dropped_set = set(dropped_layers)
    kept_layers = [i for i in range(orig_layers) if i not in dropped_set]

    # Phase B: Build new SovereignConfig and copy pruned weights (supports both fused v2 and unfused)
    is_fused = bool(cfg.fused_projections)
    new_cfg = SovereignConfig(
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.hidden_size,
        intermediate_size=target_inter,
        num_hidden_layers=len(kept_layers),
        num_attention_heads=cfg.num_attention_heads,
        num_key_value_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        rms_norm_eps=cfg.rms_norm_eps,
        rope_theta=cfg.rope_theta,
        max_position_embeddings=cfg.max_position_embeddings,
        tie_word_embeddings=cfg.tie_word_embeddings,
        attention_bias=cfg.attention_bias,
        bos_token_id=cfg.bos_token_id,
        eos_token_id=cfg.eos_token_id,
        model_type="ike_sovereign_v2" if is_fused else "ike_sovereign_gqa",
        fused_projections=is_fused,
        use_qk_norm=bool(cfg.use_qk_norm),
    )
    if in_place:
        import gc

        with torch.no_grad():
            kept_modules = [model.model.layers[i] for i in kept_layers]
            model.model.layers = nn.ModuleList(kept_modules)
            gc.collect()
            if target_inter < orig_inter:
                for new_idx, old_idx in enumerate(kept_layers):
                    layer = model.model.layers[new_idx]
                    down_w = layer.mlp.down_proj.weight.detach()
                    mean_act = ffn_act_sum[old_idx].to(device=down_w.device) / max(1, ffn_tokens[old_idx])
                    col_norm = down_w.float().norm(dim=0)
                    importance = mean_act * col_norm
                    keep_ch = torch.topk(importance, k=target_inter, largest=True).indices.sort().values
                    new_down = nn.Linear(target_inter, cfg.hidden_size, bias=False, device=device, dtype=dtype)
                    new_down.weight.copy_(down_w[:, keep_ch].to(device=device, dtype=dtype))
                    if layer.mlp.fused:
                        gate_w, up_w = layer.mlp.gate_up_proj.weight.detach().chunk(2, dim=0)
                        new_gu = nn.Linear(cfg.hidden_size, 2 * target_inter, bias=False, device=device, dtype=dtype)
                        new_gu.weight.copy_(
                            torch.cat((gate_w[keep_ch, :], up_w[keep_ch, :]), dim=0).to(device=device, dtype=dtype)
                        )
                        layer.mlp.gate_up_proj = new_gu
                    else:
                        gate_w = layer.mlp.gate_proj.weight.detach()
                        up_w = layer.mlp.up_proj.weight.detach()
                        new_gate = nn.Linear(cfg.hidden_size, target_inter, bias=False, device=device, dtype=dtype)
                        new_up = nn.Linear(cfg.hidden_size, target_inter, bias=False, device=device, dtype=dtype)
                        new_gate.weight.copy_(gate_w[keep_ch, :].to(device=device, dtype=dtype))
                        new_up.weight.copy_(up_w[keep_ch, :].to(device=device, dtype=dtype))
                        layer.mlp.gate_proj = new_gate
                        layer.mlp.up_proj = new_up
                    layer.mlp.down_proj = new_down
                    del gate_w, up_w, down_w
        model.config = new_cfg
        new_model = model
        gc.collect()
    else:
        new_model = SovereignLM(new_cfg)
        with torch.no_grad():
            new_model.model.embed_tokens.weight.copy_(model.model.embed_tokens.weight.detach().cpu())
            new_model.model.norm.weight.copy_(model.model.norm.weight.detach().cpu())
            if new_model.lm_head is not None and model.lm_head is not None:
                new_model.lm_head.weight.copy_(model.lm_head.weight.detach().cpu())
            for new_idx, old_idx in enumerate(kept_layers):
                src_layer = model.model.layers[old_idx]
                dst_layer = new_model.model.layers[new_idx]
                dst_layer.input_layernorm.weight.copy_(src_layer.input_layernorm.weight.detach().cpu())
                dst_layer.post_attention_layernorm.weight.copy_(src_layer.post_attention_layernorm.weight.detach().cpu())
                if is_fused:
                    dst_layer.self_attn.qkv_proj.weight.copy_(src_layer.self_attn.qkv_proj.weight.detach().cpu())
                    dst_layer.self_attn.out_proj.weight.copy_(src_layer.self_attn.out_proj.weight.detach().cpu())
                    if dst_layer.self_attn.qkv_proj.bias is not None and src_layer.self_attn.qkv_proj.bias is not None:
                        dst_layer.self_attn.qkv_proj.bias.copy_(src_layer.self_attn.qkv_proj.bias.detach().cpu())
                    if dst_layer.self_attn.out_proj.bias is not None and src_layer.self_attn.out_proj.bias is not None:
                        dst_layer.self_attn.out_proj.bias.copy_(src_layer.self_attn.out_proj.bias.detach().cpu())
                else:
                    dst_layer.self_attn.q_proj.weight.copy_(src_layer.self_attn.q_proj.weight.detach().cpu())
                    dst_layer.self_attn.k_proj.weight.copy_(src_layer.self_attn.k_proj.weight.detach().cpu())
                    dst_layer.self_attn.v_proj.weight.copy_(src_layer.self_attn.v_proj.weight.detach().cpu())
                    dst_layer.self_attn.o_proj.weight.copy_(src_layer.self_attn.o_proj.weight.detach().cpu())
                    if dst_layer.self_attn.q_proj.bias is not None and src_layer.self_attn.q_proj.bias is not None:
                        dst_layer.self_attn.q_proj.bias.copy_(src_layer.self_attn.q_proj.bias.detach().cpu())
                        dst_layer.self_attn.k_proj.bias.copy_(src_layer.self_attn.k_proj.bias.detach().cpu())
                        dst_layer.self_attn.v_proj.bias.copy_(src_layer.self_attn.v_proj.bias.detach().cpu())
                        dst_layer.self_attn.o_proj.bias.copy_(src_layer.self_attn.o_proj.bias.detach().cpu())
                if dst_layer.self_attn.q_norm is not None and src_layer.self_attn.q_norm is not None:
                    dst_layer.self_attn.q_norm.weight.copy_(src_layer.self_attn.q_norm.weight.detach().cpu())
                if dst_layer.self_attn.k_norm is not None and src_layer.self_attn.k_norm is not None:
                    dst_layer.self_attn.k_norm.weight.copy_(src_layer.self_attn.k_norm.weight.detach().cpu())
                if is_fused:
                    gate_w, up_w = src_layer.mlp.gate_up_proj.weight.detach().cpu().chunk(2, dim=0)
                else:
                    gate_w = src_layer.mlp.gate_proj.weight.detach().cpu()
                    up_w = src_layer.mlp.up_proj.weight.detach().cpu()
                down_w = src_layer.mlp.down_proj.weight.detach().cpu()
                if target_inter < orig_inter:
                    mean_act = ffn_act_sum[old_idx] / max(1, ffn_tokens[old_idx])
                    col_norm = down_w.float().norm(dim=0)
                    importance = mean_act * col_norm
                    keep_ch = torch.topk(importance, k=target_inter, largest=True).indices.sort().values
                    if is_fused:
                        dst_layer.mlp.gate_up_proj.weight.copy_(torch.cat((gate_w[keep_ch, :], up_w[keep_ch, :]), dim=0))
                    else:
                        dst_layer.mlp.gate_proj.weight.copy_(gate_w[keep_ch, :])
                        dst_layer.mlp.up_proj.weight.copy_(up_w[keep_ch, :])
                    dst_layer.mlp.down_proj.weight.copy_(down_w[:, keep_ch])
                else:
                    if is_fused:
                        dst_layer.mlp.gate_up_proj.weight.copy_(torch.cat((gate_w, up_w), dim=0))
                    else:
                        dst_layer.mlp.gate_proj.weight.copy_(gate_w)
                        dst_layer.mlp.up_proj.weight.copy_(up_w)
                    dst_layer.mlp.down_proj.weight.copy_(down_w)
        new_model.to(device=device, dtype=dtype)
    from .native_engine import RMSNorm
    for mod in new_model.modules():
        if isinstance(mod, RMSNorm):
            mod.weight.data = mod.weight.data.to(device=device, dtype=torch.float32)
    params_after = count_parameters(new_model)
    report = {
        "layers_before": orig_layers,
        "layers_after": len(kept_layers),
        "dropped_layers": dropped_layers,
        "kept_layers": kept_layers,
        "ffn_before": orig_inter,
        "ffn_after": target_inter,
        "params_before": params_before,
        "params_after": params_after,
        "params_removed": params_before - params_after,
        "param_reduction_pct": round(100.0 * (params_before - params_after) / max(1, params_before), 2),
        "calibration_sequences": len(used_seqs),
        "layer_block_influence": bi_scores,
        "new_config": asdict(new_cfg),
    }
    return new_model, report


class SovereignBF16AdamW(torch.optim.Optimizer):
    """Memory-efficient pure-PyTorch AdamW storing moments in bfloat16 (50% optimizer RAM).

    Unfreezes and updates 100% of parameters in full precision while keeping CPU RAM well
    below 16 GB during full-parameter training of ~500M-parameter models.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 2e-5,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            wd = float(group["weight_decay"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.detach().float()
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["m"] = torch.zeros_like(p, dtype=torch.bfloat16)
                    state["v"] = torch.zeros_like(p, dtype=torch.bfloat16)

                state["step"] += 1
                step = state["step"]
                m = state["m"].float()
                v = state["v"].float()

                m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

                bc1 = 1.0 - (beta1 ** step)
                bc2 = 1.0 - (beta2 ** step)
                step_size = lr / bc1
                denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)

                if wd > 0.0 and p.ndim >= 2:
                    p.data.mul_(1.0 - lr * wd)

                update = m.div(denom).mul_(step_size)
                if p.dtype == torch.float32:
                    p.data.sub_(update)
                else:
                    p.data.copy_(p.data.float().sub_(update).to(p.dtype))

                state["m"].copy_(m.to(torch.bfloat16))
                state["v"].copy_(v.to(torch.bfloat16))
        return loss


def snapshot_weight_fingerprints(model: nn.Module) -> dict[str, dict]:
    """Capture low-RAM SHA-256 + L2-norm fingerprints for every parameter tensor."""
    snaps: dict[str, dict] = {}
    for name, p in model.named_parameters():
        raw = _tensor_to_raw_bytes(p)
        snaps[name] = {
            "sha256": sha256(raw).hexdigest(),
            "l2_norm": float(p.detach().float().norm().item()),
            "numel": int(p.numel()),
            "shape": list(p.shape),
        }
    return snaps


def measure_weight_rewrite(model: nn.Module, before: dict[str, dict]) -> dict:
    """Prove cryptographically how many parameter tensors were rewritten during full-param training."""
    total_tensors = 0
    mutated_tensors = 0
    total_params = 0
    trainable_params = 0
    rel_deltas: list[float] = []
    unmodified: list[str] = []

    for name, p in model.named_parameters():
        total_tensors += 1
        total_params += int(p.numel())
        if p.requires_grad:
            trainable_params += int(p.numel())
        raw = _tensor_to_raw_bytes(p)
        after_hash = sha256(raw).hexdigest()
        after_norm = float(p.detach().float().norm().item())
        prev = before.get(name)
        if prev is None or after_hash != prev["sha256"]:
            mutated_tensors += 1
        else:
            unmodified.append(name)
        if prev is not None:
            denom = max(1e-12, float(prev["l2_norm"]))
            rel_deltas.append(abs(after_norm - float(prev["l2_norm"])) / denom)

    return {
        "total_tensors": total_tensors,
        "mutated_tensors": mutated_tensors,
        "mutated_pct": round(100.0 * mutated_tensors / max(1, total_tensors), 2),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_pct": round(100.0 * trainable_params / max(1, total_params), 2),
        "mean_relative_norm_delta": round(sum(rel_deltas) / max(1, len(rel_deltas)), 6),
        "max_relative_norm_delta": round(max(rel_deltas) if rel_deltas else 0.0, 6),
        "unmodified_tensors": unmodified[:10],
    }


def partition_parameter_blocks(model: SovereignLM, num_blocks: int = 4) -> list[list[tuple[str, nn.Parameter]]]:
    """Partition all model parameters into contiguous coordinate blocks for low-RAM BAdam full-param training."""
    n_layers = len(model.model.layers)
    k = max(1, min(int(num_blocks), max(1, n_layers)))
    blocks: list[list[tuple[str, nn.Parameter]]] = [[] for _ in range(k)]

    # Block 0 owns embed_tokens; final block owns final norm (and optional untied lm_head)
    blocks[0].append(("model.embed_tokens.weight", model.model.embed_tokens.weight))
    for layer_idx, layer in enumerate(model.model.layers):
        b_idx = min(k - 1, (layer_idx * k) // max(1, n_layers))
        for pname, p in layer.named_parameters():
            blocks[b_idx].append((f"model.layers.{layer_idx}.{pname}", p))
    blocks[-1].append(("model.norm.weight", model.model.norm.weight))
    if model.lm_head is not None:
        blocks[-1].append(("lm_head.weight", model.lm_head.weight))
    return [b for b in blocks if b]


# ---------------------------------------------------------------------------
# Tier A + B: Exact Function-Preserving Sovereign Basis Transform & Fusion
# ---------------------------------------------------------------------------

def untie_lm_head(model: SovereignLM) -> SovereignLM:
    """Decouple lm_head from embed_tokens so input & output projections can evolve independently."""
    cfg = model.config
    if model.lm_head is not None and not cfg.tie_word_embeddings:
        return model
    emb = model.model.embed_tokens.weight.detach()
    head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False, device=emb.device, dtype=emb.dtype)
    with torch.no_grad():
        head.weight.copy_(emb.clone())
    model.lm_head = head
    model.config = SovereignConfig(
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.hidden_size,
        intermediate_size=cfg.intermediate_size,
        num_hidden_layers=cfg.num_hidden_layers,
        num_attention_heads=cfg.num_attention_heads,
        num_key_value_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        rms_norm_eps=cfg.rms_norm_eps,
        rope_theta=cfg.rope_theta,
        max_position_embeddings=cfg.max_position_embeddings,
        tie_word_embeddings=False,
        attention_bias=cfg.attention_bias,
        bos_token_id=cfg.bos_token_id,
        eos_token_id=cfg.eos_token_id,
        model_type=cfg.model_type,
        fused_projections=cfg.fused_projections,
    )
    return model


def _random_orthogonal_f64(dim: int, generator: torch.Generator) -> torch.Tensor:
    """Sample a Haar-uniform random orthogonal matrix Q in O(dim) in float64."""
    mat = torch.randn((dim, dim), generator=generator, dtype=torch.float64)
    q, r = torch.linalg.qr(mat)
    diag = torch.diagonal(r)
    signs = torch.where(diag >= 0, torch.ones_like(diag), -torch.ones_like(diag))
    return q * signs.unsqueeze(0)


def _apply_col_scale(linear: nn.Linear, scale_f64: torch.Tensor) -> None:
    w = linear.weight.detach().to(device="cpu", dtype=torch.float64)
    w.mul_(scale_f64.unsqueeze(0))
    linear.weight.data.copy_(w.to(device=linear.weight.device, dtype=linear.weight.dtype))


def _apply_right_matmul(linear: nn.Linear, mat_f64: torch.Tensor) -> None:
    w = linear.weight.detach().to(device="cpu", dtype=torch.float64)
    out = w @ mat_f64
    linear.weight.data.copy_(out.to(device=linear.weight.device, dtype=linear.weight.dtype))


def _apply_left_matmul(linear: nn.Linear, mat_f64: torch.Tensor) -> None:
    w = linear.weight.detach().to(device="cpu", dtype=torch.float64)
    out = mat_f64 @ w
    linear.weight.data.copy_(out.to(device=linear.weight.device, dtype=linear.weight.dtype))


def apply_sovereign_basis_transform(
    model: SovereignLM,
    *,
    seed: int = 20260401,
    rotate_residual: bool = True,
    rotate_vo_heads: bool = True,
    permute_heads: bool = True,
    permute_and_scale_mlp: bool = True,
    reweight_norms: bool = True,
    scale_vo_heads: bool = True,
    reweight_qk_norms: bool = True,
) -> dict:
    """Apply exact function-preserving basis, permutation, and full-matrix spectral transforms."""
    cfg = model.config
    if cfg.fused_projections:
        raise ValueError("apply_sovereign_basis_transform must run before fuse_sovereign_projections")

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    if rotate_residual or reweight_norms:
        untie_lm_head(model)

    hidden = cfg.hidden_size
    n_heads = cfg.num_attention_heads
    n_kv = cfg.num_key_value_heads
    head_dim = cfg.head_dim
    n_groups = n_heads // n_kv
    inter = cfg.intermediate_size

    q_orth = _random_orthogonal_f64(hidden, gen) if rotate_residual else None
    q_orth_t = q_orth.T.contiguous() if q_orth is not None else None

    def _draw_pos_diag(dim: int, bound: float = 0.35) -> tuple[torch.Tensor, torch.Tensor]:
        log_d = torch.empty(dim, dtype=torch.float64).uniform_(-bound, bound, generator=gen)
        return torch.exp(log_d), torch.exp(-log_d)

    with torch.no_grad():
        if rotate_residual and q_orth is not None:
            fin_w = model.model.norm.weight.detach().to(device="cpu", dtype=torch.float64)
            _apply_col_scale(model.lm_head, fin_w)

            emb = model.model.embed_tokens.weight.detach().to(device="cpu", dtype=torch.float64)
            model.model.embed_tokens.weight.data.copy_(
                (emb @ q_orth).to(
                    device=model.model.embed_tokens.weight.device,
                    dtype=model.model.embed_tokens.weight.dtype,
                )
            )
            _apply_right_matmul(model.lm_head, q_orth)

            if reweight_norms:
                d_fin, inv_d_fin = _draw_pos_diag(hidden)
                model.model.norm.weight.data.copy_(
                    d_fin.to(device=model.model.norm.weight.device, dtype=model.model.norm.weight.dtype)
                )
                _apply_col_scale(model.lm_head, inv_d_fin)
            else:
                model.model.norm.weight.data.fill_(1.0)
        elif reweight_norms:
            d_fin, inv_d_fin = _draw_pos_diag(hidden)
            fin_w = model.model.norm.weight.detach().to(device="cpu", dtype=torch.float64) * d_fin
            model.model.norm.weight.data.copy_(
                fin_w.to(device=model.model.norm.weight.device, dtype=model.model.norm.weight.dtype)
            )
            _apply_col_scale(model.lm_head, inv_d_fin)

        for layer in model.model.layers:
            attn = layer.self_attn
            mlp = layer.mlp

            if rotate_residual and q_orth is not None and q_orth_t is not None:
                in_w = layer.input_layernorm.weight.detach().to(device="cpu", dtype=torch.float64)
                for proj in (attn.q_proj, attn.k_proj, attn.v_proj):
                    _apply_col_scale(proj, in_w)
                    _apply_right_matmul(proj, q_orth)
                if reweight_norms:
                    d_in, inv_d_in = _draw_pos_diag(hidden)
                    layer.input_layernorm.weight.data.copy_(
                        d_in.to(device=layer.input_layernorm.weight.device, dtype=layer.input_layernorm.weight.dtype)
                    )
                    for proj in (attn.q_proj, attn.k_proj, attn.v_proj):
                        _apply_col_scale(proj, inv_d_in)
                else:
                    layer.input_layernorm.weight.data.fill_(1.0)

                _apply_left_matmul(attn.o_proj, q_orth_t)
                if attn.o_proj.bias is not None:
                    b = attn.o_proj.bias.detach().to(device="cpu", dtype=torch.float64)
                    attn.o_proj.bias.data.copy_(
                        (b @ q_orth).to(device=attn.o_proj.bias.device, dtype=attn.o_proj.bias.dtype)
                    )

                post_w = layer.post_attention_layernorm.weight.detach().to(device="cpu", dtype=torch.float64)
                for proj in (mlp.gate_proj, mlp.up_proj):
                    _apply_col_scale(proj, post_w)
                    _apply_right_matmul(proj, q_orth)
                if reweight_norms:
                    d_post, inv_d_post = _draw_pos_diag(hidden)
                    layer.post_attention_layernorm.weight.data.copy_(
                        d_post.to(
                            device=layer.post_attention_layernorm.weight.device,
                            dtype=layer.post_attention_layernorm.weight.dtype,
                        )
                    )
                    for proj in (mlp.gate_proj, mlp.up_proj):
                        _apply_col_scale(proj, inv_d_post)
                else:
                    layer.post_attention_layernorm.weight.data.fill_(1.0)

                _apply_left_matmul(mlp.down_proj, q_orth_t)
            elif reweight_norms:
                d_in, inv_d_in = _draw_pos_diag(hidden)
                in_w = layer.input_layernorm.weight.detach().to(device="cpu", dtype=torch.float64) * d_in
                layer.input_layernorm.weight.data.copy_(
                    in_w.to(device=layer.input_layernorm.weight.device, dtype=layer.input_layernorm.weight.dtype)
                )
                for proj in (attn.q_proj, attn.k_proj, attn.v_proj):
                    _apply_col_scale(proj, inv_d_in)

                d_post, inv_d_post = _draw_pos_diag(hidden)
                post_w = layer.post_attention_layernorm.weight.detach().to(device="cpu", dtype=torch.float64) * d_post
                layer.post_attention_layernorm.weight.data.copy_(
                    post_w.to(
                        device=layer.post_attention_layernorm.weight.device,
                        dtype=layer.post_attention_layernorm.weight.dtype,
                    )
                )
                for proj in (mlp.gate_proj, mlp.up_proj):
                    _apply_col_scale(proj, inv_d_post)

            if (
                reweight_qk_norms
                and attn.q_norm is not None
                and attn.k_norm is not None
                and head_dim >= 2
                and head_dim % 2 == 0
            ):
                half = head_dim // 2
                c_half, inv_c_half = _draw_pos_diag(half)
                c_full = torch.cat((c_half, c_half), dim=0)
                inv_c_full = torch.cat((inv_c_half, inv_c_half), dim=0)
                qn = attn.q_norm.weight.detach().to(device="cpu", dtype=torch.float64) * c_full
                kn = attn.k_norm.weight.detach().to(device="cpu", dtype=torch.float64) * inv_c_full
                attn.q_norm.weight.data.copy_(qn.to(device=attn.q_norm.weight.device, dtype=attn.q_norm.weight.dtype))
                attn.k_norm.weight.data.copy_(kn.to(device=attn.k_norm.weight.device, dtype=attn.k_norm.weight.dtype))

            if rotate_vo_heads or scale_vo_heads:
                vw = attn.v_proj.weight.detach().to(device="cpu", dtype=torch.float64).view(n_kv, head_dim, hidden)
                ow = attn.o_proj.weight.detach().to(device="cpu", dtype=torch.float64).view(hidden, n_heads, head_dim)
                vb = (
                    attn.v_proj.bias.detach().to(device="cpu", dtype=torch.float64).view(n_kv, head_dim)
                    if attn.v_proj.bias is not None
                    else None
                )
                for g in range(n_kv):
                    if rotate_vo_heads:
                        r_mat = _random_orthogonal_f64(head_dim, gen)
                        vw[g] = r_mat.T @ vw[g]
                        if vb is not None:
                            vb[g] = vb[g] @ r_mat
                        for h in range(g * n_groups, (g + 1) * n_groups):
                            ow[:, h, :] = ow[:, h, :] @ r_mat
                    if scale_vo_heads:
                        sv, inv_sv = _draw_pos_diag(head_dim)
                        vw[g] = sv.unsqueeze(1) * vw[g]
                        if vb is not None:
                            vb[g] = vb[g] * sv
                        for h in range(g * n_groups, (g + 1) * n_groups):
                            ow[:, h, :] = ow[:, h, :] * inv_sv.unsqueeze(0)
                attn.v_proj.weight.data.copy_(
                    vw.reshape(n_kv * head_dim, hidden).to(
                        device=attn.v_proj.weight.device, dtype=attn.v_proj.weight.dtype
                    )
                )
                if vb is not None and attn.v_proj.bias is not None:
                    attn.v_proj.bias.data.copy_(
                        vb.reshape(n_kv * head_dim).to(
                            device=attn.v_proj.bias.device, dtype=attn.v_proj.bias.dtype
                        )
                    )
                attn.o_proj.weight.data.copy_(
                    ow.reshape(hidden, n_heads * head_dim).to(
                        device=attn.o_proj.weight.device, dtype=attn.o_proj.weight.dtype
                    )
                )

            if permute_heads and n_kv > 1:
                kv_perm = torch.randperm(n_kv, generator=gen).tolist()
                q_perm: list[int] = []
                for g in kv_perm:
                    intra = torch.randperm(n_groups, generator=gen).tolist()
                    for offset in intra:
                        q_perm.append(g * n_groups + offset)
                kv_idx = torch.tensor(kv_perm, dtype=torch.long)
                q_idx = torch.tensor(q_perm, dtype=torch.long)

                for proj, idx, n_h in ((attn.q_proj, q_idx, n_heads), (attn.k_proj, kv_idx, n_kv), (attn.v_proj, kv_idx, n_kv)):
                    w = proj.weight.detach().cpu().view(n_h, head_dim, hidden)[idx].reshape(n_h * head_dim, hidden)
                    proj.weight.data.copy_(w.to(device=proj.weight.device, dtype=proj.weight.dtype))
                    if proj.bias is not None:
                        b = proj.bias.detach().cpu().view(n_h, head_dim)[idx].reshape(n_h * head_dim)
                        proj.bias.data.copy_(b.to(device=proj.bias.device, dtype=proj.bias.dtype))
                ow = attn.o_proj.weight.detach().cpu().view(hidden, n_heads, head_dim)[:, q_idx, :].reshape(
                    hidden, n_heads * head_dim
                )
                attn.o_proj.weight.data.copy_(ow.to(device=attn.o_proj.weight.device, dtype=attn.o_proj.weight.dtype))

            if permute_and_scale_mlp and inter > 1:
                mlp_perm = torch.randperm(inter, generator=gen)
                log_s = torch.empty(inter, dtype=torch.float64).uniform_(-0.45, 0.45, generator=gen)
                scale = torch.exp(log_s)
                inv_scale = torch.exp(-log_s)

                gw = mlp.gate_proj.weight.detach().cpu()[mlp_perm]
                uw = mlp.up_proj.weight.detach().to(device="cpu", dtype=torch.float64)[mlp_perm] * scale.unsqueeze(1)
                dw = mlp.down_proj.weight.detach().to(device="cpu", dtype=torch.float64)[:, mlp_perm] * inv_scale.unsqueeze(0)

                mlp.gate_proj.weight.data.copy_(gw.to(device=mlp.gate_proj.weight.device, dtype=mlp.gate_proj.weight.dtype))
                mlp.up_proj.weight.data.copy_(uw.to(device=mlp.up_proj.weight.device, dtype=mlp.up_proj.weight.dtype))
                mlp.down_proj.weight.data.copy_(dw.to(device=mlp.down_proj.weight.device, dtype=mlp.down_proj.weight.dtype))

    return {
        "seed": int(seed),
        "rotate_residual": bool(rotate_residual),
        "rotate_vo_heads": bool(rotate_vo_heads),
        "scale_vo_heads": bool(scale_vo_heads),
        "permute_heads": bool(permute_heads),
        "permute_and_scale_mlp": bool(permute_and_scale_mlp),
        "reweight_norms": bool(reweight_norms),
        "reweight_qk_norms": bool(reweight_qk_norms and cfg.use_qk_norm),
        "untied_lm_head": not model.config.tie_word_embeddings,
        "norms_absorbed": bool(rotate_residual),
        "layers_transformed": len(model.model.layers),
    }


def fuse_sovereign_projections(model: SovereignLM) -> SovereignLM:
    """Convert unfused attention/MLP projections into IKE v2 fused qkv_proj, out_proj, and gate_up_proj."""
    cfg = model.config
    if cfg.fused_projections:
        return model

    import gc

    with torch.no_grad():
        for layer in model.model.layers:
            attn = layer.self_attn
            dev = attn.q_proj.weight.device
            dt = attn.q_proj.weight.dtype
            has_bias = attn.q_proj.bias is not None
            qkv_out = attn._q_dim + 2 * attn._kv_dim
            qkv = nn.Linear(cfg.hidden_size, qkv_out, bias=has_bias, device=dev, dtype=dt)
            qkv.weight.copy_(
                torch.cat(
                    (attn.q_proj.weight.detach(), attn.k_proj.weight.detach(), attn.v_proj.weight.detach()),
                    dim=0,
                )
            )
            if has_bias and qkv.bias is not None:
                qkv.bias.copy_(
                    torch.cat(
                        (attn.q_proj.bias.detach(), attn.k_proj.bias.detach(), attn.v_proj.bias.detach()),
                        dim=0,
                    )
                )
            out_proj = attn.o_proj
            del attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj
            attn.qkv_proj = qkv
            attn.out_proj = out_proj
            attn.fused = True

            mlp = layer.mlp
            m_dev = mlp.gate_proj.weight.device
            m_dt = mlp.gate_proj.weight.dtype
            gate_up = nn.Linear(cfg.hidden_size, 2 * cfg.intermediate_size, bias=False, device=m_dev, dtype=m_dt)
            gate_up.weight.copy_(
                torch.cat((mlp.gate_proj.weight.detach(), mlp.up_proj.weight.detach()), dim=0)
            )
            del mlp.gate_proj, mlp.up_proj
            mlp.gate_up_proj = gate_up
            mlp.fused = True
        gc.collect()

    model.config = SovereignConfig(
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.hidden_size,
        intermediate_size=cfg.intermediate_size,
        num_hidden_layers=cfg.num_hidden_layers,
        num_attention_heads=cfg.num_attention_heads,
        num_key_value_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        rms_norm_eps=cfg.rms_norm_eps,
        rope_theta=cfg.rope_theta,
        max_position_embeddings=cfg.max_position_embeddings,
        tie_word_embeddings=cfg.tie_word_embeddings,
        attention_bias=cfg.attention_bias,
        bos_token_id=cfg.bos_token_id,
        eos_token_id=cfg.eos_token_id,
        model_type="ike_sovereign_v2",
        fused_projections=True,
        use_qk_norm=bool(cfg.use_qk_norm),
    )
    return model


def unfuse_sovereign_projections(model: SovereignLM) -> SovereignLM:
    """Lossless inverse of fuse_sovereign_projections: split qkv_proj and gate_up_proj for basis surgery."""
    cfg = model.config
    if not cfg.fused_projections:
        return model

    import gc

    with torch.no_grad():
        for layer in model.model.layers:
            attn = layer.self_attn
            dev = attn.qkv_proj.weight.device
            dt = attn.qkv_proj.weight.dtype
            has_bias = attn.qkv_proj.bias is not None
            qw, kw, vw = attn.qkv_proj.weight.detach().split((attn._q_dim, attn._kv_dim, attn._kv_dim), dim=0)
            q_proj = nn.Linear(cfg.hidden_size, attn._q_dim, bias=has_bias, device=dev, dtype=dt)
            k_proj = nn.Linear(cfg.hidden_size, attn._kv_dim, bias=has_bias, device=dev, dtype=dt)
            v_proj = nn.Linear(cfg.hidden_size, attn._kv_dim, bias=has_bias, device=dev, dtype=dt)
            q_proj.weight.copy_(qw)
            k_proj.weight.copy_(kw)
            v_proj.weight.copy_(vw)
            if has_bias and attn.qkv_proj.bias is not None:
                qb, kb, vb = attn.qkv_proj.bias.detach().split((attn._q_dim, attn._kv_dim, attn._kv_dim), dim=0)
                q_proj.bias.copy_(qb)
                k_proj.bias.copy_(kb)
                v_proj.bias.copy_(vb)
            o_proj = attn.out_proj
            del attn.qkv_proj, attn.out_proj
            attn.q_proj = q_proj
            attn.k_proj = k_proj
            attn.v_proj = v_proj
            attn.o_proj = o_proj
            attn.fused = False

            mlp = layer.mlp
            m_dev = mlp.gate_up_proj.weight.device
            m_dt = mlp.gate_up_proj.weight.dtype
            gw, uw = mlp.gate_up_proj.weight.detach().chunk(2, dim=0)
            gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False, device=m_dev, dtype=m_dt)
            up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False, device=m_dev, dtype=m_dt)
            gate_proj.weight.copy_(gw)
            up_proj.weight.copy_(uw)
            del mlp.gate_up_proj
            mlp.gate_proj = gate_proj
            mlp.up_proj = up_proj
            mlp.fused = False
        gc.collect()

    model.config = SovereignConfig(
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.hidden_size,
        intermediate_size=cfg.intermediate_size,
        num_hidden_layers=cfg.num_hidden_layers,
        num_attention_heads=cfg.num_attention_heads,
        num_key_value_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        rms_norm_eps=cfg.rms_norm_eps,
        rope_theta=cfg.rope_theta,
        max_position_embeddings=cfg.max_position_embeddings,
        tie_word_embeddings=cfg.tie_word_embeddings,
        attention_bias=cfg.attention_bias,
        bos_token_id=cfg.bos_token_id,
        eos_token_id=cfg.eos_token_id,
        model_type=cfg.model_type,
        fused_projections=False,
        use_qk_norm=bool(cfg.use_qk_norm),
    )
    return model


@torch.no_grad()
def balance_attention_spectra(model, iterations=6):
    """Balance V and output by reciprocal powers of two, exact in normal binary range."""
    def estimate(w):
        w = w.float()
        v = torch.arange(1, w.size(1)+1, device=w.device, dtype=w.dtype).sin()
        for _ in range(iterations):
            v = F.normalize(w.T @ (w @ v), dim=0)
        return float((w @ v).norm())

    report = []
    for layer in model.model.layers:
        a = layer.self_attn
        proj = a.qkv_proj if a.fused else a.v_proj
        v = proj.weight[-a._kv_dim:]
        out = (a.out_proj if a.fused else a.o_proj).weight
        sv, so = estimate(v), estimate(out)
        if not math.isfinite(sv+so):
            raise ValueError("Nonfinite attention weights")
        exponent = round(0.5*math.log2(so/sv)) if min(sv,so)>0 else 0
        scale = 2.0**max(-4, min(4, exponent))
        v.mul_(scale)
        if proj.bias is not None:
            proj.bias[-a._kv_dim:].mul_(scale)
        out.div_(scale)
        report.append(dict(value_norm=sv, output_norm=so, scale=scale))
    return report


def sovereignize_model(
    model: SovereignLM,
    *,
    verification_seqs: Sequence[Sequence[int]] = (),
    seed: int = 20260401,
    untie_head: bool = True,
    rotate_basis: bool = True,
    fuse_projections: bool = True,
) -> tuple[SovereignLM, dict]:
    """Run full lossless sovereignization (untie + basis transform + fusion) and self-verify logits."""
    device = model.model.embed_tokens.weight.device
    probe_seqs = [list(s[:64]) for s in verification_seqs[:4] if len(s) >= 2]
    if not probe_seqs:
        vmax = max(2, min(model.config.vocab_size, 32))
        probe_seqs = [list(range(1, min(9, vmax)))]

    model.eval()
    ref_logits: list[torch.Tensor] = []
    with torch.inference_mode():
        for seq in probe_seqs:
            inp = torch.tensor([seq], dtype=torch.long, device=device)
            lg, _ = model(inp)
            ref_logits.append(lg.detach().float().cpu())

    ref_emb_sample = model.model.embed_tokens.weight[: min(256, model.config.vocab_size)].detach().float().cpu().clone()
    ref_down0_sample = model.model.layers[0].mlp.down_proj.weight.detach().float().cpu().clone()

    if untie_head:
        untie_lm_head(model)

    was_fused = bool(model.config.fused_projections)
    if rotate_basis and was_fused:
        unfuse_sovereign_projections(model)

    spectra = balance_attention_spectra(model)
    basis_report = None
    if rotate_basis:
        basis_report = apply_sovereign_basis_transform(
            model,
            seed=seed,
            rotate_residual=True,
            rotate_vo_heads=True,
            scale_vo_heads=True,
            permute_heads=True,
            permute_and_scale_mlp=True,
            reweight_norms=True,
            reweight_qk_norms=True,
        )

    if fuse_projections or (was_fused and rotate_basis):
        fuse_sovereign_projections(model)

    model.eval()
    max_abs = 0.0
    mean_abs_list: list[float] = []
    top1_match = 0
    top1_total = 0
    with torch.inference_mode():
        for seq, ref in zip(probe_seqs, ref_logits):
            inp = torch.tensor([seq], dtype=torch.long, device=device)
            lg, _ = model(inp)
            cur = lg.detach().float().cpu()
            diff = (cur - ref).abs()
            max_abs = max(max_abs, float(diff.max().item()))
            mean_abs_list.append(float(diff.mean().item()))
            top1_match += int((cur.argmax(dim=-1) == ref.argmax(dim=-1)).sum().item())
            top1_total += int(ref.shape[0] * ref.shape[1])

    new_emb_sample = model.model.embed_tokens.weight[: ref_emb_sample.shape[0]].detach().float().cpu()
    new_down0_sample = model.model.layers[0].mlp.down_proj.weight.detach().float().cpu()
    emb_cos = float(F.cosine_similarity(ref_emb_sample.reshape(1, -1), new_emb_sample.reshape(1, -1)).item())
    down0_cos = float(F.cosine_similarity(ref_down0_sample.reshape(1, -1), new_down0_sample.reshape(1, -1)).item())

    report = {
        "attention_spectra": spectra,
        "basis_transform": basis_report,
        "fused_projections": bool(model.config.fused_projections),
        "untied_lm_head": not model.config.tie_word_embeddings,
        "model_type": model.config.model_type,
        "verification": {
            "sequences_checked": len(probe_seqs),
            "max_logit_abs_diff": round(max_abs, 6),
            "mean_logit_abs_diff": round(sum(mean_abs_list) / max(1, len(mean_abs_list)), 6),
            "top1_agreement_pct": round(100.0 * top1_match / max(1, top1_total), 2),
            "embed_cosine_vs_pre_transform": round(emb_cos, 6),
            "layer0_down_cosine_vs_pre_transform": round(down0_cos, 6),
        },
    }
    return model, report


@dataclass(frozen=True)
class UpscaleSpec:
    """Identity-preserving depth + SwiGLU width upscaling spec for `.ike` models.

    Inserted layers and widened FFN channels have zero-initialized residual output
    projections (`o_proj` and `down_proj`), guaranteeing exact logit identity at
    step 0 while allowing non-zero gradient flow into the new capacity on step 1
    of full-parameter BAdam continuation.
    """
    target_layers: int = 32
    target_intermediate_size: int = 6144
    protect_first_layers: int = 2
    protect_last_layers: int = 2
    seed: int = 20260401


def _expand_layer_ffn(
    layer: nn.Module,
    orig_inter: int,
    target_inter: int,
    *,
    fused: bool,
    gen: torch.Generator,
) -> None:
    """Widen a layer's SwiGLU FFN from `orig_inter` to `target_inter` losslessly."""
    if target_inter <= orig_inter:
        return
    extra = target_inter - orig_inter
    mlp = layer.mlp
    hidden = mlp.down_proj.weight.shape[0]
    dev = mlp.down_proj.weight.device
    dt = mlp.down_proj.weight.dtype

    with torch.no_grad():
        old_down = mlp.down_proj.weight.data
        new_down = nn.Linear(target_inter, hidden, bias=False, device=dev, dtype=dt)
        new_down.weight.zero_()
        new_down.weight[:, :orig_inter].copy_(old_down)
        mlp.down_proj = new_down

        # Small scaled normal init on new gate/up rows so gradients flow immediately
        # while exact zero columns in down_proj keep step-0 output mathematically identical.
        if fused and hasattr(mlp, "gate_up_proj"):
            old_gu = mlp.gate_up_proj.weight.data
            old_gate = old_gu[:orig_inter]
            old_up = old_gu[orig_inter : 2 * orig_inter]
            std = max(float(old_gate.float().std().item()), 1e-3) * 0.5
            new_gu = nn.Linear(hidden, 2 * target_inter, bias=False, device=dev, dtype=dt)
            new_gu.weight[:orig_inter].copy_(old_gate)
            new_gu.weight[orig_inter:target_inter].copy_(
                torch.randn((extra, hidden), generator=gen, dtype=torch.float32).to(device=dev, dtype=dt) * std
            )
            new_gu.weight[target_inter : target_inter + orig_inter].copy_(old_up)
            new_gu.weight[target_inter + orig_inter :].copy_(
                torch.randn((extra, hidden), generator=gen, dtype=torch.float32).to(device=dev, dtype=dt) * std
            )
            mlp.gate_up_proj = new_gu
        else:
            old_gate = mlp.gate_proj.weight.data
            old_up = mlp.up_proj.weight.data
            std = max(float(old_gate.float().std().item()), 1e-3) * 0.5
            new_gate = nn.Linear(hidden, target_inter, bias=False, device=dev, dtype=dt)
            new_up = nn.Linear(hidden, target_inter, bias=False, device=dev, dtype=dt)
            new_gate.weight[:orig_inter].copy_(old_gate)
            new_gate.weight[orig_inter:].copy_(
                torch.randn((extra, hidden), generator=gen, dtype=torch.float32).to(device=dev, dtype=dt) * std
            )
            new_up.weight[:orig_inter].copy_(old_up)
            new_up.weight[orig_inter:].copy_(
                torch.randn((extra, hidden), generator=gen, dtype=torch.float32).to(device=dev, dtype=dt) * std
            )
            mlp.gate_proj = new_gate
            mlp.up_proj = new_up


def upscale_sovereign_model(
    model: SovereignLM,
    spec: UpscaleSpec | None = None,
    *,
    verification_seqs: Sequence[Sequence[int]] = (),
) -> tuple[SovereignLM, dict]:
    """Expand a SovereignLM in depth and/or FFN width with exact step-0 logit preservation."""
    import copy

    s = spec or UpscaleSpec()
    cfg = model.config
    orig_layers = int(cfg.num_hidden_layers)
    orig_inter = int(cfg.intermediate_size)
    target_layers = max(orig_layers, int(s.target_layers))
    target_inter = max(orig_inter, int(s.target_intermediate_size))

    device = model.model.embed_tokens.weight.device
    probe_seqs = [list(seq[:64]) for seq in verification_seqs[:4] if len(seq) >= 2]
    if not probe_seqs:
        vmax = max(2, min(cfg.vocab_size, 32))
        probe_seqs = [list(range(1, min(9, vmax)))]

    model.eval()
    ref_logits: list[torch.Tensor] = []
    with torch.inference_mode():
        for seq in probe_seqs:
            inp = torch.tensor([seq], dtype=torch.long, device=device)
            lg, _ = model(inp)
            ref_logits.append(lg.detach().float().cpu())

    params_before = count_parameters(model)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(s.seed))
    fused = bool(cfg.fused_projections)

    # 1. Widen existing layers' FFN width losslessly
    new_layers_list: list[nn.Module] = []
    for layer in model.model.layers:
        cloned = copy.deepcopy(layer)
        _expand_layer_ffn(cloned, orig_inter, target_inter, fused=fused, gen=gen)
        new_layers_list.append(cloned)

    # 2. Insert zero-residual cloned layers evenly across the middle of the stack
    n_add = target_layers - orig_layers
    inserted_indices: list[int] = []
    if n_add > 0:
        first_ok = min(int(s.protect_first_layers), max(0, orig_layers - 1))
        last_ok = max(first_ok + 1, orig_layers - int(s.protect_last_layers))
        donor_span = list(range(first_ok, last_ok)) or [orig_layers // 2]
        # Build interleaved list keeping original order + identity-initialized clones
        insert_after: dict[int, list[int]] = {}
        for k in range(n_add):
            donor = donor_span[int(round(k * (len(donor_span) - 1) / max(1, n_add - 1)))] if n_add > 1 else donor_span[len(donor_span) // 2]
            insert_after.setdefault(donor, []).append(k)

        expanded_layers: list[nn.Module] = []
        for idx, base_layer in enumerate(new_layers_list):
            expanded_layers.append(base_layer)
            for _ in insert_after.get(idx, ()):
                extra_layer = copy.deepcopy(base_layer)
                with torch.no_grad():
                    extra_layer.self_attn.o_proj.weight.zero_()
                    if getattr(extra_layer.self_attn.o_proj, "bias", None) is not None:
                        extra_layer.self_attn.o_proj.bias.zero_()
                    extra_layer.mlp.down_proj.weight.zero_()
                    if getattr(extra_layer.mlp.down_proj, "bias", None) is not None:
                        extra_layer.mlp.down_proj.bias.zero_()
                inserted_indices.append(len(expanded_layers))
                expanded_layers.append(extra_layer)
        new_layers_list = expanded_layers

    # 3. Assemble upgraded SovereignConfig + SovereignLM container
    new_cfg = SovereignConfig(
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.hidden_size,
        intermediate_size=target_inter,
        num_hidden_layers=len(new_layers_list),
        num_attention_heads=cfg.num_attention_heads,
        num_key_value_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        max_position_embeddings=cfg.max_position_embeddings,
        rms_norm_eps=cfg.rms_norm_eps,
        rope_theta=cfg.rope_theta,
        tie_word_embeddings=cfg.tie_word_embeddings,
        attention_bias=cfg.attention_bias,
        qk_norm=cfg.qk_norm,
        fused_projections=cfg.fused_projections,
        model_type=cfg.model_type,
        bos_token_id=cfg.bos_token_id,
        eos_token_id=cfg.eos_token_id,
        pad_token_id=cfg.pad_token_id,
    )
    new_model = SovereignLM(new_cfg)
    with torch.no_grad():
        new_model.model.embed_tokens.weight.copy_(model.model.embed_tokens.weight)
        new_model.model.norm.weight.copy_(model.model.norm.weight)
        if not cfg.tie_word_embeddings:
            new_model.lm_head.weight.copy_(model.lm_head.weight)
    new_model.model.layers = nn.ModuleList(new_layers_list)
    new_model.to(device)
    new_model.eval()

    max_abs = 0.0
    top1_match = 0
    top1_total = 0
    with torch.inference_mode():
        for seq, ref in zip(probe_seqs, ref_logits):
            inp = torch.tensor([seq], dtype=torch.long, device=device)
            lg, _ = new_model(inp)
            cur = lg.detach().float().cpu()
            max_abs = max(max_abs, float((cur - ref).abs().max().item()))
            top1_match += int((cur.argmax(dim=-1) == ref.argmax(dim=-1)).sum().item())
            top1_total += int(ref.shape[0] * ref.shape[1])

    params_after = count_parameters(new_model)
    report = {
        "layers_before": orig_layers,
        "layers_after": len(new_layers_list),
        "inserted_layer_indices": inserted_indices,
        "ffn_before": orig_inter,
        "ffn_after": target_inter,
        "params_before": params_before,
        "params_after": params_after,
        "params_added": params_after - params_before,
        "param_growth_pct": round(100.0 * (params_after - params_before) / max(1, params_before), 2),
        "verification": {
            "sequences_checked": len(probe_seqs),
            "max_logit_abs_diff": round(max_abs, 6),
            "top1_agreement_pct": round(100.0 * top1_match / max(1, top1_total), 2),
        },
    }
    return new_model, report
