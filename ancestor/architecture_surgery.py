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
    target_layers: int = 27
    target_intermediate_size: int = 5888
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

    # Phase B: Build new SovereignConfig and copy pruned weights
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
        model_type="ike_sovereign_gqa",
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
                    gate_w = layer.mlp.gate_proj.weight.detach()
                    up_w = layer.mlp.up_proj.weight.detach()
                    down_w = layer.mlp.down_proj.weight.detach()
                    mean_act = ffn_act_sum[old_idx].to(device=down_w.device) / max(1, ffn_tokens[old_idx])
                    col_norm = down_w.float().norm(dim=0)
                    importance = mean_act * col_norm
                    keep_ch = torch.topk(importance, k=target_inter, largest=True).indices.sort().values
                    new_gate = nn.Linear(cfg.hidden_size, target_inter, bias=False, device=device, dtype=dtype)
                    new_up = nn.Linear(cfg.hidden_size, target_inter, bias=False, device=device, dtype=dtype)
                    new_down = nn.Linear(target_inter, cfg.hidden_size, bias=False, device=device, dtype=dtype)
                    new_gate.weight.copy_(gate_w[keep_ch, :].to(device=device, dtype=dtype))
                    new_up.weight.copy_(up_w[keep_ch, :].to(device=device, dtype=dtype))
                    new_down.weight.copy_(down_w[:, keep_ch].to(device=device, dtype=dtype))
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
                dst_layer.self_attn.q_proj.weight.copy_(src_layer.self_attn.q_proj.weight.detach().cpu())
                dst_layer.self_attn.k_proj.weight.copy_(src_layer.self_attn.k_proj.weight.detach().cpu())
                dst_layer.self_attn.v_proj.weight.copy_(src_layer.self_attn.v_proj.weight.detach().cpu())
                dst_layer.self_attn.o_proj.weight.copy_(src_layer.self_attn.o_proj.weight.detach().cpu())
                if dst_layer.self_attn.q_proj.bias is not None and src_layer.self_attn.q_proj.bias is not None:
                    dst_layer.self_attn.q_proj.bias.copy_(src_layer.self_attn.q_proj.bias.detach().cpu())
                    dst_layer.self_attn.k_proj.bias.copy_(src_layer.self_attn.k_proj.bias.detach().cpu())
                    dst_layer.self_attn.v_proj.bias.copy_(src_layer.self_attn.v_proj.bias.detach().cpu())
                    dst_layer.self_attn.o_proj.bias.copy_(src_layer.self_attn.o_proj.bias.detach().cpu())
                dst_layer.self_attn.q_norm.weight.copy_(src_layer.self_attn.q_norm.weight.detach().cpu())
                dst_layer.self_attn.k_norm.weight.copy_(src_layer.self_attn.k_norm.weight.detach().cpu())
                gate_w = src_layer.mlp.gate_proj.weight.detach().cpu()
                up_w = src_layer.mlp.up_proj.weight.detach().cpu()
                down_w = src_layer.mlp.down_proj.weight.detach().cpu()
                if target_inter < orig_inter:
                    mean_act = ffn_act_sum[old_idx] / max(1, ffn_tokens[old_idx])
                    col_norm = down_w.float().norm(dim=0)
                    importance = mean_act * col_norm
                    keep_ch = torch.topk(importance, k=target_inter, largest=True).indices.sort().values
                    dst_layer.mlp.gate_proj.weight.copy_(gate_w[keep_ch, :])
                    dst_layer.mlp.up_proj.weight.copy_(up_w[keep_ch, :])
                    dst_layer.mlp.down_proj.weight.copy_(down_w[:, keep_ch])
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
