"""Proprietary zero-HuggingFace neural runtime & `.ike` binary format for Tomey General Company, LLC.

Zero third-party ML/tokenizer/hub packages (`transformers`, `safetensors`, `tokenizers`,
`huggingface_hub` are all completely absent). Depends strictly on PyTorch + Python stdlib:
- Pure-Python Byte-Level BPE `SovereignTokenizer` (NFC + Unicode pretokenizer + cached merges).
- Pure-Python single-file `.ike` binary model container (`IKE\x00MODL` + SHA-256 integrity).
- Pure-Python safetensors bootstrap reader and stdlib HTTPS bootstrap downloader.
- Lean Grouped-Query Attention + per-head RMSNorm + RoPE + SwiGLU causal LM with
  zero-allocation `StaticKVCache`, Father prefix snapshot/restore, and dynamic int8 CPU mode.
"""

from __future__ import annotations

import codecs
import ctypes
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
import mmap
import os
from pathlib import Path
import re
import ssl
import struct
import time
import unicodedata
import urllib.error
import urllib.request
import warnings
import zlib
from typing import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

IKE_MAGIC = b"IKE\x00MODL"
IKE_FORMAT_VERSION = 1
IKE_FORMAT_VERSION_V2 = 2

_STR_TO_DTYPE: dict[str, torch.dtype] = {
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F64": torch.float64,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}
_DTYPE_TO_STR: dict[torch.dtype, str] = {v: k for k, v in _STR_TO_DTYPE.items()}


def _probe_sdpa_gqa() -> bool:
    try:
        q = torch.zeros((1, 2, 1, 4))
        k = torch.zeros((1, 1, 1, 4))
        F.scaled_dot_product_attention(q, k, k, enable_gqa=True)
        return True
    except TypeError:
        return False


from .tokenizer import ByteBPE

_SDPA_SUPPORTS_GQA = _probe_sdpa_gqa()


@dataclass(frozen=True)
class SovereignConfig:
    vocab_size: int = 65536
    hidden_size: int = 1024
    intermediate_size: int = 3072
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    max_position_embeddings: int = 32768
    tie_word_embeddings: bool = False
    attention_bias: bool = False
    bos_token_id: int = 0
    eos_token_id: int = 0
    model_type: str = "ike_sovereign_v2"
    fused_projections: bool = False
    use_qk_norm: bool = True

    @classmethod
    def from_dict(cls, data: dict) -> "SovereignConfig":
        hidden = int(data["hidden_size"])
        n_heads = int(data["num_attention_heads"])
        n_kv = int(data.get("num_key_value_heads", n_heads))
        head_dim = int(data.get("head_dim") or (hidden // n_heads))
        eos = data.get("eos_token_id", 0)
        if isinstance(eos, list):
            eos = int(eos[0])
        bos = data.get("bos_token_id", eos)
        if isinstance(bos, list):
            bos = int(bos[0])
        return cls(
            vocab_size=int(data["vocab_size"]),
            hidden_size=hidden,
            intermediate_size=int(data["intermediate_size"]),
            num_hidden_layers=int(data["num_hidden_layers"]),
            num_attention_heads=n_heads,
            num_key_value_heads=n_kv,
            head_dim=head_dim,
            rms_norm_eps=float(data.get("rms_norm_eps", 1e-6)),
            rope_theta=float(data.get("rope_theta", 1_000_000.0)),
            max_position_embeddings=int(data.get("max_position_embeddings", 32768)),
            tie_word_embeddings=bool(data.get("tie_word_embeddings", True)),
            attention_bias=bool(data.get("attention_bias", False)),
            bos_token_id=int(bos),
            eos_token_id=int(eos),
            model_type=str(data.get("model_type", "ike_sovereign_gqa")),
            fused_projections=bool(data.get("fused_projections", False)),
            use_qk_norm=bool(data.get("use_qk_norm", True)),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "SovereignConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv_rms * self.weight.float()).to(orig_dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class RotaryCache(nn.Module):
    """Precomputed RoPE cos/sin tables expanded lazily on demand."""

    def __init__(self, head_dim: int, theta: float = 1_000_000.0, initial_len: int = 2048):
        super().__init__()
        self.head_dim = int(head_dim)
        self.theta = float(theta)
        inv_freq = 1.0 / (
            self.theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("_cos", torch.empty(0), persistent=False)
        self.register_buffer("_sin", torch.empty(0), persistent=False)
        self._build(initial_len, device=inv_freq.device)

    def _build(self, seq_len: int, device: torch.device) -> None:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))
        emb = torch.cat((freqs, freqs), dim=-1)
        self._cos = emb.cos()
        self._sin = emb.sin()

    def get(self, pos_start: int, seq_len: int, *, device: torch.device, dtype: torch.dtype):
        needed = pos_start + seq_len
        if self._cos.device != device or self._cos.shape[0] < needed:
            new_len = max(needed, max(2048, self._cos.shape[0] * 2))
            self._build(new_len, device=device)
        cos = self._cos[pos_start:needed].to(dtype=dtype).unsqueeze(0).unsqueeze(0)
        sin = self._sin[pos_start:needed].to(dtype=dtype).unsqueeze(0).unsqueeze(0)
        return cos, sin


class StaticKVCache:
    """Zero-allocation pre-allocated KV cache with Father prefix snapshot/restore."""

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        max_seq_len: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ):
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self.seq_len = 0
        self.k = [
            torch.empty((1, num_kv_heads, max_seq_len, head_dim), device=device, dtype=dtype)
            for _ in range(num_layers)
        ]
        self.v = [
            torch.empty((1, num_kv_heads, max_seq_len, head_dim), device=device, dtype=dtype)
            for _ in range(num_layers)
        ]
        self.token_ids: list[int] = []
        self._prefix_len = 0
        self._prefix_token_ids: list[int] = []
        self._prefix_k: list[torch.Tensor] | None = None
        self._prefix_v: list[torch.Tensor] | None = None

    def update(self, layer_idx: int, new_k: torch.Tensor, new_v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t = new_k.shape[2]
        end = self.seq_len + t
        if end > self.max_seq_len:
            raise ValueError(f"StaticKVCache overflow: {end} > {self.max_seq_len}")
        self.k[layer_idx][:, :, self.seq_len:end, :] = new_k
        self.v[layer_idx][:, :, self.seq_len:end, :] = new_v
        return self.k[layer_idx][:, :, :end, :], self.v[layer_idx][:, :, :end, :]

    def advance(self, step: int) -> None:
        self.seq_len += step

    def reset(self) -> None:
        self.seq_len = 0
        self.token_ids = []

    def rewind(self, length: int) -> int:
        """Zero-copy logical rewind to reuse an already-computed KV prefix."""
        if length < 0 or length > self.seq_len:
            raise ValueError(f"Invalid KV rewind target: {length} (seq_len={self.seq_len})")
        self.seq_len = length
        if len(self.token_ids) >= length:
            self.token_ids = self.token_ids[:length]
        else:
            self.token_ids = []
        return self.seq_len

    def common_prefix_len(self, desired_ids: list[int]) -> int:
        """Return length of exact token-ID match currently resident in this KV cache."""
        if len(self.token_ids) != self.seq_len or self.seq_len == 0:
            return 0
        limit = min(self.seq_len, len(desired_ids))
        matched = 0
        while matched < limit and self.token_ids[matched] == desired_ids[matched]:
            matched += 1
        return matched

    def snapshot_prefix(self) -> int:
        """Freeze the current cached prefix so future turns skip re-encoding it."""
        self._prefix_len = self.seq_len
        self._prefix_token_ids = list(self.token_ids[:self._prefix_len])
        self._prefix_k = [buf[:, :, :self._prefix_len, :].clone() for buf in self.k]
        self._prefix_v = [buf[:, :, :self._prefix_len, :].clone() for buf in self.v]
        return self._prefix_len

    def restore_prefix(self) -> int:
        """Restore the frozen prefix snapshot in-place in O(prefix) memory copy."""
        if self._prefix_k is None or self._prefix_v is None or self._prefix_len == 0:
            self.seq_len = 0
            self.token_ids = []
            return 0
        n = self._prefix_len
        for i in range(self.num_layers):
            self.k[i][:, :, :n, :].copy_(self._prefix_k[i])
            self.v[i][:, :, :n, :].copy_(self._prefix_v[i])
        self.seq_len = n
        self.token_ids = list(self._prefix_token_ids[:n])
        return n


class GroupedQueryAttention(nn.Module):
    def __init__(self, cfg: SovereignConfig):
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.fused = bool(cfg.fused_projections)
        self._q_dim = self.num_heads * self.head_dim
        self._kv_dim = self.num_kv_heads * self.head_dim
        if self.fused:
            self.qkv_proj = nn.Linear(cfg.hidden_size, self._q_dim + 2 * self._kv_dim, bias=cfg.attention_bias)
            self.out_proj = nn.Linear(self._q_dim, cfg.hidden_size, bias=cfg.attention_bias)
        else:
            self.q_proj = nn.Linear(cfg.hidden_size, self._q_dim, bias=cfg.attention_bias)
            self.k_proj = nn.Linear(cfg.hidden_size, self._kv_dim, bias=cfg.attention_bias)
            self.v_proj = nn.Linear(cfg.hidden_size, self._kv_dim, bias=cfg.attention_bias)
            self.o_proj = nn.Linear(self._q_dim, cfg.hidden_size, bias=cfg.attention_bias)
        if cfg.use_qk_norm:
            self.q_norm: RMSNorm | None = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
            self.k_norm: RMSNorm | None = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        layer_idx: int,
        kv_cache: StaticKVCache | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        if self.fused:
            q_raw, k_raw, v_raw = self.qkv_proj(x).split((self._q_dim, self._kv_dim, self._kv_dim), dim=-1)
            q = q_raw.view(bsz, seq_len, self.num_heads, self.head_dim)
            k = k_raw.view(bsz, seq_len, self.num_kv_heads, self.head_dim)
            v = v_raw.view(bsz, seq_len, self.num_kv_heads, self.head_dim)
        else:
            q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim)
            k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
            v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim)

        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        q = (q * cos) + (_rotate_half(q) * sin)
        k = (k * cos) + (_rotate_half(k) * sin)

        if kv_cache is not None:
            k, v = kv_cache.update(layer_idx, k, v)

        use_causal = kv_cache is None or (seq_len > 1 and attn_mask is None and kv_cache.seq_len == 0)
        if _SDPA_SUPPORTS_GQA and self.num_kv_groups > 1:
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, is_causal=use_causal, enable_gqa=True
            )
        else:
            if self.num_kv_groups > 1:
                k = k.repeat_interleave(self.num_kv_groups, dim=1)
                v = v.repeat_interleave(self.num_kv_groups, dim=1)
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, is_causal=use_causal
            )

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self._q_dim)
        return self.out_proj(out) if self.fused else self.o_proj(out)


class SwiGLUMLP(nn.Module):
    def __init__(self, cfg: SovereignConfig):
        super().__init__()
        self.fused = bool(cfg.fused_projections)
        if self.fused:
            self.gate_up_proj = nn.Linear(cfg.hidden_size, 2 * cfg.intermediate_size, bias=False)
        else:
            self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
            self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused:
            gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
            return self.down_proj(F.silu(gate) * up)
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: SovereignConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = GroupedQueryAttention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = SwiGLUMLP(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        layer_idx: int,
        kv_cache: StaticKVCache | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.self_attn(
            self.input_layernorm(x), cos, sin, layer_idx=layer_idx, kv_cache=kv_cache, attn_mask=attn_mask
        )
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class SovereignBackbone(nn.Module):
    def __init__(self, cfg: SovereignConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)


class SovereignLM(nn.Module):
    """Zero-HuggingFace causal language model with StaticKVCache & full/LoRA training support."""

    def __init__(self, cfg: SovereignConfig):
        super().__init__()
        self.config = cfg
        self.model = SovereignBackbone(cfg)
        self.rotary = RotaryCache(cfg.head_dim, theta=cfg.rope_theta)
        self.lm_head: nn.Linear | None = None
        if not cfg.tie_word_embeddings:
            self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def _project_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.lm_head is not None:
            return self.lm_head(hidden)
        return F.linear(hidden, self.model.embed_tokens.weight)

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        labels: torch.Tensor | None = None,
        kv_cache: StaticKVCache | None = None,
        last_only: bool = False,
        dola_layer: int | None = None,
        dola_alpha: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, seq_len = input_ids.shape
        x = self.model.embed_tokens(input_ids)
        pos_start = kv_cache.seq_len if kv_cache is not None else 0
        cos, sin = self.rotary.get(pos_start, seq_len, device=x.device, dtype=x.dtype)

        attn_mask = None
        if kv_cache is not None and seq_len > 1 and pos_start > 0:
            total_k = pos_start + seq_len
            q_pos = torch.arange(pos_start, total_k, device=x.device).unsqueeze(1)
            k_pos = torch.arange(0, total_k, device=x.device).unsqueeze(0)
            attn_mask = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)

        early_hidden: torch.Tensor | None = None
        use_dola = (
            dola_alpha > 0.0
            and labels is None
            and len(self.model.layers) >= 4
        )
        target_early = (
            int(dola_layer)
            if dola_layer is not None
            else max(1, int(len(self.model.layers) * 0.6) - 1)
        )

        for idx, layer in enumerate(self.model.layers):
            x = layer(x, cos, sin, layer_idx=idx, kv_cache=kv_cache, attn_mask=attn_mask)
            if use_dola and idx == target_early:
                early_hidden = x[:, -1:, :] if last_only else x

        if kv_cache is not None:
            kv_cache.advance(seq_len)

        if last_only:
            x = x[:, -1:, :]

        x = self.model.norm(x)
        if labels is None:
            self._last_hidden = x[:, -1:, :].detach()
        logits = self._project_logits(x)

        if use_dola and early_hidden is not None:
            early_logits = self._project_logits(self.model.norm(early_hidden))
            final_f = logits.float()
            early_f = early_logits.float()
            probs = torch.softmax(final_f, dim=-1)
            cutoff = 0.1 * probs.max(dim=-1, keepdim=True).values
            contrasted = F.log_softmax(final_f, dim=-1) - float(dola_alpha) * F.log_softmax(early_f, dim=-1)
            logits = torch.where(probs >= cutoff, contrasted, torch.full_like(contrasted, -1e9)).to(logits.dtype)

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous().float()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.shape[-1]),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return logits, loss

    def make_kv_cache(self, max_seq_len: int = 2048) -> StaticKVCache:
        emb = self.model.embed_tokens.weight
        return StaticKVCache(
            num_layers=self.config.num_hidden_layers,
            num_kv_heads=self.config.num_key_value_heads,
            head_dim=self.config.head_dim,
            max_seq_len=max_seq_len,
            device=emb.device,
            dtype=emb.dtype,
        )

    @classmethod
    def from_scratch(
        cls,
        cfg: SovereignConfig,
        *,
        seed: int | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        init_std: float = 0.02,
    ) -> "SovereignLM":
        """Build a native IKE SovereignLM initialized from scratch with scaled residual projections."""
        model = cls(cfg)
        gen = torch.Generator(device="cpu")
        if seed is not None:
            gen.manual_seed(int(seed))
        else:
            gen.seed()
        resid_std = float(init_std) / math.sqrt(max(1, 2 * cfg.num_hidden_layers))
        with torch.no_grad():
            nn.init.normal_(model.model.embed_tokens.weight, mean=0.0, std=init_std, generator=gen)
            model.model.norm.weight.fill_(1.0)
            if model.lm_head is not None:
                nn.init.normal_(model.lm_head.weight, mean=0.0, std=init_std, generator=gen)
            for layer in model.model.layers:
                layer.input_layernorm.weight.fill_(1.0)
                layer.post_attention_layernorm.weight.fill_(1.0)
                attn = layer.self_attn
                if attn.q_norm is not None:
                    attn.q_norm.weight.fill_(1.0)
                if attn.k_norm is not None:
                    attn.k_norm.weight.fill_(1.0)
                in_projs = (attn.qkv_proj,) if attn.fused else (attn.q_proj, attn.k_proj, attn.v_proj)
                for proj in in_projs:
                    nn.init.normal_(proj.weight, mean=0.0, std=init_std, generator=gen)
                    if proj.bias is not None:
                        proj.bias.zero_()
                out_proj = attn.out_proj if attn.fused else attn.o_proj
                nn.init.normal_(out_proj.weight, mean=0.0, std=resid_std, generator=gen)
                if out_proj.bias is not None:
                    out_proj.bias.zero_()
                mlp = layer.mlp
                mlp_in = (mlp.gate_up_proj,) if mlp.fused else (mlp.gate_proj, mlp.up_proj)
                for proj in mlp_in:
                    nn.init.normal_(proj.weight, mean=0.0, std=init_std, generator=gen)
                nn.init.normal_(mlp.down_proj.weight, mean=0.0, std=resid_std, generator=gen)
        dev = torch.device(device)
        model.to(device=dev, dtype=dtype)
        for mod in model.modules():
            if isinstance(mod, RMSNorm):
                mod.weight.data = mod.weight.data.to(device=dev, dtype=torch.float32)
        return model


# ---------------------------------------------------------------------------
# Pure-Python Byte-Level BPE SovereignTokenizer (zero `tokenizers` dependency)
# ---------------------------------------------------------------------------

def _build_bytes_to_unicode() -> tuple[dict[int, str], dict[str, int]]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = dict(zip(bs, [chr(c) for c in cs]))
    u2b = {v: k for k, v in b2u.items()}
    return b2u, u2b


_BYTES_TO_UNICODE, _UNICODE_TO_BYTES = _build_bytes_to_unicode()


def _pretokenize_byte_bpe(text: str) -> list[str]:
    """Exact pure-Python implementation of the Unicode Byte-Level BPE split pattern."""
    out: list[str] = []
    n = len(text)
    i = 0
    _cat = unicodedata.category
    while i < n:
        ch = text[i]
        # 1) (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if ch == "'" and i + 1 < n:
            two = text[i + 1:i + 3].lower()
            if two in ("re", "ve", "ll"):
                out.append(text[i:i + 3])
                i += 3
                continue
            if text[i + 1].lower() in ("s", "t", "m", "d"):
                out.append(text[i:i + 2])
                i += 2
                continue
        c0 = _cat(ch)[0]
        # 2) [^\r\n\p{L}\p{N}]?\p{L}+
        if c0 == "L":
            j = i + 1
            while j < n and _cat(text[j])[0] == "L":
                j += 1
            out.append(text[i:j])
            i = j
            continue
        if ch not in ("\r", "\n") and c0 != "N" and i + 1 < n and _cat(text[i + 1])[0] == "L":
            j = i + 2
            while j < n and _cat(text[j])[0] == "L":
                j += 1
            out.append(text[i:j])
            i = j
            continue
        # 3) \p{N}
        if c0 == "N":
            out.append(ch)
            i += 1
            continue
        # 4)  ?[^\s\p{L}\p{N}]+[\r\n]*
        k = i + 1 if ch == " " else i
        if k < n:
            ck = text[k]
            ck0 = _cat(ck)[0]
            if not ck.isspace() and ck0 != "L" and ck0 != "N":
                j = k + 1
                while j < n:
                    cj = text[j]
                    cj0 = _cat(cj)[0]
                    if cj.isspace() or cj0 == "L" or cj0 == "N":
                        break
                    j += 1
                while j < n and text[j] in ("\r", "\n"):
                    j += 1
                out.append(text[i:j])
                i = j
                continue
        # 5) \s*[\r\n]+  6) \s+(?!\S)  7) \s+
        if ch.isspace():
            j = i
            last_nl = -1
            while j < n and text[j].isspace():
                if text[j] in ("\r", "\n"):
                    last_nl = j
                j += 1
            if last_nl >= i:
                out.append(text[i:last_nl + 1])
                i = last_nl + 1
                continue
            if j == n:
                out.append(text[i:j])
                i = j
                continue
            if j - 1 > i:
                out.append(text[i:j - 1])
                i = j - 1
                continue
            out.append(text[i:j])
            i = j
            continue
        out.append(ch)
        i += 1
    return out


class SovereignTokenizer:
    """Pure-Python Byte-Level BPE tokenizer (zero HuggingFace `tokenizers` wheel)."""

    def __init__(
        self,
        tokenizer_json: str | Path | bytes | dict,
        *,
        eos_token_id: int = 0,
        stop_token_ids: tuple[int, ...] = (),
    ):
        if isinstance(tokenizer_json, dict):
            raw_bytes = json.dumps(tokenizer_json, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            data = tokenizer_json
        elif isinstance(tokenizer_json, (bytes, bytearray)):
            raw_bytes = bytes(tokenizer_json)
            data = json.loads(raw_bytes.decode("utf-8"))
        else:
            p = Path(tokenizer_json)
            raw_bytes = p.read_bytes()
            data = json.loads(raw_bytes.decode("utf-8"))

        self._raw_bytes = raw_bytes
        norm = data.get("normalizer") or {}
        self._use_nfc = isinstance(norm, dict) and norm.get("type") == "NFC"

        model_sec = data.get("model", {})
        self._vocab: dict[str, int] = {str(k): int(v) for k, v in model_sec.get("vocab", {}).items()}
        self._id_to_tok: dict[int, str] = {v: k for k, v in self._vocab.items()}

        self._ranks: dict[tuple[str, str], int] = {}
        for idx, merge in enumerate(model_sec.get("merges", [])):
            if isinstance(merge, str):
                a, b = merge.split(" ", 1)
            else:
                a, b = str(merge[0]), str(merge[1])
            self._ranks[(a, b)] = idx

        self._added_tokens: dict[str, int] = {}
        self._special_ids: set[int] = set()
        for entry in data.get("added_tokens", []):
            content = str(entry["content"])
            tid = int(entry["id"])
            self._added_tokens[content] = tid
            self._vocab[content] = tid
            self._id_to_tok[tid] = content
            if entry.get("special", False):
                self._special_ids.add(tid)

        if self._added_tokens:
            ordered = sorted(self._added_tokens.keys(), key=len, reverse=True)
            self._added_re: re.Pattern[str] | None = re.compile(
                "(" + "|".join(re.escape(tok) for tok in ordered) + ")"
            )
        else:
            self._added_re = None

        self._bpe_cache: dict[str, tuple[str, ...]] = {}
        self.eos_token_id = int(eos_token_id)
        self.pad_token_id = int(eos_token_id)

        stops = {self.eos_token_id}
        for sid in stop_token_ids:
            stops.add(int(sid))
        for tok_str in ("<|ike_eos|>", "<|ike_end|>", "<|endoftext|>", "<|END|>"):
            tid = self._vocab.get(tok_str)
            if tid is not None:
                stops.add(int(tid))
        for tok_str, tid in self._added_tokens.items():
            if tid in self._special_ids and (tok_str.endswith("_end|>") or tok_str.endswith("_eos|>")):
                stops.add(int(tid))
        self.stop_token_ids = frozenset(stops)

    @classmethod
    def from_file(cls, path: str | Path, *, eos_token_id: int = 0, stop_token_ids: tuple[int, ...] = ()) -> "SovereignTokenizer":
        return cls(path, eos_token_id=eos_token_id, stop_token_ids=stop_token_ids)

    @classmethod
    def from_json_bytes(
        cls,
        raw_bytes: bytes,
        *,
        eos_token_id: int = 0,
        stop_token_ids: tuple[int, ...] = (),
    ) -> "SovereignTokenizer":
        return cls(raw_bytes, eos_token_id=eos_token_id, stop_token_ids=stop_token_ids)

    def to_json_bytes(self) -> bytes:
        return self._raw_bytes

    def _bpe(self, piece_unicode: str) -> tuple[str, ...]:
        cached = self._bpe_cache.get(piece_unicode)
        if cached is not None:
            return cached
        if len(piece_unicode) <= 1:
            res = (piece_unicode,)
            self._bpe_cache[piece_unicode] = res
            return res

        ranks = self._ranks
        word = list(piece_unicode)
        while len(word) > 1:
            best_rank = 10**18
            best_pair: tuple[str, str] | None = None
            for i in range(len(word) - 1):
                r = ranks.get((word[i], word[i + 1]))
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = (word[i], word[i + 1])
            if best_pair is None:
                break
            first, second = best_pair
            merged = first + second
            new_word: list[str] = []
            i = 0
            lw = len(word)
            while i < lw:
                if i + 1 < lw and word[i] == first and word[i + 1] == second:
                    new_word.append(merged)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word

        res = tuple(word)
        if len(self._bpe_cache) < 200_000:
            self._bpe_cache[piece_unicode] = res
        return res

    def _encode_plain_segment(self, segment: str) -> list[int]:
        if not segment:
            return []
        if self._use_nfc:
            segment = unicodedata.normalize("NFC", segment)
        ids: list[int] = []
        vocab = self._vocab
        b2u = _BYTES_TO_UNICODE
        for chunk in _pretokenize_byte_bpe(segment):
            u_piece = "".join(b2u[b] for b in chunk.encode("utf-8"))
            for tok in self._bpe(u_piece):
                tid = vocab.get(tok)
                if tid is not None:
                    ids.append(tid)
                else:
                    for ch in tok:
                        cid = vocab.get(ch)
                        if cid is not None:
                            ids.append(cid)
        return ids

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        if not text:
            return []
        if not self._added_re:
            return self._encode_plain_segment(text)
        ids: list[int] = []
        for part in self._added_re.split(text):
            if not part:
                continue
            added_id = self._added_tokens.get(part)
            if added_id is not None:
                ids.append(added_id)
            else:
                ids.extend(self._encode_plain_segment(part))
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        out_parts: list[str] = []
        pending = bytearray()
        u2b = _UNICODE_TO_BYTES
        id_to_tok = self._id_to_tok
        special_ids = self._special_ids

        for tid in ids:
            itid = int(tid)
            if itid in special_ids:
                if skip_special_tokens:
                    continue
                if pending:
                    out_parts.append(pending.decode("utf-8", errors="replace"))
                    pending.clear()
                tok_str = id_to_tok.get(itid, "")
                if tok_str:
                    out_parts.append(tok_str)
                continue
            tok_str = id_to_tok.get(itid)
            if tok_str is None:
                continue
            for ch in tok_str:
                b = u2b.get(ch)
                if b is not None:
                    pending.append(b)
                else:
                    if pending:
                        out_parts.append(pending.decode("utf-8", errors="replace"))
                        pending.clear()
                    out_parts.append(ch)
        if pending:
            out_parts.append(pending.decode("utf-8", errors="replace"))
        return "".join(out_parts)

    def save(self, out_dir: str | Path) -> Path:
        dest = Path(out_dir) / "tokenizer.json"
        dest.write_bytes(self._raw_bytes)
        return dest


# Backwards-compatible alias
FastTokenizer = SovereignTokenizer


# ---------------------------------------------------------------------------
# Pure-Python Safetensors Reader & Direct HTTPS Bootstrap Downloader
# ---------------------------------------------------------------------------

def _tensor_to_raw_bytes(tensor: torch.Tensor) -> bytes:
    c = tensor.detach().cpu().contiguous()
    nbytes = c.numel() * c.element_size()
    if nbytes == 0:
        return b""
    return ctypes.string_at(c.data_ptr(), nbytes)


def _tensor_from_buffer_view(buf, dtype: torch.dtype, shape: list[int], offset: int, nbytes: int) -> torch.Tensor:
    if nbytes == 0:
        return torch.empty(shape, dtype=dtype)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        raw = torch.frombuffer(buf, dtype=torch.uint8, count=nbytes, offset=offset)
    return raw.view(dtype).reshape(shape).clone()


def read_safetensors_file(path: str | Path) -> dict[str, torch.Tensor]:
    """Read a `.safetensors` file in pure Python + PyTorch (zero `safetensors` package)."""
    fpath = Path(path)
    with fpath.open("rb") as fh:
        header_len_bytes = fh.read(8)
        if len(header_len_bytes) != 8:
            raise ValueError(f"Truncated safetensors header in {fpath}")
        header_len = struct.unpack("<Q", header_len_bytes)[0]
        header = json.loads(fh.read(header_len).decode("utf-8"))
        data_base = 8 + header_len
        file_size = fpath.stat().st_size
        tensors: dict[str, torch.Tensor] = {}
        if file_size > data_base:
            with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                for name, meta in header.items():
                    if name == "__metadata__":
                        continue
                    dtype_key = str(meta["dtype"])
                    if dtype_key not in _STR_TO_DTYPE:
                        raise ValueError(f"Unsupported safetensors dtype {dtype_key!r} for {name}")
                    start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
                    tensors[name] = _tensor_from_buffer_view(
                        mm,
                        _STR_TO_DTYPE[dtype_key],
                        [int(d) for d in meta["shape"]],
                        data_base + start,
                        end - start,
                    )
        else:
            for name, meta in header.items():
                if name == "__metadata__":
                    continue
                tensors[name] = torch.empty([int(d) for d in meta["shape"]], dtype=_STR_TO_DTYPE[str(meta["dtype"])])
    return tensors


def _download_https_file(url: str, dest: Path, *, retries: int = 3) -> Path:
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "IKE-Native/1.0"}
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token.strip()}"
    last_err: Exception | None = None
    try:
        import certifi
        ssl_ctx = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        ssl_ctx = ssl.create_default_context()
    for attempt in range(retries):
        tmp = dest.with_suffix(dest.suffix + f".tmp.{os.getpid()}")
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=120, context=ssl_ctx) as resp, tmp.open("wb") as out:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            os.replace(tmp, dest)
            return dest
        except urllib.error.HTTPError as exc:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            if exc.code in (401, 403, 404):
                raise
            last_err = exc
        except Exception as exc:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            last_err = exc
        time.sleep(min(4.0, 1.0 + attempt))
    raise RuntimeError(f"Failed to download {url}: {last_err}")


def resolve_model_dir(model_id_or_path: str | Path) -> Path:
    """Resolve local folder or download bootstrap files via pure-Python stdlib HTTPS."""
    candidate = Path(model_id_or_path)
    if candidate.is_dir() and ((candidate / "model.ike").is_file() or (candidate / "config.json").is_file()):
        return candidate

    repo_id = str(model_id_or_path).strip()
    cache_root = Path(os.getenv("IKE_MODEL_CACHE") or (Path.home() / ".cache" / "ike" / "bootstrap"))
    local_dir = cache_root / repo_id.replace("/", "--")
    local_dir.mkdir(parents=True, exist_ok=True)
    base_url = f"https://huggingface.co/{repo_id}/resolve/main"

    _download_https_file(f"{base_url}/config.json", local_dir / "config.json")
    _download_https_file(f"{base_url}/tokenizer.json", local_dir / "tokenizer.json")
    try:
        _download_https_file(f"{base_url}/model.safetensors", local_dir / "model.safetensors")
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise
        idx_path = _download_https_file(
            f"{base_url}/model.safetensors.index.json",
            local_dir / "model.safetensors.index.json",
        )
        index = json.loads(idx_path.read_text(encoding="utf-8"))
        for shard in sorted(set(index.get("weight_map", {}).values())):
            _download_https_file(f"{base_url}/{shard}", local_dir / shard)
    return local_dir


def _load_safetensors_state(model_dir: Path) -> dict[str, torch.Tensor]:
    single = model_dir / "model.safetensors"
    if single.is_file():
        return read_safetensors_file(single)
    idx_file = model_dir / "model.safetensors.index.json"
    if idx_file.is_file():
        index = json.loads(idx_file.read_text(encoding="utf-8"))
        state: dict[str, torch.Tensor] = {}
        for shard in sorted(set(index.get("weight_map", {}).values())):
            state.update(read_safetensors_file(model_dir / shard))
        return state
    raise FileNotFoundError(f"No model.safetensors found in {model_dir}")


# ---------------------------------------------------------------------------
# Proprietary `.ike` Single-File Binary Model Format (`IKE\x00MODL`)
# ---------------------------------------------------------------------------

def is_ike_file(path: str | Path) -> bool:
    p = Path(path)
    if not p.is_file():
        return False
    if p.suffix.lower() == ".ike":
        return True
    try:
        with p.open("rb") as fh:
            return fh.read(len(IKE_MAGIC)) == IKE_MAGIC
    except OSError:
        return False


_V2_TOP_TO_IKE = {
    "model.embed_tokens.weight": "tok_emb",
    "model.norm.weight": "final_norm",
    "lm_head.weight": "out_head",
}
_V2_IKE_TO_TOP = {v: k for k, v in _V2_TOP_TO_IKE.items()}
_V2_LAYER_TO_IKE = {
    "input_layernorm.weight": "norm_a",
    "post_attention_layernorm.weight": "norm_f",
    "self_attn.qkv_proj.weight": "attn.qkv.w",
    "self_attn.qkv_proj.bias": "attn.qkv.b",
    "self_attn.out_proj.weight": "attn.out.w",
    "self_attn.out_proj.bias": "attn.out.b",
    "self_attn.q_norm.weight": "attn.qn",
    "self_attn.k_norm.weight": "attn.kn",
    "mlp.gate_up_proj.weight": "ffn.gate_up",
    "mlp.down_proj.weight": "ffn.down",
}
_V2_IKE_TO_LAYER = {v: k for k, v in _V2_LAYER_TO_IKE.items()}


def _to_ike_v2_key(name: str) -> str:
    if name in _V2_TOP_TO_IKE:
        return _V2_TOP_TO_IKE[name]
    if name.startswith("model.layers."):
        rest = name[len("model.layers."):]
        idx, _, sub = rest.partition(".")
        if sub in _V2_LAYER_TO_IKE:
            return f"blk.{idx}.{_V2_LAYER_TO_IKE[sub]}"
    return name


def _from_ike_v2_key(name: str) -> str:
    if name in _V2_IKE_TO_TOP:
        return _V2_IKE_TO_TOP[name]
    if name.startswith("blk."):
        rest = name[len("blk."):]
        idx, _, sub = rest.partition(".")
        if sub in _V2_IKE_TO_LAYER:
            return f"model.layers.{idx}.{_V2_IKE_TO_LAYER[sub]}"
    return name


def save_ike_model(
    model: SovereignLM,
    tokenizer: SovereignTokenizer | ByteBPE,
    out_path: str | Path,
    *,
    dtype: torch.dtype | None = None,
    lineage: dict | None = None,
) -> dict:
    """Save config, embedded tokenizer, and all weights into one SHA-256-verified `.ike` file."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(tokenizer, ByteBPE):
        if (tokenizer.vocab_size, tokenizer.eos_token_id) != (model.config.vocab_size, model.config.eos_token_id):
            raise ValueError("ByteBPE vocabulary or EOS mismatch")
    tok_blob = zlib.compress(tokenizer.to_json_bytes(), level=6)
    use_v2 = bool(getattr(model.config, "fused_projections", False))
    fmt_ver = IKE_FORMAT_VERSION_V2 if use_v2 else IKE_FORMAT_VERSION
    fmt_name = "ike-sovereign-v2" if use_v2 else "ike-sovereign-v1"
    state_items = list(model.state_dict().items())
    tensor_meta: dict[str, dict] = {}
    cursor = len(tok_blob)
    payload_hasher = sha256()
    payload_hasher.update(tok_blob)
    for name, tensor in state_items:
        disk_name = _to_ike_v2_key(name) if use_v2 else name
        t = tensor.detach().cpu()
        if dtype is not None and t.is_floating_point() and t.ndim >= 2:
            t = t.to(dtype)
        t = t.contiguous()
        dtype_str = _DTYPE_TO_STR.get(t.dtype)
        if dtype_str is None:
            raise ValueError(f"Unsupported tensor dtype for .ike export: {t.dtype} ({name})")
        raw = _tensor_to_raw_bytes(t)
        payload_hasher.update(raw)
        tensor_meta[disk_name] = {
            "dtype": dtype_str,
            "shape": list(t.shape),
            "offset": cursor,
            "nbytes": len(raw),
        }
        cursor += len(raw)
    payload_digest = payload_hasher.hexdigest()
    header = {
        "format": fmt_name,
        "owner": "Tomey General Company, LLC",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": asdict(model.config),
        "lineage": lineage or {},
        "tokenizer": {
            "kind": "ike-byte-bpe-v1" if isinstance(tokenizer, ByteBPE) else "legacy-bpe",
            "encoding": "zlib-json",
            "offset": 0,
            "nbytes": len(tok_blob),
            "eos_token_id": tokenizer.eos_token_id,
            "stop_token_ids": sorted(int(s) for s in tokenizer.stop_token_ids),
            **({"digest": tokenizer.digest()} if isinstance(tokenizer, ByteBPE) else {}),
        },
        "tensors": tensor_meta,
        "payload_bytes": cursor,
        "payload_sha256": payload_digest,
    }
    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    tmp = dest.with_suffix(dest.suffix + f".tmp.{os.getpid()}")
    try:
        with tmp.open("wb") as fh:
            fh.write(IKE_MAGIC)
            fh.write(struct.pack("<IQ", fmt_ver, len(header_bytes)))
            fh.write(header_bytes)
            fh.write(tok_blob)
            for _name, tensor in state_items:
                t = tensor.detach().cpu()
                if dtype is not None and t.is_floating_point() and t.ndim >= 2:
                    t = t.to(dtype)
                fh.write(_tensor_to_raw_bytes(t))
        os.replace(tmp, dest)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return {
        "path": str(dest),
        "bytes": dest.stat().st_size,
        "format": fmt_name,
        "payload_sha256": payload_digest,
        "tensor_count": len(tensor_meta),
        "config": header["config"],
    }


def load_ike_model(
    ike_path: str | Path,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
    verify_sha256: bool = True,
) -> tuple[SovereignLM, SovereignTokenizer, dict]:
    """Load a standalone proprietary `.ike` binary file with SHA-256 integrity verification."""
    fpath = Path(ike_path)
    dev = torch.device(device)
    with fpath.open("rb") as fh:
        magic = fh.read(len(IKE_MAGIC))
        if magic != IKE_MAGIC:
            raise ValueError(f"Not a valid .ike model file: {fpath}")
        ver, header_len = struct.unpack("<IQ", fh.read(12))
        if ver not in (IKE_FORMAT_VERSION, IKE_FORMAT_VERSION_V2):
            raise ValueError(f"Unsupported .ike format version: {ver}")
        header = json.loads(fh.read(header_len).decode("utf-8"))
        payload_base = len(IKE_MAGIC) + 12 + header_len

        if verify_sha256:
            expected = str(header.get("payload_sha256", ""))
            h = sha256()
            fh.seek(payload_base)
            while True:
                chunk = fh.read(4 * 1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
            actual = h.hexdigest()
            if actual != expected:
                raise ValueError(f".ike payload SHA-256 mismatch: expected {expected}, got {actual}")

        tok_meta = header["tokenizer"]
        fh.seek(payload_base + int(tok_meta["offset"]))
        tok_raw = zlib.decompress(fh.read(int(tok_meta["nbytes"])))
        kind = tok_meta.get("kind", "legacy-bpe")
        if kind == "ike-byte-bpe-v1":
            tokenizer = ByteBPE.from_json_bytes(tok_raw)
            if (tokenizer.vocab_size != header["config"]["vocab_size"]
                    or tokenizer.eos_token_id != header["config"]["eos_token_id"]
                    or tokenizer.eos_token_id != tok_meta["eos_token_id"]
                    or sorted(tokenizer.stop_token_ids) != tok_meta["stop_token_ids"]):
                raise ValueError("Invalid embedded ByteBPE metadata")
        elif kind == "legacy-bpe":
            tokenizer = SovereignTokenizer.from_json_bytes(
                tok_raw,
                eos_token_id=int(tok_meta.get("eos_token_id", header["config"].get("eos_token_id", 0))),
                stop_token_ids=tuple(int(x) for x in tok_meta.get("stop_token_ids", [])),
            )
    
        else:
            raise ValueError(f"Unknown IKE tokenizer {kind}")

        cfg = SovereignConfig.from_dict(header["config"])
        if dtype is None:
            from .training import resolve_precision
            prec = resolve_precision("auto", dev)
            dtype = torch.bfloat16 if (prec == "bf16" and hasattr(torch, "bfloat16")) else torch.float32

        raw_state: dict[str, torch.Tensor] = {}
        is_v2 = (ver == IKE_FORMAT_VERSION_V2) or (header.get("format") == "ike-sovereign-v2")
        with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            for disk_name, meta in header["tensors"].items():
                name = _from_ike_v2_key(disk_name) if is_v2 else disk_name
                if cfg.tie_word_embeddings and name == "lm_head.weight":
                    continue
                t = _tensor_from_buffer_view(
                    mm,
                    _STR_TO_DTYPE[str(meta["dtype"])],
                    [int(d) for d in meta["shape"]],
                    payload_base + int(meta["offset"]),
                    int(meta["nbytes"]),
                )
                target_dt = torch.float32 if (t.ndim == 1 and t.is_floating_point()) else dtype
                if t.dtype != target_dt or t.device != dev:
                    t = t.to(device=dev, dtype=target_dt)
                raw_state[name] = t

    with torch.device("meta"):
        model = SovereignLM(cfg)
    missing, unexpected = model.load_state_dict(raw_state, strict=False, assign=True)
    raw_state.clear()
    if missing or unexpected:
        raise RuntimeError(f".ike weight layout mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")
    model.rotary = RotaryCache(cfg.head_dim, theta=cfg.rope_theta)
    for p in model.parameters():
        p.requires_grad_(True)
    for mod in model.modules():
        if isinstance(mod, RMSNorm):
            mod.weight.data = mod.weight.data.to(device=dev, dtype=torch.float32)
    tokenizer.ike_payload = header["payload_sha256"]
    model.ike_meta = {
        "format": header.get("format", "ike-sovereign-v2" if is_v2 else "ike-sovereign-v1"),
        "owner": header.get("owner", ""),
        "created_utc": header.get("created_utc", ""),
        "payload_sha256": header.get("payload_sha256", ""),
        "lineage": header.get("lineage", {}),
        "tokenizer_kind": kind,
        "tokenizer_digest": tok_meta.get("digest"),
    }
    return model, tokenizer, header


def load_sovereign_lm(
    model_id_or_path: str | Path,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
) -> tuple[SovereignLM, SovereignTokenizer]:
    """Load from `.ike` file, local directory, or bootstrap model ID with ZERO HuggingFace packages."""
    candidate = Path(model_id_or_path)
    if is_ike_file(candidate):
        model, tokenizer, _hdr = load_ike_model(candidate, device=device, dtype=dtype)
        return model, tokenizer
    if candidate.is_dir() and is_ike_file(candidate / "model.ike"):
        model, tokenizer, _hdr = load_ike_model(candidate / "model.ike", device=device, dtype=dtype)
        return model, tokenizer

    dev = torch.device(device)
    model_dir = resolve_model_dir(model_id_or_path)
    if is_ike_file(model_dir / "model.ike"):
        model, tokenizer, _hdr = load_ike_model(model_dir / "model.ike", device=dev, dtype=dtype)
        return model, tokenizer

    cfg = SovereignConfig.from_json(model_dir / "config.json")
    if dtype is None:
        from .training import resolve_precision
        prec = resolve_precision("auto", dev)
        dtype = torch.bfloat16 if (prec == "bf16" and hasattr(torch, "bfloat16")) else torch.float32

    raw_state = _load_safetensors_state(model_dir)
    if cfg.tie_word_embeddings and "lm_head.weight" in raw_state:
        raw_state.pop("lm_head.weight", None)
    for k in list(raw_state.keys()):
        t = raw_state[k]
        target_dt = torch.float32 if (t.ndim == 1 and t.is_floating_point()) else dtype
        if t.dtype != target_dt or t.device != dev:
            raw_state[k] = t.to(device=dev, dtype=target_dt)
    with torch.device("meta"):
        model = SovereignLM(cfg)
    missing, unexpected = model.load_state_dict(raw_state, strict=False, assign=True)
    raw_state.clear()
    if missing or unexpected:
        raise RuntimeError(f"Weight layout mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")
    model.rotary = RotaryCache(cfg.head_dim, theta=cfg.rope_theta)
    for p in model.parameters():
        p.requires_grad_(True)
    for mod in model.modules():
        if isinstance(mod, RMSNorm):
            mod.weight.data = mod.weight.data.to(device=dev, dtype=torch.float32)
    tokenizer = SovereignTokenizer.from_file(model_dir / "tokenizer.json", eos_token_id=cfg.eos_token_id)
    return model, tokenizer


def save_sovereign_lm(
    model: SovereignLM,
    tokenizer: SovereignTokenizer | ByteBPE,
    out_path: str | Path,
    *,
    dtype: torch.dtype | None = None,
    lineage: dict | None = None,
) -> Path:
    """Persist standalone weights + tokenizer + config in proprietary `.ike` binary format."""
    p = Path(out_path)
    if p.suffix.lower() == ".ike":
        save_ike_model(model, tokenizer, p, dtype=dtype, lineage=lineage)
        return p
    p.mkdir(parents=True, exist_ok=True)
    ike_file = p / "model.ike"
    save_ike_model(model, tokenizer, ike_file, dtype=dtype, lineage=lineage)
    return ike_file


class Int8WeightLinear(nn.Module):
    """Pure-PyTorch per-channel int8 weight-only linear fallback for PyTorch 2.10+ compatibility."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        w = linear.weight.detach().cpu().float()
        scale = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
        qweight = torch.round(w / scale).clamp(-127, 127).to(torch.int8)
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.register_buffer("qweight", qweight)
        self.register_buffer("scale", scale.squeeze(-1))
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().cpu().float().clone())
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.qweight.float() * self.scale.unsqueeze(-1)
        return F.linear(x.float(), w, self.bias).to(x.dtype)


def _equalize_for_int8(target: SovereignLM) -> None:
    """Exact function-preserving channel equalization prior to CPU INT8 quantization.

    Absorbs layernorm scale stretches into following projections and balances V<->O and
    up<->down channel scales so rotated/fused IKE v2 weights quantize without outlier collapse.
    """
    with torch.no_grad():
        for layer in target.model.layers:
            attn = layer.self_attn
            mlp = layer.mlp

            # 1. Absorb input_layernorm weights into attention input projections (exact identity).
            in_w = layer.input_layernorm.weight.detach().float().clone()
            layer.input_layernorm.weight.data.fill_(1.0)
            if attn.fused:
                attn.qkv_proj.weight.data.mul_(in_w.unsqueeze(0).to(attn.qkv_proj.weight.dtype))
            else:
                for proj in (attn.q_proj, attn.k_proj, attn.v_proj):
                    proj.weight.data.mul_(in_w.unsqueeze(0).to(proj.weight.dtype))

            # 2. Balance V rows <-> O columns per KV group.
            n_kv = attn.num_kv_heads
            n_heads = attn.num_heads
            n_groups = attn.num_kv_groups
            hd = attn.head_dim
            hidden = target.config.hidden_size
            v_w = attn.qkv_proj.weight[-attn._kv_dim:] if attn.fused else attn.v_proj.weight
            v_b = (
                attn.qkv_proj.bias[-attn._kv_dim:]
                if (attn.fused and attn.qkv_proj.bias is not None)
                else (attn.v_proj.bias if (not attn.fused and attn.v_proj.bias is not None) else None)
            )
            o_w = attn.out_proj.weight if attn.fused else attn.o_proj.weight
            vw = v_w.view(n_kv, hd, hidden)
            ow = o_w.view(hidden, n_heads, hd)
            for g in range(n_kv):
                v_rms = vw[g].float().norm(dim=1).clamp(min=1e-6)
                o_rms = ow[:, g * n_groups:(g + 1) * n_groups, :].float().norm(dim=(0, 1)).clamp(min=1e-6)
                s = (o_rms / v_rms).sqrt().clamp(0.05, 20.0)
                vw[g].mul_(s.unsqueeze(1).to(vw.dtype))
                if v_b is not None:
                    v_b.view(n_kv, hd)[g].mul_(s.to(v_b.dtype))
                ow[:, g * n_groups:(g + 1) * n_groups, :].div_(s.view(1, 1, hd).to(ow.dtype))

            # 3. Absorb post_attention_layernorm weights into MLP input projections (exact identity).
            post_w = layer.post_attention_layernorm.weight.detach().float().clone()
            layer.post_attention_layernorm.weight.data.fill_(1.0)
            if mlp.fused:
                mlp.gate_up_proj.weight.data.mul_(post_w.unsqueeze(0).to(mlp.gate_up_proj.weight.dtype))
                inter = mlp.down_proj.in_features
                up_w = mlp.gate_up_proj.weight[inter:]
            else:
                mlp.gate_proj.weight.data.mul_(post_w.unsqueeze(0).to(mlp.gate_proj.weight.dtype))
                mlp.up_proj.weight.data.mul_(post_w.unsqueeze(0).to(mlp.up_proj.weight.dtype))
                up_w = mlp.up_proj.weight

            # 4. Balance up_proj rows <-> down_proj columns (exact SwiGLU identity).
            dn_w = mlp.down_proj.weight
            up_max = up_w.float().abs().amax(dim=1).clamp(min=1e-6)
            dn_max = dn_w.float().abs().amax(dim=0).clamp(min=1e-6)
            s_mlp = (dn_max / up_max).sqrt().clamp(0.02, 50.0)
            up_w.mul_(s_mlp.unsqueeze(1).to(up_w.dtype))
            dn_w.div_(s_mlp.unsqueeze(0).to(dn_w.dtype))


def _apply_int8_weight_only_fallback(module: nn.Module, *, skip_names: tuple[str, ...] = ("lm_head", "down_proj")) -> nn.Module:
    for name, child in list(module.named_children()):
        if name in skip_names:
            continue
        if isinstance(child, nn.Linear):
            setattr(module, name, Int8WeightLinear(child))
        else:
            _apply_int8_weight_only_fallback(child, skip_names=skip_names)
    return module


def _quantize_cpu_linears(target: SovereignLM) -> SovereignLM:
    _equalize_for_int8(target)
    quant_ns = getattr(getattr(torch, "ao", None), "quantization", None) or getattr(torch, "quantization", None)
    qdyn = getattr(quant_ns, "quantize_dynamic", None) if quant_ns is not None else None
    qcfg_cls = getattr(quant_ns, "QConfig", None) if quant_ns is not None else None
    act_obs = getattr(quant_ns, "default_dynamic_quant_observer", None) if quant_ns is not None else None
    pc_obs = getattr(quant_ns, "PerChannelMinMaxObserver", None) if quant_ns is not None else None
    if qdyn is not None and qcfg_cls is not None and act_obs is not None and pc_obs is not None:
        try:
            pc_qcfg = qcfg_cls(
                activation=act_obs,
                weight=pc_obs.with_args(
                    dtype=torch.qint8,
                    qscheme=torch.per_channel_symmetric,
                    ch_axis=0,
                ),
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                warnings.simplefilter("ignore", UserWarning)
                for layer in target.model.layers:
                    # Per-channel symmetric INT8 on attention + SwiGLU gate/up projections;
                    # keep down_proj and lm_head in FP32 to prevent SwiGLU & logit outlier collapse.
                    layer.self_attn = qdyn(layer.self_attn, qconfig_spec={nn.Linear: pc_qcfg}, inplace=True)
                    if layer.mlp.fused:
                        layer.mlp.gate_up_proj = qdyn(
                            nn.Sequential(layer.mlp.gate_up_proj),
                            qconfig_spec={nn.Linear: pc_qcfg},
                            inplace=True,
                        )[0]
                    else:
                        layer.mlp.gate_proj = qdyn(
                            nn.Sequential(layer.mlp.gate_proj),
                            qconfig_spec={nn.Linear: pc_qcfg},
                            inplace=True,
                        )[0]
                        layer.mlp.up_proj = qdyn(
                            nn.Sequential(layer.mlp.up_proj),
                            qconfig_spec={nn.Linear: pc_qcfg},
                            inplace=True,
                        )[0]
                return target
        except (AttributeError, RuntimeError, NotImplementedError):
            pass
    return _apply_int8_weight_only_fallback(target)


def quantize_int8_cpu(model: SovereignLM, *, inplace: bool = False) -> SovereignLM:
    """Return an int8-quantized CPU model of merged linear layers for fast local inference.

    When inplace=True, converts weights in place so 1B-3B models never spike 2x-3x RAM.
    """
    import gc

    if inplace:
        model.eval()
        with torch.no_grad():
            for p in model.parameters():
                if p.device.type != "cpu" or p.dtype != torch.float32:
                    p.data = p.data.detach().cpu().float()
        model.rotary = RotaryCache(model.config.head_dim, theta=model.config.rope_theta)
        gc.collect()
        return _quantize_cpu_linears(model)
    with torch.device("meta"):
        cpu_copy = SovereignLM(model.config)
    state_fp32 = {}
    for k, v in model.state_dict().items():
        state_fp32[k] = v.detach().cpu().float().clone()
    cpu_copy.load_state_dict(state_fp32, strict=False, assign=True)
    state_fp32.clear()
    cpu_copy.rotary = RotaryCache(model.config.head_dim, theta=model.config.rope_theta)
    cpu_copy.eval()
    gc.collect()
    return _quantize_cpu_linears(cpu_copy)


def _sample_next_token(
    logits: torch.Tensor,
    generated: list[int],
    *,
    temperature: float = 0.0,
    top_p: float = 1.0,
    repetition_penalty: float = 1.12,
    penalty_window: int = 64,
) -> int:
    scores = logits[0, -1].float()
    if repetition_penalty > 1.0 and generated:
        recent = set(generated[-penalty_window:])
        for tid in recent:
            val = scores[tid]
            scores[tid] = val / repetition_penalty if val > 0 else val * repetition_penalty
    if temperature <= 0.0:
        return int(torch.argmax(scores).item())
    probs = torch.softmax(scores / temperature, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        keep = (cum_probs - sorted_probs) < top_p
        keep[0] = True
        filtered = torch.where(keep, sorted_probs, torch.zeros_like(sorted_probs))
        total = filtered.sum()
        if total > 0:
            filtered = filtered / total
            pick = int(torch.multinomial(filtered, num_samples=1).item())
            return int(sorted_idx[pick].item())
    return int(torch.multinomial(probs, num_samples=1).item())


def find_prompt_lookup_draft(
    history_ids: list[int],
    *,
    max_draft: int = 4,
    min_ngram: int = 3,
) -> list[int]:
    """Find a lossless n-gram continuation draft from earlier prompt/output tokens (PLD)."""
    n_hist = len(history_ids)
    if n_hist < min_ngram + 2 or max_draft <= 0:
        return []
    for ngram in (min_ngram, max(2, min_ngram - 1)):
        if n_hist < ngram + 2:
            continue
        needle = history_ids[-ngram:]
        limit = n_hist - ngram - 1
        for pos in range(limit, -1, -1):
            if history_ids[pos : pos + ngram] == needle:
                start = pos + ngram
                end = min(start + max_draft, n_hist - ngram)
                if end > start:
                    return list(history_ids[start:end])
    return []


def stream_generate(
    model: SovereignLM,
    tokenizer: SovereignTokenizer | ByteBPE,
    prompt_ids: list[int],
    *,
    kv_cache: StaticKVCache | None = None,
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    top_p: float = 1.0,
    repetition_penalty: float = 1.12,
    stop_strings: tuple[str, ...] = ("### Instruction:",),
    dola_alpha: float = 0.0,
    prompt_lookup: bool = False,
    lookup_window: int = 4,
    knn_store=None,
    knn_lambda: float = 0.35,
) -> tuple[Iterator[str], dict]:
    """Native zero-allocation token streaming with optional DoLa contrast & lossless Prompt-Lookup decoding."""
    device = model.model.embed_tokens.weight.device
    stats = {
        "tokens_generated": 0,
        "ttft_ms": 0.0,
        "elapsed_s": 0.0,
        "tok_per_sec": 0.0,
        "stopped_by": "max_tokens",
        "speculative_accepted": 0,
        "knn_hits": 0,
    }

    def _iter() -> Iterator[str]:
        nonlocal kv_cache
        model.eval()
        if kv_cache is None:
            kv_cache = model.make_kv_cache(max_seq_len=max(512, len(prompt_ids) + max_new_tokens + 64))
        t0 = time.perf_counter()
        generated: list[int] = []
        from .response_style import stable_part
        decoded_so_far = full_text = ""
        is_byte_bpe = isinstance(tokenizer, ByteBPE)
        utf8_decoder = codecs.getincrementaldecoder("utf-8")("replace") if is_byte_bpe else None
        byte_expansions = tokenizer._expansions() if is_byte_bpe else None
        base_vocab_size = tokenizer.base_vocab_size if is_byte_bpe else 0
        eos_id = tokenizer.eos_token_id
        step_inp = torch.empty((1, 1), dtype=torch.long, device=device)

        def _mask_protocol(lg: torch.Tensor) -> None:
            if is_byte_bpe:
                lg[..., base_vocab_size:eos_id] = -torch.inf
                lg[..., eos_id + 1:] = -torch.inf

        def _emit_token(tid: int) -> tuple[str | None, bool]:
            nonlocal full_text, decoded_so_far
            generated.append(tid)
            stats["tokens_generated"] = len(generated)
            if is_byte_bpe and utf8_decoder is not None and byte_expansions is not None:
                if 0 <= tid < len(byte_expansions):
                    full_text += utf8_decoder.decode(byte_expansions[tid], final=False)
                else:
                    raise ValueError(f"Invalid or privileged token in ordinary decode: {tid}")
            else:
                full_text = tokenizer.decode(generated, skip_special_tokens=True)
            for s in stop_strings:
                if s and s in full_text:
                    clean = full_text.split(s, 1)[0]
                    delta = clean[len(decoded_so_far):]
                    decoded_so_far = clean
                    stats["stopped_by"] = f"stop:{s}"
                    return (delta or None), True
            stable = stable_part(full_text, stop_strings)
            delta = stable[len(decoded_so_far):]
            decoded_so_far = stable
            return (delta or None), False

        use_pld = bool(prompt_lookup and temperature <= 0.0 and lookup_window >= 2 and knn_store is None)
        with torch.inference_mode():
            inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
            logits, _ = model(inp, kv_cache=kv_cache, last_only=True, dola_alpha=dola_alpha)
            if len(kv_cache.token_ids) + len(prompt_ids) == kv_cache.seq_len:
                kv_cache.token_ids.extend(prompt_ids)
            while len(generated) < max_new_tokens:
                if knn_store is not None and getattr(model, "_last_hidden", None) is not None and knn_lambda > 0.0:
                    logits, _knn_hit = knn_store.blend_torch_logits(logits, model._last_hidden, lam=knn_lambda)
                    if _knn_hit:
                        stats["knn_hits"] += 1
                _mask_protocol(logits)
                next_id = _sample_next_token(
                    logits,
                    generated,
                    temperature=temperature,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                )
                if not generated:
                    stats["ttft_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                if next_id in tokenizer.stop_token_ids:
                    stats["stopped_by"] = "eos"
                    break
                delta, hit_stop = _emit_token(next_id)
                if delta:
                    yield delta
                if hit_stop or len(generated) >= max_new_tokens:
                    break

                # Lossless Prompt-Lookup Speculative Verification (CPU RAM bandwidth multiplier)
                if use_pld:
                    remaining = max_new_tokens - len(generated)
                    max_k = min(int(lookup_window), remaining - 1, max(0, kv_cache.max_seq_len - kv_cache.seq_len - 2))
                    history_ids = list(kv_cache.token_ids) + [next_id]
                    draft_ids = find_prompt_lookup_draft(history_ids, max_draft=max_k) if max_k >= 2 else []
                    if len(draft_ids) >= 2:
                        verify_seq = [next_id] + draft_ids
                        base_seq_len = kv_cache.seq_len
                        batch_inp = torch.tensor([verify_seq], dtype=torch.long, device=device)
                        batch_logits, _ = model(batch_inp, kv_cache=kv_cache, last_only=False, dola_alpha=dola_alpha)
                        _mask_protocol(batch_logits)
                        accepted = 0
                        next_step_logits: torch.Tensor | None = None
                        stop_now = False
                        for j, cand_id in enumerate(draft_ids):
                            pred_id = _sample_next_token(
                                batch_logits[:, j : j + 1, :],
                                generated,
                                temperature=0.0,
                                top_p=1.0,
                                repetition_penalty=repetition_penalty,
                            )
                            if pred_id == cand_id:
                                if pred_id in tokenizer.stop_token_ids:
                                    stats["stopped_by"] = "eos"
                                    stop_now = True
                                    break
                                d_txt, d_stop = _emit_token(pred_id)
                                if d_txt:
                                    yield d_txt
                                accepted += 1
                                stats["speculative_accepted"] += 1
                                if d_stop or len(generated) >= max_new_tokens:
                                    stop_now = True
                                    break
                            else:
                                keep_len = base_seq_len + 1 + accepted
                                kv_cache.rewind(keep_len)
                                if len(kv_cache.token_ids) == base_seq_len:
                                    kv_cache.token_ids.extend(verify_seq[: 1 + accepted])
                                next_step_logits = batch_logits[:, j : j + 1, :]
                                break
                        if stop_now:
                            break
                        if next_step_logits is not None:
                            logits = next_step_logits
                            continue
                        if len(kv_cache.token_ids) == base_seq_len:
                            kv_cache.token_ids.extend(verify_seq)
                        logits = batch_logits[:, -1:, :]
                        continue

                step_inp[0, 0] = next_id
                logits, _ = model(step_inp, kv_cache=kv_cache, last_only=True, dola_alpha=dola_alpha)
                if len(kv_cache.token_ids) + 1 == kv_cache.seq_len:
                    kv_cache.token_ids.append(next_id)

        if not stats["stopped_by"].startswith("stop:") and len(full_text) > len(decoded_so_far):
            yield full_text[len(decoded_so_far):]
        elapsed = max(1e-6, time.perf_counter() - t0)
        stats["tokens_generated"] = len(generated)
        stats["elapsed_s"] = round(elapsed, 4)
        stats["tok_per_sec"] = round(len(generated) / elapsed, 2)

    return _iter(), stats


def generate_text(
    model: SovereignLM,
    tokenizer: SovereignTokenizer | ByteBPE,
    prompt_ids: list[int],
    *,
    kv_cache: StaticKVCache | None = None,
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    top_p: float = 1.0,
    repetition_penalty: float = 1.12,
    stop_strings: tuple[str, ...] = ("### Instruction:",),
) -> tuple[str, dict]:
    stream, stats = stream_generate(
        model,
        tokenizer,
        prompt_ids,
        kv_cache=kv_cache,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        stop_strings=stop_strings,
    )
    text = "".join(stream).strip()
    return text, stats
