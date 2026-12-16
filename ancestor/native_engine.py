"""Proprietary zero-transformers neural runtime for Tomey General Company, LLC.

Implements a lean, cache-friendly Grouped-Query Attention + per-head RMSNorm +
RoPE + SwiGLU causal language model in pure PyTorch with:
- Direct safetensors weight loading (zero HuggingFace `transformers` code).
- Pre-allocated StaticKVCache (zero per-token tensor reallocations).
- Prefix KV-cache snapshot/restore so the Father controller pre-fills shared
  rails once and skips prefix recomputation on subsequent turns.
- Optional dynamic int8 CPU quantization for fast local laptop inference.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
from typing import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

def _probe_sdpa_gqa() -> bool:
    try:
        q = torch.zeros((1, 2, 1, 4))
        k = torch.zeros((1, 1, 1, 4))
        F.scaled_dot_product_attention(q, k, k, enable_gqa=True)
        return True
    except TypeError:
        return False


_SDPA_SUPPORTS_GQA = _probe_sdpa_gqa()


@dataclass(frozen=True)
class SovereignConfig:
    vocab_size: int = 151936
    hidden_size: int = 1024
    intermediate_size: int = 3072
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    max_position_embeddings: int = 32768
    tie_word_embeddings: bool = True
    attention_bias: bool = False
    bos_token_id: int = 151643
    eos_token_id: int = 151643
    model_type: str = "sovereign_gqa"

    @classmethod
    def from_dict(cls, data: dict) -> "SovereignConfig":
        hidden = int(data["hidden_size"])
        n_heads = int(data["num_attention_heads"])
        n_kv = int(data.get("num_key_value_heads", n_heads))
        head_dim = int(data.get("head_dim") or (hidden // n_heads))
        eos = data.get("eos_token_id", 151643)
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
            model_type=str(data.get("model_type", "sovereign_gqa")),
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
        return (xf * inv_rms).to(orig_dtype) * self.weight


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
        self._prefix_len = 0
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

    def snapshot_prefix(self) -> int:
        """Freeze the current cached prefix so future turns skip re-encoding it."""
        self._prefix_len = self.seq_len
        self._prefix_k = [buf[:, :, :self._prefix_len, :].clone() for buf in self.k]
        self._prefix_v = [buf[:, :, :self._prefix_len, :].clone() for buf in self.v]
        return self._prefix_len

    def restore_prefix(self) -> int:
        """Restore the frozen prefix snapshot in-place in O(prefix) memory copy."""
        if self._prefix_k is None or self._prefix_v is None or self._prefix_len == 0:
            self.seq_len = 0
            return 0
        n = self._prefix_len
        for i in range(self.num_layers):
            self.k[i][:, :, :n, :].copy_(self._prefix_k[i])
            self.v[i][:, :, :n, :].copy_(self._prefix_v[i])
        self.seq_len = n
        return n


class GroupedQueryAttention(nn.Module):
    def __init__(self, cfg: SovereignConfig):
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads

        self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=cfg.attention_bias)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=cfg.attention_bias)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=cfg.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=cfg.attention_bias)
        self.q_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)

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
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim)

        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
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

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.num_heads * self.head_dim)
        return self.o_proj(out)


class SwiGLUMLP(nn.Module):
    def __init__(self, cfg: SovereignConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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
    """Zero-transformers causal language model with StaticKVCache & native LoRA compatibility."""

    def __init__(self, cfg: SovereignConfig):
        super().__init__()
        self.config = cfg
        self.model = SovereignBackbone(cfg)
        if cfg.tie_word_embeddings:
            self.lm_head: nn.Linear | None = None
        else:
            self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.rotary = RotaryCache(cfg.head_dim, theta=cfg.rope_theta)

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
            attn_mask = k_pos <= q_pos  # bool causal mask for cached-prefix prefill

        for idx, layer in enumerate(self.model.layers):
            x = layer(x, cos, sin, layer_idx=idx, kv_cache=kv_cache, attn_mask=attn_mask)

        if kv_cache is not None:
            kv_cache.advance(seq_len)

        if last_only:
            x = x[:, -1:, :]
        x = self.model.norm(x)
        logits = self._project_logits(x)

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


class FastTokenizer:
    """Direct Rust `tokenizers` BPE wrapper (zero `transformers.AutoTokenizer`)."""

    def __init__(self, tokenizer_json: str | Path, *, eos_token_id: int = 151643, stop_token_ids: tuple[int, ...] = ()):
        from tokenizers import Tokenizer

        self._path = Path(tokenizer_json)
        self._tok = Tokenizer.from_file(str(self._path))
        self.eos_token_id = int(eos_token_id)
        self.pad_token_id = int(eos_token_id)
        stops = {self.eos_token_id}
        for sid in stop_token_ids:
            stops.add(int(sid))
        vocab = None
        if not hasattr(self._tok, "token_to_id") and hasattr(self._tok, "get_vocab"):
            try:
                vocab = self._tok.get_vocab(True)
            except TypeError:
                vocab = self._tok.get_vocab()
        for tok_str in ("<|endoftext|>", "<|im_end|>"):
            tid = self._tok.token_to_id(tok_str) if hasattr(self._tok, "token_to_id") else (vocab.get(tok_str) if vocab else None)
            if tid is not None:
                stops.add(int(tid))
        self.stop_token_ids = frozenset(stops)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return list(self._tok.encode(text, add_special_tokens=add_special_tokens).ids)

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def save(self, out_dir: str | Path) -> Path:
        dest = Path(out_dir) / "tokenizer.json"
        dest.write_bytes(self._path.read_bytes())
        return dest


def resolve_model_dir(model_id_or_path: str | Path) -> Path:
    """Return local folder containing config.json, tokenizer.json, and safetensors weights."""
    candidate = Path(model_id_or_path)
    if candidate.is_dir() and (candidate / "config.json").is_file():
        return candidate

    from huggingface_hub import hf_hub_download

    repo_id = str(model_id_or_path)
    cfg_path = Path(hf_hub_download(repo_id=repo_id, filename="config.json"))
    hf_hub_download(repo_id=repo_id, filename="tokenizer.json")
    try:
        hf_hub_download(repo_id=repo_id, filename="tokenizer_config.json")
    except Exception:
        pass
    try:
        hf_hub_download(repo_id=repo_id, filename="model.safetensors")
    except Exception:
        idx_path = Path(hf_hub_download(repo_id=repo_id, filename="model.safetensors.index.json"))
        index = json.loads(idx_path.read_text(encoding="utf-8"))
        for shard in sorted(set(index.get("weight_map", {}).values())):
            hf_hub_download(repo_id=repo_id, filename=shard)
    return cfg_path.parent


def _load_safetensors_state(model_dir: Path) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    single = model_dir / "model.safetensors"
    if single.is_file():
        return load_file(str(single), device="cpu")
    idx_file = model_dir / "model.safetensors.index.json"
    if idx_file.is_file():
        index = json.loads(idx_file.read_text(encoding="utf-8"))
        state: dict[str, torch.Tensor] = {}
        for shard in sorted(set(index.get("weight_map", {}).values())):
            state.update(load_file(str(model_dir / shard), device="cpu"))
        return state
    raise FileNotFoundError(f"No model.safetensors found in {model_dir}")


def load_sovereign_lm(
    model_id_or_path: str | Path,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
) -> tuple[SovereignLM, FastTokenizer]:
    """Load config, safetensors weights, and fast Rust tokenizer directly with zero `transformers`."""
    dev = torch.device(device)
    model_dir = resolve_model_dir(model_id_or_path)
    cfg = SovereignConfig.from_json(model_dir / "config.json")
    if dtype is None:
        from .training import resolve_precision
        prec = resolve_precision("auto", dev)
        dtype = torch.bfloat16 if (prec == "bf16" and hasattr(torch, "bfloat16")) else torch.float32

    model = SovereignLM(cfg)
    raw_state = _load_safetensors_state(model_dir)
    if cfg.tie_word_embeddings and "lm_head.weight" in raw_state:
        raw_state.pop("lm_head.weight", None)
    missing, unexpected = model.load_state_dict(raw_state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"Weight layout mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")
    model.to(device=dev, dtype=dtype)

    tokenizer = FastTokenizer(model_dir / "tokenizer.json", eos_token_id=cfg.eos_token_id)
    return model, tokenizer


def save_sovereign_lm(model: SovereignLM, tokenizer: FastTokenizer, out_dir: str | Path) -> Path:
    """Persist standalone merged weights as safetensors + config.json + tokenizer.json."""
    from safetensors.torch import save_file

    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    model.config.to_json(dest / "config.json")
    tensors = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(tensors, str(dest / "model.safetensors"))
    tokenizer.save(dest)
    return dest


def quantize_int8_cpu(model: SovereignLM) -> SovereignLM:
    """Return a dynamic int8-quantized CPU copy of merged linear layers for fast local inference."""
    cpu_copy = SovereignLM(model.config)
    cpu_copy.load_state_dict({k: v.detach().cpu().float() for k, v in model.state_dict().items()})
    cpu_copy.eval()
    quant_fn = getattr(getattr(torch, "ao", None), "quantization", None)
    if quant_fn is None:
        quant_fn = torch.quantization
    return quant_fn.quantize_dynamic(cpu_copy, {nn.Linear}, dtype=torch.qint8)


def _sample_next_token(
    logits: torch.Tensor,
    generated: list[int],
    *,
    temperature: float = 0.0,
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
    return int(torch.multinomial(probs, num_samples=1).item())


def stream_generate(
    model: SovereignLM,
    tokenizer: FastTokenizer,
    prompt_ids: list[int],
    *,
    kv_cache: StaticKVCache | None = None,
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    repetition_penalty: float = 1.12,
    stop_strings: tuple[str, ...] = ("### Instruction:",),
) -> tuple[Iterator[str], dict]:
    """Native zero-allocation token streaming with exact TTFT and tok/s telemetry."""
    device = model.model.embed_tokens.weight.device
    stats = {
        "tokens_generated": 0,
        "ttft_ms": 0.0,
        "elapsed_s": 0.0,
        "tok_per_sec": 0.0,
        "stopped_by": "max_tokens",
    }

    def _iter() -> Iterator[str]:
        nonlocal kv_cache
        model.eval()
        if kv_cache is None:
            kv_cache = model.make_kv_cache(max_seq_len=max(512, len(prompt_ids) + max_new_tokens + 64))
        t0 = time.perf_counter()
        generated: list[int] = []
        decoded_so_far = ""
        with torch.inference_mode():
            inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
            logits, _ = model(inp, kv_cache=kv_cache, last_only=True)
            for step_i in range(max_new_tokens):
                next_id = _sample_next_token(
                    logits,
                    generated,
                    temperature=temperature,
                    repetition_penalty=repetition_penalty,
                )
                if step_i == 0:
                    stats["ttft_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                if next_id in tokenizer.stop_token_ids:
                    stats["stopped_by"] = "eos"
                    break
                generated.append(next_id)
                full_text = tokenizer.decode(generated, skip_special_tokens=True)
                hit_stop = False
                for s in stop_strings:
                    if s and s in full_text:
                        clean = full_text.split(s, 1)[0]
                        delta = clean[len(decoded_so_far):]
                        if delta:
                            yield delta
                        decoded_so_far = clean
                        stats["stopped_by"] = f"stop:{s}"
                        hit_stop = True
                        break
                if hit_stop:
                    break
                delta = full_text[len(decoded_so_far):]
                decoded_so_far = full_text
                if delta:
                    yield delta
                if step_i + 1 < max_new_tokens:
                    step_inp = torch.tensor([[next_id]], dtype=torch.long, device=device)
                    logits, _ = model(step_inp, kv_cache=kv_cache, last_only=True)
        elapsed = max(1e-6, time.perf_counter() - t0)
        stats["tokens_generated"] = len(generated)
        stats["elapsed_s"] = round(elapsed, 4)
        stats["tok_per_sec"] = round(len(generated) / elapsed, 2)

    return _iter(), stats


def generate_text(
    model: SovereignLM,
    tokenizer: FastTokenizer,
    prompt_ids: list[int],
    *,
    kv_cache: StaticKVCache | None = None,
    max_new_tokens: int = 128,
    temperature: float = 0.0,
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
        repetition_penalty=repetition_penalty,
        stop_strings=stop_strings,
    )
    text = "".join(stream).strip()
    return text, stats
