"""English + code vocabulary pruning, BPE merge-tree closure, and token-ID re-indexing for IKE.

Replaces a large multilingual bootstrap vocabulary (e.g., 151,936 tokens) with a compact,
re-indexed IKE vocabulary (e.g., 48k-64k tokens) containing:
  1. All 256 byte-level fallback tokens (guaranteeing 100% lossless UTF-8 round-trip for any text).
  2. All tokens used in the owner corpus and calibration/replay records.
  3. High-rank English, Latin, code, math, and logic/typographic tokens with full BPE merge-tree closure.
  4. Native IKE special tokens (`<|ike_eos|>`, `<|ike_end|>`, `<|ike_bos|>`, `<|ike_turn|>`),
     mapping EOS/stop weights from the original model so generation termination stays intact.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from typing import Iterable, Sequence

import torch
import torch.nn as nn

from .native_engine import (
    SovereignConfig,
    SovereignLM,
    SovereignTokenizer,
    _build_bytes_to_unicode,
)

IKE_SPECIAL_TOKENS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("<|ike_eos|>", ("<|endoftext|>", "<|END|>", "<|eos|>")),
    ("<|ike_end|>", ("<|END|>", "_end|>", "_eos|>", "<|endoftext|>")),
    ("<|ike_bos|>", ("<|bos|>", "_bos|>", "<|endoftext|>")),
    ("<|ike_turn|>", ("_start|>", "_turn|>", "<|endoftext|>")),
)

_ALLOWED_EXTRA_CHARS = frozenset(
    "‘’“”—–…·¶§±×÷≤≥≠→←↔¬∧∨⊢⊬∴⊥°€£¢™©®•"
)


@dataclass(frozen=True)
class VocabSurgerySpec:
    target_vocab_size: int = 65536
    align_multiple: int = 64
    keep_non_english_corpus_tokens: bool = True


def _decode_bpe_token_bytes(token: str, u2b: dict[str, int]) -> bytes | None:
    out = bytearray()
    for ch in token:
        b = u2b.get(ch)
        if b is None:
            return None
        out.append(b)
    return bytes(out)


def _is_english_code_token(raw_bytes: bytes) -> bool:
    if len(raw_bytes) == 1:
        return True
    try:
        text = raw_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        return False
    for ch in text:
        cp = ord(ch)
        if cp in (0x09, 0x0A, 0x0D) or (0x20 <= cp <= 0x7E):
            continue
        if 0x00A0 <= cp <= 0x017F:
            continue
        if ch in _ALLOWED_EXTRA_CHARS:
            continue
        return False
    return True


def _extract_tokenizer_data(tokenizer: SovereignTokenizer) -> dict:
    return json.loads(tokenizer.to_json_bytes().decode("utf-8"))


def _build_merge_parents(merges: Sequence) -> tuple[dict[str, tuple[str, str]], dict[str, int]]:
    parents: dict[str, tuple[str, str]] = {}
    rank_of: dict[str, int] = {}
    for idx, entry in enumerate(merges):
        if isinstance(entry, str):
            a, b = entry.split(" ", 1)
        else:
            a, b = str(entry[0]), str(entry[1])
        merged = a + b
        if merged not in parents:
            parents[merged] = (a, b)
            rank_of[merged] = idx
    return parents, rank_of


def _ancestors_to_add(
    tok: str,
    kept: set[str],
    parents: dict[str, tuple[str, str]],
    valid_vocab: set[str],
) -> list[str]:
    """Return tok and all unkept BPE merge ancestors needed to make tok constructible."""
    needed: list[str] = []
    stack = [tok]
    local_seen: set[str] = set()
    while stack:
        cur = stack.pop()
        if cur in kept or cur in local_seen:
            continue
        if cur not in valid_vocab:
            return []
        local_seen.add(cur)
        needed.append(cur)
        pair = parents.get(cur)
        if pair is not None:
            a, b = pair
            if a not in valid_vocab or b not in valid_vocab:
                return []
            stack.append(a)
            stack.append(b)
    return needed


def prune_sovereign_vocab(
    model: SovereignLM,
    tokenizer: SovereignTokenizer,
    *,
    corpus_texts: Iterable[str] = (),
    spec: VocabSurgerySpec | None = None,
) -> tuple[SovereignLM, SovereignTokenizer, dict]:
    """Prune unused multilingual tokens, re-index token IDs into IKE's space, and slice model embeddings."""
    s = spec or VocabSurgerySpec()
    b2u, u2b = _build_bytes_to_unicode()
    data = _extract_tokenizer_data(tokenizer)
    model_sec = data.get("model", {})
    orig_vocab: dict[str, int] = {str(k): int(v) for k, v in model_sec.get("vocab", {}).items()}
    orig_merges = list(model_sec.get("merges", []))
    orig_added: dict[str, int] = {
        str(e["content"]): int(e["id"]) for e in data.get("added_tokens", [])
    }
    orig_vocab_size = int(model.config.vocab_size)
    if orig_vocab_size <= 256 + len(IKE_SPECIAL_TOKENS):
        return model, tokenizer, {
            "skipped": True,
            "reason": "vocab_already_minimal",
            "vocab_before": orig_vocab_size,
            "vocab_after": orig_vocab_size,
        }

    parents, rank_of = _build_merge_parents(orig_merges)
    valid_base_vocab = set(orig_vocab.keys())
    byte_tokens: list[str] = [b2u[b] for b in range(256) if b2u[b] in orig_vocab]

    num_specials = len(IKE_SPECIAL_TOKENS)
    requested_total = min(int(s.target_vocab_size), orig_vocab_size)
    max_bpe_tokens = max(len(byte_tokens), requested_total - num_specials)

    kept: set[str] = set(byte_tokens)

    corpus_kept_count = 0
    if s.keep_non_english_corpus_tokens:
        used_ids: set[int] = set()
        for text in corpus_texts:
            if text:
                used_ids.update(tokenizer.encode(text, add_special_tokens=False))
        id_to_base = {v: k for k, v in orig_vocab.items()}
        corpus_toks = [id_to_base[tid] for tid in used_ids if tid in id_to_base]
        corpus_toks.sort(key=lambda t: (rank_of.get(t, 10**9), orig_vocab[t]))
        for tok in corpus_toks:
            if tok in kept:
                continue
            add_list = _ancestors_to_add(tok, kept, parents, valid_base_vocab)
            if add_list and len(kept) + len(add_list) <= max_bpe_tokens:
                kept.update(add_list)
                corpus_kept_count += len(add_list)

    english_candidates: list[tuple[int, int, str]] = []
    for tok, old_id in orig_vocab.items():
        if tok in kept:
            continue
        raw = _decode_bpe_token_bytes(tok, u2b)
        if raw is not None and _is_english_code_token(raw):
            english_candidates.append((rank_of.get(tok, 10**9), old_id, tok))
    english_candidates.sort()

    for _rank, _old_id, tok in english_candidates:
        if len(kept) >= max_bpe_tokens:
            break
        if tok in kept:
            continue
        add_list = _ancestors_to_add(tok, kept, parents, valid_base_vocab)
        if add_list and len(kept) + len(add_list) <= max_bpe_tokens:
            kept.update(add_list)

    merged_kept = sorted(
        (t for t in kept if t not in set(byte_tokens)),
        key=lambda t: (rank_of.get(t, 10**9), t),
    )
    ordered_bpe = byte_tokens + merged_kept

    new_vocab: dict[str, int] = {}
    old_id_for_new_id: list[int] = []
    for new_id, tok in enumerate(ordered_bpe):
        new_vocab[tok] = new_id
        old_id_for_new_id.append(orig_vocab[tok])

    new_merges: list[str] = []
    for entry in orig_merges:
        if isinstance(entry, str):
            a, b = entry.split(" ", 1)
        else:
            a, b = str(entry[0]), str(entry[1])
        if a in new_vocab and b in new_vocab and (a + b) in new_vocab:
            new_merges.append(f"{a} {b}")

    fallback_eos_old = int(tokenizer.eos_token_id)
    if fallback_eos_old >= orig_vocab_size:
        fallback_eos_old = orig_vocab_size - 1
    new_added_tokens: list[dict] = []
    special_id_map: dict[str, int] = {}
    for ike_tok, old_aliases in IKE_SPECIAL_TOKENS:
        new_id = len(old_id_for_new_id)
        mapped_old = fallback_eos_old
        for alias in old_aliases:
            if alias in orig_added and orig_added[alias] < orig_vocab_size:
                mapped_old = orig_added[alias]
                break
            if alias in orig_vocab and orig_vocab[alias] < orig_vocab_size:
                mapped_old = orig_vocab[alias]
                break
            if not alias.startswith("<"):
                matched = next(
                    (
                        tid
                        for tok_str, tid in orig_added.items()
                        if tok_str.endswith(alias) and tid < orig_vocab_size
                    ),
                    None,
                )
                if matched is not None:
                    mapped_old = matched
                    break
        special_id_map[ike_tok] = new_id
        old_id_for_new_id.append(mapped_old)
        new_added_tokens.append({
            "id": new_id,
            "content": ike_tok,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        })

    new_vocab_size = len(old_id_for_new_id)
    pad_rows = 0

    new_tok_json = {
        "version": data.get("version", "1.0"),
        "normalizer": data.get("normalizer"),
        "pre_tokenizer": data.get("pre_tokenizer"),
        "added_tokens": new_added_tokens,
        "model": {
            "type": "BPE",
            "vocab": new_vocab,
            "merges": new_merges,
        },
    }
    ike_eos_id = special_id_map["<|ike_eos|>"]
    ike_end_id = special_id_map["<|ike_end|>"]
    ike_bos_id = special_id_map["<|ike_bos|>"]
    new_tokenizer = SovereignTokenizer(
        new_tok_json,
        eos_token_id=ike_eos_id,
        stop_token_ids=(ike_eos_id, ike_end_id),
    )

    with torch.no_grad():
        old_emb = model.model.embed_tokens.weight.detach()
        device = old_emb.device
        dtype = old_emb.dtype
        hidden = old_emb.shape[1]
        idx_tensor = torch.tensor(old_id_for_new_id, dtype=torch.long, device=device)

        new_emb = nn.Embedding(new_vocab_size, hidden, device=device, dtype=dtype)
        new_emb.weight.copy_(old_emb.index_select(0, idx_tensor))
        model.model.embed_tokens = new_emb

        if model.lm_head is not None:
            old_head = model.lm_head.weight.detach()
            new_head = nn.Linear(hidden, new_vocab_size, bias=False, device=device, dtype=dtype)
            new_head.weight.copy_(old_head.index_select(0, idx_tensor))
            model.lm_head = new_head

    cfg = model.config
    model.config = SovereignConfig(
        vocab_size=new_vocab_size,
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
        bos_token_id=ike_bos_id,
        eos_token_id=ike_eos_id,
        model_type=cfg.model_type,
        fused_projections=cfg.fused_projections,
    )

    params_removed = (orig_vocab_size - new_vocab_size) * cfg.hidden_size * (1 if cfg.tie_word_embeddings else 2)
    report = {
        "skipped": False,
        "vocab_before": orig_vocab_size,
        "vocab_after": new_vocab_size,
        "active_tokens": len(old_id_for_new_id),
        "pad_rows": pad_rows,
        "bpe_tokens_kept": len(ordered_bpe),
        "merges_before": len(orig_merges),
        "merges_after": len(new_merges),
        "corpus_tokens_protected": corpus_kept_count,
        "vocab_reduction_pct": round(100.0 * (orig_vocab_size - new_vocab_size) / max(1, orig_vocab_size), 2),
        "embedding_params_removed": int(params_removed),
        "special_tokens": special_id_map,
        "spec": asdict(s),
    }
    return model, new_tokenizer, report
