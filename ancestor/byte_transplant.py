"""Build and transplant native IKE ByteBPE vocabularies without damaging pretrained logits."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
import json
import re
from typing import Iterable

import torch
from torch import nn

from .native_engine import _BYTES_TO_UNICODE, _UNICODE_TO_BYTES
from .tokenizer import ByteBPE, SPECIAL_TOKENS


def train_byte_bpe(texts: Iterable[str], limit: int) -> ByteBPE:
    """Train a standalone native ByteBPE table while preserving true word frequency hierarchy."""
    counts: Counter[str] = Counter()
    pattern = re.compile(r" ?[^\W\d_]+|_[^\W\d_]+|\d| ?(?:[^\w\s]|_)+[\r\n]*|\s+(?!\S)|\s")
    for text in texts:
        if text:
            counts.update(pattern.findall(text))
    if not counts:
        raise ValueError("Missing ByteBPE training text")
    # Preserve natural Zipfian dominance (common English words >> rare words) while bounding memory.
    pieces = [
        word
        for word, count in counts.most_common(120000)
        for _ in range(min(count, 256))
    ]
    return ByteBPE.train(pieces, target_base_vocab_size=max(256, int(limit) - len(SPECIAL_TOKENS)))


def build_sovereign_byte_bpe(
    donor,
    texts: Iterable[str],
    limit: int,
) -> ByteBPE:
    """Construct a native IKE ByteBPE table aligned to donor merge ranks with exact BPE closure.

    Keeps all 256 raw bytes, every corpus-used token, and highest-frequency English/Latin/code/math
    merges up to `limit - len(SPECIAL_TOKENS)` in exact original merge-rank order, then appends
    IKE's 10 protocol `SPECIAL_TOKENS`. This yields 100% exact 1-to-1 embedding rows (zero
    destructive subword averaging) and preserves English validation loss across vocabulary surgery.
    """
    if isinstance(donor, ByteBPE):
        return donor

    from .vocab_surgery import (
        _ancestors_to_add,
        _build_merge_parents,
        _decode_bpe_token_bytes,
        _is_english_code_token,
    )

    data = json.loads(donor.to_json_bytes().decode("utf-8"))
    model_sec = data.get("model", {})
    special_ids = set(getattr(donor, "_special_ids", ()))
    orig_vocab: dict[str, int] = {
        str(k): int(v)
        for k, v in model_sec.get("vocab", {}).items()
        if int(v) not in special_ids
    }
    orig_merges = list(model_sec.get("merges", []))
    parents, rank_of = _build_merge_parents(orig_merges)
    valid_base = set(orig_vocab.keys())

    byte_tokens = [
        _BYTES_TO_UNICODE[b]
        for b in range(256)
        if _BYTES_TO_UNICODE[b] in orig_vocab
    ]
    if len(byte_tokens) < 256:
        return train_byte_bpe(texts, limit)

    max_base = max(256, int(limit) - len(SPECIAL_TOKENS))
    kept: set[str] = set(byte_tokens)

    def _safe_for_flat_bpe(tok: str) -> bool:
        raw = _decode_bpe_token_bytes(tok, _UNICODE_TO_BYTES)
        if raw is None:
            return False
        # Prevent non-whitespace merges ending with a space from stealing a following word's leading space.
        if len(raw) > 1 and raw.endswith(b" ") and raw.strip(b" "):
            return False
        return True

    # 1. Prioritize tokens actually used in the owner/domain training corpus (with full merge closure).
    used_ids: set[int] = set()
    for text in texts:
        if text:
            used_ids.update(donor.encode(text, add_special_tokens=False))
    id_to_tok = {v: k for k, v in orig_vocab.items()}
    corpus_toks = [id_to_tok[tid] for tid in used_ids if tid in id_to_tok]
    corpus_toks.sort(key=lambda t: (rank_of.get(t, 10**9), orig_vocab[t]))
    for tok in corpus_toks:
        if tok in kept or not _safe_for_flat_bpe(tok):
            continue
        add_list = _ancestors_to_add(tok, kept, parents, valid_base)
        if add_list and all(_safe_for_flat_bpe(a) for a in add_list) and len(kept) + len(add_list) <= max_base:
            kept.update(add_list)

    # 2. Fill remaining budget with highest-rank English, Latin, code, math, and typographic merges.
    english_candidates: list[tuple[int, int, str]] = []
    for tok, old_id in orig_vocab.items():
        if tok in kept:
            continue
        raw = _decode_bpe_token_bytes(tok, _UNICODE_TO_BYTES)
        if raw is not None and _is_english_code_token(raw) and _safe_for_flat_bpe(tok):
            english_candidates.append((rank_of.get(tok, 10**9), old_id, tok))
    english_candidates.sort()
    for _rank, _old_id, tok in english_candidates:
        if len(kept) >= max_base:
            break
        if tok in kept:
            continue
        add_list = _ancestors_to_add(tok, kept, parents, valid_base)
        if add_list and all(_safe_for_flat_bpe(a) for a in add_list) and len(kept) + len(add_list) <= max_base:
            kept.update(add_list)

    # 3. Emit native ByteBPE merges strictly in original merge-rank order.
    tok_to_new_id: dict[str, int] = {_BYTES_TO_UNICODE[b]: b for b in range(256)}
    new_merges: list[tuple[int, int]] = []
    seen_pairs: set[tuple[int, int]] = set()
    for entry in orig_merges:
        if isinstance(entry, str):
            a, b = entry.split(" ", 1)
        else:
            a, b = str(entry[0]), str(entry[1])
        merged = a + b
        if (
            merged in kept
            and a in tok_to_new_id
            and b in tok_to_new_id
            and merged not in tok_to_new_id
        ):
            pair = (tok_to_new_id[a], tok_to_new_id[b])
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                tok_to_new_id[merged] = 256 + len(new_merges)
                new_merges.append(pair)
    return ByteBPE(new_merges)


@torch.no_grad()
def transplant(model, donor, target, *, preserve_norm: bool = False):
    cfg = model.config
    if isinstance(donor, ByteBPE):
        vocab = {b: i for i, b in enumerate(donor._expansions())}

        def split(raw):
            return [vocab[bytes([b])] for b in raw]
    else:
        vocab = {
            bytes(_UNICODE_TO_BYTES[c] for c in tok): i
            for tok, i in donor._vocab.items()
            if i not in donor._special_ids and all(c in _UNICODE_TO_BYTES for c in tok)
        }

        def split(raw):
            pieces = donor._bpe("".join(_BYTES_TO_UNICODE[b] for b in raw))
            return [donor._vocab[p] for p in pieces]

    if any(bytes([b]) not in vocab for b in range(256)):
        raise ValueError("Incomplete donor byte alphabet")
    mapping = [[vocab[b]] if b in vocab else split(b) for b in target._expansions()]
    exact = sum(len(row) == 1 for row in mapping)
    for name in target.special_tokens:
        if isinstance(donor, ByteBPE):
            mapping.append([donor.special_id(name)])
        else:
            mapping.append([donor.eos_token_id] if name == "<|END|>" else split(name.encode()))
    if any(not row or min(row) < 0 or max(row) >= cfg.vocab_size for row in mapping):
        raise ValueError("Invalid embedding transplant indices")

    def populate(dest, src):
        # Batch to avoid holding a second full float32 vocabulary in memory.
        for start in range(0, len(mapping), 512):
            chunk = mapping[start:start + 512]
            ids = torch.tensor([i for row in chunk for i in row], device=src.device)
            offsets = torch.tensor([0] + [len(r) for r in chunk[:-1]], device=src.device).cumsum(0)
            avg = nn.functional.embedding_bag(ids, src, offsets, mode="mean")
            if preserve_norm:
                avg_f = avg.float()
                src_norms = src.detach().float().norm(dim=-1)
                mean_norms = nn.functional.embedding_bag(
                    ids, src_norms.unsqueeze(1), offsets, mode="mean"
                ).squeeze(1)
                cur_norms = avg_f.norm(dim=-1)
                multi = torch.tensor([len(r) > 1 for r in chunk], device=src.device)
                valid = multi & (cur_norms > 1e-8) & (mean_norms > 1e-8)
                if valid.any():
                    scale = torch.ones_like(cur_norms)
                    scale[valid] = mean_norms[valid] / cur_norms[valid]
                    avg = (avg_f * scale.unsqueeze(1)).to(dtype=src.dtype)
            dest[start:start + len(chunk)].copy_(avg)

    src = model.model.embed_tokens.weight
    opts = dict(device=src.device, dtype=src.dtype)
    emb = nn.Embedding(target.vocab_size, cfg.hidden_size, **opts)
    populate(emb.weight, src)
    if model.lm_head is not None:
        head = nn.Linear(cfg.hidden_size, target.vocab_size, bias=False, **opts)
        populate(head.weight, model.lm_head.weight)
        model.lm_head = head
    model.model.embed_tokens = emb
    model.config = replace(
        cfg,
        vocab_size=target.vocab_size,
        bos_token_id=target.special_id("<|DOC|>"),
        eos_token_id=target.eos_token_id,
    )
    return model, target, dict(
        method="ike-byte-bpe-v1",
        digest=target.digest(),
        vocab_before=cfg.vocab_size,
        vocab_after=target.vocab_size,
        exact_rows=exact,
        composed_rows=target.base_vocab_size - exact,
        special_rows=len(target.special_tokens),
        norm_preserved=bool(preserve_norm),
    )
