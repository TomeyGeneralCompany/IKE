"""Initialize IKE ByteBPE rows by byte identity or composition of donor pieces."""
from dataclasses import replace
import re
import torch
from torch import nn
from .tokenizer import ByteBPE, SPECIAL_TOKENS
from .native_engine import _BYTES_TO_UNICODE


def train_byte_bpe(texts, limit):
    # Keep words, indentation, individual digits and operators reusable across contexts.
    # Cap per-piece frequency so long books cannot exhaust the BPE training heap.
    from collections import Counter
    counts = Counter()
    for text in texts:
        counts.update(re.findall(r"[^\w\r\n]?[^\W\d_]+|_[^\W\d_]+|\d| ?(?:[^\w\s]|_)+[\r\n]*|\s+(?!\S)|\s", text))
    if not counts:
        raise ValueError("Missing ByteBPE training text")
    pieces = [word for word, count in counts.most_common(100000)
              for _ in range(min(count, 16))]
    return ByteBPE.train(pieces, target_base_vocab_size=limit-len(SPECIAL_TOKENS))


@torch.no_grad()
def transplant(model, donor, target, *, preserve_norm: bool = False):
    cfg = model.config
    if isinstance(donor, ByteBPE):
        vocab = {b:i for i,b in enumerate(donor._expansions())}
        def split(raw):
            return [vocab[bytes([b])] for b in raw]
    else:
        from .native_engine import _UNICODE_TO_BYTES
        vocab = {bytes(_UNICODE_TO_BYTES[c] for c in tok): i
                 for tok,i in donor._vocab.items()
                 if i not in donor._special_ids and all(c in _UNICODE_TO_BYTES for c in tok)}
        def split(raw):
            pieces = donor._bpe("".join(_BYTES_TO_UNICODE[b] for b in raw))
            return [donor._vocab[p] for p in pieces]
    if any(bytes([b]) not in vocab for b in range(256)):
        raise ValueError("Incomplete donor byte alphabet")
    mapping = [[vocab[b]] if b in vocab else split(b) for b in target._expansions()]
    exact = sum(len(row)==1 for row in mapping)
    for name in target.special_tokens:
        if isinstance(donor, ByteBPE):
            mapping.append([donor.special_id(name)])
        else:
            mapping.append([donor.eos_token_id] if name == "<|END|>" else split(name.encode()))
    if any(not row or min(row)<0 or max(row)>=cfg.vocab_size for row in mapping):
        raise ValueError("Invalid embedding transplant indices")

    def populate(dest, src):
        # Batch to avoid holding a second full float32 vocabulary in memory.
        for start in range(0, len(mapping), 512):
            chunk = mapping[start:start+512]
            ids = torch.tensor([i for row in chunk for i in row], device=src.device)
            offsets = torch.tensor([0]+[len(r) for r in chunk[:-1]], device=src.device).cumsum(0)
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
            dest[start:start+len(chunk)].copy_(avg)

    src = model.model.embed_tokens.weight
    opts = dict(device=src.device, dtype=src.dtype)
    emb = nn.Embedding(target.vocab_size, cfg.hidden_size, **opts)
    populate(emb.weight, src)
    if model.lm_head is not None:
        head = nn.Linear(cfg.hidden_size, target.vocab_size, bias=False, **opts)
        populate(head.weight, model.lm_head.weight)
        model.lm_head = head
    model.model.embed_tokens = emb
    model.config = replace(cfg, vocab_size=target.vocab_size,
                           bos_token_id=target.special_id("<|DOC|>"), eos_token_id=target.eos_token_id)
    return model, target, dict(method="ike-byte-bpe-v1", digest=target.digest(),
                               vocab_before=cfg.vocab_size, vocab_after=target.vocab_size,
                               exact_rows=exact, composed_rows=target.base_vocab_size-exact,
                               special_rows=len(target.special_tokens),
                               norm_preserved=bool(preserve_norm))
