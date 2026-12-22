"""Token-level kNN-LM & Modern Hopfield Associative Memory Datastore for IKE (CPU-only).

Heterodox non-parametric brain expansion: instead of retraining neural weights on GPUs to
memorize new books, lore, code, or domain knowledge, run forward passes ONLY over your
documents to capture `(final_hidden_state -> next_token_id)` memories and save them into a
compact binary datastore (`~/.ike/knn_memory.iknn`).

During generation, Modern Hopfield attention (`softmax(beta * cosine_sim)`) retrieves matching
memories in milliseconds on CPU and blends them directly into the next-token distribution:
    P_final = (1 - lambda_eff) * P_neural + lambda_eff * P_hopfield_knn

Properties:
- Zero gradient training, zero GPU required, works on a 4c/8t CPU.
- O(1) Hebbian / Hopfield memory insertion: add or edit memories directly without touching weights.
- Confidence-gated blending: when no memory matches closely (`max_sim <= min_sim`), `lambda_eff = 0`
  so general fluency is never disturbed.

CLI:
    python -m ancestor.knn_memory index --ike ike-sovereign.ike --files docs/ --out ~/.ike/knn_memory.iknn
    python -m ancestor.knn_memory stats --store ~/.ike/knn_memory.iknn
"""
from __future__ import annotations

import argparse
from array import array
import json
import math
from pathlib import Path
import struct
import time
from typing import Any, Iterable

try:
    import numpy as _np  # type: ignore
except ImportError:
    _np = None

KNN_MAGIC = b"IKNN\x00V01"


def _l2_normalize(vec: list[float] | array) -> list[float]:
    norm_sq = 0.0
    for x in vec:
        norm_sq += x * x
    if norm_sq <= 1e-18:
        return [0.0] * len(vec)
    inv = 1.0 / math.sqrt(norm_sq)
    return [float(x) * inv for x in vec]


class HopfieldKNNDatastore:
    """In-RAM / binary-persisted Modern Hopfield & token-level kNN-LM memory bank.

    Stores L2-normalized hidden-state keys `(N, dim)` mapped to `next_token_id` + optional
    importance weights & source labels. Queries execute via exact cosine similarity +
    Hopfield inverse-temperature softmax (`beta`).
    """

    def __init__(self, dim: int, *, default_beta: float = 14.0, default_min_sim: float = 0.45):
        if int(dim) <= 0:
            raise ValueError(f"Datastore dimension must be positive, got {dim}")
        self.dim = int(dim)
        self.default_beta = float(default_beta)
        self.default_min_sim = float(default_min_sim)
        self._keys: list[list[float]] = []
        self._token_ids: list[int] = []
        self._weights: list[float] = []
        self._sources: list[str] = []
        self._np_keys: Any = None  # lazily materialized float32 matrix (N, dim)

    def __len__(self) -> int:
        return len(self._token_ids)

    def add_memory(
        self,
        key_vec: list[float] | array,
        next_token_id: int,
        *,
        weight: float = 1.0,
        source: str = "",
    ) -> int:
        """Insert a single `(hidden_state -> next_token_id)` memory in O(1) (Hebbian write)."""
        if len(key_vec) != self.dim:
            raise ValueError(f"Expected key vector dim={self.dim}, got {len(key_vec)}")
        self._keys.append(_l2_normalize(key_vec))
        self._token_ids.append(int(next_token_id))
        self._weights.append(max(0.01, float(weight)))
        self._sources.append(str(source or ""))
        self._np_keys = None
        return len(self._token_ids) - 1

    def add_batch(
        self,
        keys: Iterable[list[float] | array],
        token_ids: Iterable[int],
        *,
        weight: float = 1.0,
        source: str = "",
    ) -> int:
        added = 0
        for k, tid in zip(keys, token_ids):
            self.add_memory(k, tid, weight=weight, source=source)
            added += 1
        return added

    def remove_by_source(self, source: str) -> int:
        """Forget all memories tagged with a given source label."""
        keep = [i for i, s in enumerate(self._sources) if s != source]
        removed = len(self._token_ids) - len(keep)
        if removed:
            self._keys = [self._keys[i] for i in keep]
            self._token_ids = [self._token_ids[i] for i in keep]
            self._weights = [self._weights[i] for i in keep]
            self._sources = [self._sources[i] for i in keep]
            self._np_keys = None
        return removed

    def _ensure_np_matrix(self) -> Any:
        if _np is None or not self._keys:
            return None
        if self._np_keys is None:
            self._np_keys = _np.asarray(self._keys, dtype=_np.float32)
        return self._np_keys

    def query_distribution(
        self,
        query_vec: list[float] | array,
        *,
        top_k: int = 16,
        beta: float | None = None,
        min_sim: float | None = None,
    ) -> tuple[dict[int, float], float]:
        """Retrieve a Modern Hopfield next-token probability distribution + max cosine similarity.

        Returns `(token_prob_map, max_similarity)`. If no memory clears `min_sim`, returns `({}, max_sim)`.
        """
        if not self._keys or len(query_vec) != self.dim:
            return {}, 0.0

        q = _l2_normalize(query_vec)
        b = float(self.default_beta if beta is None else beta)
        ms = float(self.default_min_sim if min_sim is None else min_sim)
        k = max(1, min(int(top_k), len(self._keys)))

        np_mat = self._ensure_np_matrix()
        if np_mat is not None:
            q_np = _np.asarray(q, dtype=_np.float32)
            sims = np_mat @ q_np
            if len(sims) > k:
                part = _np.argpartition(sims, len(sims) - k)[-k:]
                top_idx = part[_np.argsort(sims[part])[::-1]].tolist()
            else:
                top_idx = _np.argsort(sims)[::-1].tolist()
            top_pairs = [(int(i), float(sims[i])) for i in top_idx]
        else:
            scored: list[tuple[float, int]] = []
            for idx, key in enumerate(self._keys):
                dot = 0.0
                for a, c in zip(q, key):
                    dot += a * c
                scored.append((dot, idx))
            scored.sort(key=lambda x: x[0], reverse=True)
            top_pairs = [(idx, sim) for sim, idx in scored[:k]]

        max_sim = top_pairs[0][1] if top_pairs else 0.0
        kept = [(idx, sim) for idx, sim in top_pairs if sim >= ms]
        if not kept:
            return {}, round(max_sim, 6)

        # Hopfield attention weights: softmax(beta * sim) * memory_weight
        m_logit = max(b * sim for _, sim in kept)
        raw_w: list[tuple[int, float]] = []
        total_w = 0.0
        for idx, sim in kept:
            w = math.exp((b * sim) - m_logit) * self._weights[idx]
            raw_w.append((self._token_ids[idx], w))
            total_w += w

        if total_w <= 1e-18:
            return {}, round(max_sim, 6)

        dist: dict[int, float] = {}
        for tid, w in raw_w:
            dist[tid] = dist.get(tid, 0.0) + (w / total_w)
        return dist, round(max_sim, 6)

    def effective_lambda(self, max_sim: float, *, lam: float = 0.35, min_sim: float | None = None) -> float:
        """Confidence-gated interpolation weight: 0 at/below min_sim, smoothly ramps to `lam` at 1.0."""
        ms = float(self.default_min_sim if min_sim is None else min_sim)
        if max_sim <= ms or lam <= 0.0:
            return 0.0
        span = max(1e-6, 1.0 - ms)
        conf = min(1.0, max(0.0, (max_sim - ms) / span))
        return float(lam) * conf

    def blend_probabilities(
        self,
        neural_probs: dict[int, float] | list[float],
        query_vec: list[float] | array,
        *,
        lam: float = 0.35,
        top_k: int = 16,
        beta: float | None = None,
        min_sim: float | None = None,
    ) -> tuple[dict[int, float], dict[str, Any]]:
        """Blend neural next-token probabilities with retrieved Hopfield-kNN probabilities."""
        knn_dist, max_sim = self.query_distribution(query_vec, top_k=top_k, beta=beta, min_sim=min_sim)
        lam_eff = self.effective_lambda(max_sim, lam=lam, min_sim=min_sim)

        if isinstance(neural_probs, list):
            base: dict[int, float] = {i: float(p) for i, p in enumerate(neural_probs) if p > 0.0}
        else:
            base = {int(i): float(p) for i, p in neural_probs.items() if p > 0.0}

        if not knn_dist or lam_eff <= 0.0:
            return base, {"hit": False, "max_sim": max_sim, "lambda_eff": 0.0}

        blended: dict[int, float] = {}
        keep_w = 1.0 - lam_eff
        for tid, p in base.items():
            blended[tid] = p * keep_w
        for tid, kp in knn_dist.items():
            blended[tid] = blended.get(tid, 0.0) + (kp * lam_eff)
        return blended, {"hit": True, "max_sim": max_sim, "lambda_eff": round(lam_eff, 4)}

    def blend_torch_logits(
        self,
        logits: Any,
        hidden_vec: Any,
        *,
        lam: float = 0.35,
        top_k: int = 16,
        beta: float | None = None,
        min_sim: float | None = None,
    ) -> tuple[Any, bool]:
        """In-place / returned PyTorch logit blending for `stream_generate` (lazy-imports torch)."""
        import torch
        import torch.nn.functional as F

        q_list = hidden_vec.detach().float().reshape(-1).cpu().tolist()
        knn_dist, max_sim = self.query_distribution(q_list, top_k=top_k, beta=beta, min_sim=min_sim)
        lam_eff = self.effective_lambda(max_sim, lam=lam, min_sim=min_sim)
        if not knn_dist or lam_eff <= 0.0:
            return logits, False

        orig_dtype = logits.dtype
        probs = F.softmax(logits.float(), dim=-1)
        probs = probs * (1.0 - lam_eff)
        vocab = probs.shape[-1]
        for tid, kp in knn_dist.items():
            if 0 <= tid < vocab:
                probs[..., tid] = probs[..., tid] + (lam_eff * kp)
        blended_logits = torch.log(probs.clamp_min(1e-12)).to(orig_dtype)
        return blended_logits, True

    def save(self, path: str | Path) -> dict[str, Any]:
        """Persist datastore to a compact `.iknn` binary file (JSON metadata + float16/float32 keys)."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        unique_sources = sorted(set(self._sources))
        src_to_id = {s: i for i, s in enumerate(unique_sources)}
        meta = {
            "dim": self.dim,
            "count": len(self._token_ids),
            "default_beta": self.default_beta,
            "default_min_sim": self.default_min_sim,
            "sources": unique_sources,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")

        flat_keys = array("f")
        for k in self._keys:
            flat_keys.extend(k)
        tok_arr = array("I", self._token_ids)
        w_arr = array("f", self._weights)
        src_arr = array("I", (src_to_id[s] for s in self._sources))

        with dest.open("wb") as fh:
            fh.write(KNN_MAGIC)
            fh.write(struct.pack("<Q", len(meta_bytes)))
            fh.write(meta_bytes)
            fh.write(flat_keys.tobytes())
            fh.write(tok_arr.tobytes())
            fh.write(w_arr.tobytes())
            fh.write(src_arr.tobytes())
            size = fh.tell()

        return {"path": str(dest), "count": len(self._token_ids), "dim": self.dim, "bytes": size}

    @classmethod
    def load(cls, path: str | Path) -> "HopfieldKNNDatastore":
        fpath = Path(path)
        with fpath.open("rb") as fh:
            if fh.read(len(KNN_MAGIC)) != KNN_MAGIC:
                raise ValueError(f"Not a valid .iknn datastore: {fpath}")
            (meta_len,) = struct.unpack("<Q", fh.read(8))
            meta = json.loads(fh.read(meta_len).decode("utf-8"))
            dim = int(meta["dim"])
            count = int(meta["count"])
            sources = list(meta.get("sources") or [""])

            flat_keys = array("f")
            flat_keys.frombytes(fh.read(count * dim * 4))
            tok_arr = array("I")
            tok_arr.frombytes(fh.read(count * 4))
            w_arr = array("f")
            w_arr.frombytes(fh.read(count * 4))
            src_arr = array("I")
            src_arr.frombytes(fh.read(count * 4))

        store = cls(
            dim,
            default_beta=float(meta.get("default_beta", 14.0)),
            default_min_sim=float(meta.get("default_min_sim", 0.45)),
        )
        store._keys = [list(flat_keys[i * dim : (i + 1) * dim]) for i in range(count)]
        store._token_ids = list(tok_arr)
        store._weights = list(w_arr)
        store._sources = [sources[sid] if 0 <= sid < len(sources) else "" for sid in src_arr]
        return store


def index_texts_with_ike(
    ike_path: str | Path,
    documents: list[tuple[str, str]],
    out_store: str | Path,
    *,
    max_chunk_tokens: int = 512,
    stride: int = 256,
    max_entries: int = 25000,
    append_existing: bool = True,
) -> dict[str, Any]:
    """Forward-pass-only indexing of `(source_label, text)` documents into a `.iknn` datastore.

    Zero backpropagation, zero GPU required. Captures the final pre-`lm_head` hidden state
    for every token position paired with its exact next token ID.
    """
    import torch
    from .native_engine import load_ike_model

    model, tokenizer, _header = load_ike_model(ike_path, device="cpu", verify_sha256=True)
    model.eval()
    dim = int(model.config.hidden_size)
    out_p = Path(out_store)
    store = HopfieldKNNDatastore.load(out_p) if (append_existing and out_p.is_file()) else HopfieldKNNDatastore(dim)

    added = 0
    with torch.no_grad():
        for source_label, text in documents:
            ids = tokenizer.encode(text)
            if len(ids) < 2:
                continue
            pos = 0
            while pos < len(ids) - 1 and len(store) < max_entries:
                window = ids[pos : pos + max_chunk_tokens]
                if len(window) < 2:
                    break
                inp = torch.tensor([window[:-1]], dtype=torch.long)
                # Forward through backbone + final norm (exact pre-lm_head hidden states)
                cos, sin = model.rotary.get(0, inp.shape[1], device=inp.device, dtype=model.model.embed_tokens.weight.dtype)
                h = model.model.embed_tokens(inp)
                for idx, layer in enumerate(model.model.layers):
                    h = layer(h, cos, sin, layer_idx=idx)
                h = model.model.norm(h)[0].float().cpu()
                # Skip overlapping prefix tokens after first window
                start_offset = 0 if pos == 0 else max(0, len(window) - 1 - stride)
                for j in range(start_offset, len(window) - 1):
                    if len(store) >= max_entries:
                        break
                    store.add_memory(h[j].tolist(), int(window[j + 1]), source=source_label)
                    added += 1
                if pos + max_chunk_tokens >= len(ids):
                    break
                pos += max(1, stride)

    info = store.save(out_p)
    info["added"] = added
    return info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="IKE Token-Level kNN-LM / Modern Hopfield Memory Datastore.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_idx = sub.add_parser("index", help="Forward-pass-only index of text/markdown files into a .iknn datastore")
    p_idx.add_argument("--ike", required=True, help="Source .ike binary path")
    p_idx.add_argument("--files", nargs="+", required=True, help="Files or directories to index")
    p_idx.add_argument("--out", required=True, help="Output .iknn datastore path")
    p_idx.add_argument("--max-entries", type=int, default=25000, help="Maximum memory vectors stored")
    p_idx.add_argument("--fresh", action="store_true", help="Overwrite existing datastore instead of appending")

    p_st = sub.add_parser("stats", help="Inspect a .iknn datastore")
    p_st.add_argument("--store", required=True, help="Path to .iknn datastore")

    args = parser.parse_args(argv)
    if args.cmd == "index":
        docs: list[tuple[str, str]] = []
        for raw_p in args.files:
            p = Path(raw_p).expanduser().resolve()
            if p.is_file():
                docs.append((p.name, p.read_text(encoding="utf-8", errors="ignore")))
            elif p.is_dir():
                for child in sorted(p.rglob("*")):
                    if child.is_file() and child.suffix.lower() in (".txt", ".md", ".py", ".json"):
                        docs.append((child.name, child.read_text(encoding="utf-8", errors="ignore")))
        res = index_texts_with_ike(
            args.ike, docs, args.out, max_entries=args.max_entries, append_existing=not args.fresh
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "stats":
        st = HopfieldKNNDatastore.load(args.store)
        print(json.dumps({
            "path": str(args.store),
            "entries": len(st),
            "dim": st.dim,
            "sources": sorted(set(st._sources)),
        }, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
