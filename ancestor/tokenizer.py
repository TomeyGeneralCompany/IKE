"""Deterministic, lossless byte-level BPE with reserved controller tokens.

Model training never imports third-party tokenizers. The ordinary text API encodes
literal controller-looking strings as bytes, not as privileged delimiters.
"""
from __future__ import annotations
from collections import Counter, defaultdict
import heapq
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

SPECIAL_TOKENS = (
    "<|AXIOM|>", "<|CONTEXT|>", "<|DERIVE|>", "<|END|>", "<|PAD|>",
    "<|DOC|>", "<|PARA|>", "<|EQUATION|>", "<|TERMS|>", "<|CONSEQUENCE|>",
)


@dataclass
class ByteBPE:
    merges: list[tuple[int, int]]
    special_tokens: tuple[str, ...] = SPECIAL_TOKENS
    _cache_len: int = field(default=-1, init=False, repr=False, compare=False)
    _merge_rank: dict[tuple[int, int], int] = field(default_factory=dict, init=False, repr=False, compare=False)
    _expanded_cache: list[bytes] = field(default_factory=list, init=False, repr=False, compare=False)
    _special_index: dict[str, int] = field(default_factory=dict, init=False, repr=False, compare=False)

    def _ensure_caches(self) -> None:
        if self._cache_len == len(self.merges) and self._expanded_cache:
            return
        expanded = [bytes([i]) for i in range(256)]
        ranks: dict[tuple[int, int], int] = {}
        for idx, (a, b) in enumerate(self.merges):
            if not (0 <= a < len(expanded) and 0 <= b < len(expanded)):
                raise ValueError("Invalid BPE merge table")
            new_id = 256 + idx
            if len(expanded[a]) + len(expanded[b]) > 65536 or (a,b) in ranks:
                raise ValueError("Oversized or duplicate ByteBPE merge")
            expanded.append(expanded[a] + expanded[b])
            if (a, b) not in ranks:
                ranks[(a, b)] = new_id
        base = 256 + len(self.merges)
        self._expanded_cache = expanded
        self._merge_rank = ranks
        self._special_index = {tok: base + i for i, tok in enumerate(self.special_tokens)}
        self._cache_len = len(self.merges)

    @property
    def base_vocab_size(self) -> int:
        return 256 + len(self.merges)

    @property
    def vocab_size(self) -> int:
        return self.base_vocab_size + len(self.special_tokens)

    def special_id(self, name: str) -> int:
        self._ensure_caches()
        try:
            return self._special_index[name]
        except KeyError as exc:
            raise ValueError(f"{name!r} is not in special_tokens") from exc

    @staticmethod
    def _replace(seq: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
        a, b = pair
        out: list[int] = []
        append = out.append
        i = 0
        n = len(seq)
        while i < n:
            if i + 1 < n and seq[i] == a and seq[i + 1] == b:
                append(new_id)
                i += 2
            else:
                append(seq[i])
                i += 1
        return out

    @classmethod
    def train(cls, texts: list[str], target_base_vocab_size: int = 8192,
              min_pair_frequency: int = 2) -> "ByteBPE":
        if target_base_vocab_size < 256:
            raise ValueError("Target vocabulary must include all 256 bytes")
        if min_pair_frequency < 1:
            raise ValueError("Minimum pair frequency must be positive")
        grouped: dict[bytes, int] = {}
        for text in texts:
            raw = text.encode("utf-8")
            if raw:
                grouped[raw] = grouped.get(raw, 0) + 1
        if not grouped or target_base_vocab_size <= 256:
            return cls([])

        # Exact incremental doubly-linked BPE training: mathematically identical
        # merge sequence and deterministic tie-breaking to full-rescan BPE,
        # while scaling cleanly to 4,096+ vocabularies in seconds.
        val: list[int] = []
        nxt: list[int] = []
        prv: list[int] = []
        wt: list[int] = []
        pair_counts: Counter[tuple[int, int]] = Counter()
        pair_positions: dict[tuple[int, int], set[int]] = defaultdict(set)

        for raw, w in grouped.items():
            base = len(val)
            n = len(raw)
            val.extend(raw)
            wt.extend([w] * n)
            for j in range(n):
                idx = base + j
                prv.append(idx - 1 if j > 0 else -1)
                nxt.append(idx + 1 if j + 1 < n else -1)
            for j in range(n - 1):
                idx = base + j
                pair = (val[idx], val[idx + 1])
                pair_counts[pair] += w
                pair_positions[pair].add(idx)

        heap: list[tuple[int, int, int]] = [
            (-cnt, p[0], p[1]) for p, cnt in pair_counts.items() if cnt >= min_pair_frequency
        ]
        heapq.heapify(heap)

        merges: list[tuple[int, int]] = []
        while 256 + len(merges) < target_base_vocab_size and heap:
            neg_cnt, a, b = heapq.heappop(heap)
            best_pair = (a, b)
            cur_cnt = pair_counts.get(best_pair, 0)
            if cur_cnt < min_pair_frequency or -neg_cnt != cur_cnt:
                continue

            new_id = 256 + len(merges)
            merges.append(best_pair)
            positions = sorted(pair_positions.pop(best_pair, ()))
            touched: set[tuple[int, int]] = set()

            for i in positions:
                if val[i] != a:
                    continue
                j = nxt[i]
                if j == -1 or val[j] != b:
                    continue
                w = wt[i]
                p_idx = prv[i]
                n_idx = nxt[j]

                if p_idx != -1:
                    old_left = (val[p_idx], a)
                    pair_counts[old_left] -= w
                    pair_positions[old_left].discard(p_idx)
                    touched.add(old_left)
                if n_idx != -1:
                    old_right = (b, val[n_idx])
                    pair_counts[old_right] -= w
                    pair_positions[old_right].discard(j)
                    touched.add(old_right)

                val[i] = new_id
                val[j] = -1
                nxt[i] = n_idx
                if n_idx != -1:
                    prv[n_idx] = i

                if p_idx != -1:
                    new_left = (val[p_idx], new_id)
                    pair_counts[new_left] += w
                    pair_positions[new_left].add(p_idx)
                    touched.add(new_left)
                if n_idx != -1:
                    new_right = (new_id, val[n_idx])
                    pair_counts[new_right] += w
                    pair_positions[new_right].add(i)
                    touched.add(new_right)

            pair_counts[best_pair] = 0
            touched.discard(best_pair)
            for p in touched:
                c = pair_counts.get(p, 0)
                if c >= min_pair_frequency:
                    heapq.heappush(heap, (-c, p[0], p[1]))

        return cls(merges)

    @property
    def pad_token_id(self):
        return self.special_id("<|PAD|>")

    @property
    def eos_token_id(self):
        return self.special_id("<|END|>")

    @property
    def stop_token_ids(self):
        return frozenset(range(self.base_vocab_size, self.vocab_size))

    def to_json_bytes(self):
        return json.dumps(self.as_dict(), separators=(",", ":")).encode()

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        # Only encode_structured may insert controller delimiters.
        seq = list(text.encode("utf-8"))
        n = len(seq)
        if n < 2 or not self.merges:
            return seq
        self._ensure_caches()
        ranks = self._merge_rank
        get_rank = ranks.get

        # Short sequences: compact inner loop avoids heap setup overhead.
        if n <= 512:
            while len(seq) >= 2:
                best_id = 1 << 60
                best_pair: tuple[int, int] | None = None
                prev = seq[0]
                for i in range(1, len(seq)):
                    cur = seq[i]
                    pair = (prev, cur)
                    r = get_rank(pair)
                    if r is not None and r < best_id:
                        best_id = r
                        best_pair = pair
                    prev = cur
                if best_pair is None:
                    break
                seq = self._replace(seq, best_pair, best_id)
            return seq

        # Long sequences (e.g., full books): O(N log N) doubly-linked min-heap keyed by
        # (merge_rank, position) — strictly identical to applying the lowest-rank merge
        # left-to-right at every step.
        val = seq
        prv = [i - 1 for i in range(n)]
        nxt = [i + 1 for i in range(n)]
        nxt[-1] = -1
        heap: list[tuple[int, int]] = []
        push = heapq.heappush
        pop = heapq.heappop
        for i in range(n - 1):
            r = get_rank((val[i], val[i + 1]))
            if r is not None:
                heap.append((r, i))
        heapq.heapify(heap)

        while heap:
            r, i = pop(heap)
            a = val[i]
            if a < 0:
                continue
            j = nxt[i]
            if j == -1:
                continue
            b = val[j]
            if b < 0 or get_rank((a, b)) != r:
                continue
            val[i] = r
            val[j] = -1
            n_idx = nxt[j]
            nxt[i] = n_idx
            if n_idx != -1:
                prv[n_idx] = i
            p_idx = prv[i]
            if p_idx != -1:
                pr = get_rank((val[p_idx], r))
                if pr is not None:
                    push(heap, (pr, p_idx))
            if n_idx != -1:
                nr = get_rank((r, val[n_idx]))
                if nr is not None:
                    push(heap, (nr, i))

        out: list[int] = []
        idx = 0
        while idx != -1:
            out.append(val[idx])
            idx = nxt[idx]
        return out

    def _expansions(self) -> list[bytes]:
        self._ensure_caches()
        return self._expanded_cache

    def token_bytes(self, ids: list[int], *, allow_special: bool = False) -> bytes:
        expanded = self._expansions()
        base = len(expanded)
        vocab = self.vocab_size
        parts: list[bytes] = []
        append = parts.append
        for token in ids:
            if 0 <= token < base:
                append(expanded[token])
            elif allow_special and base <= token < vocab:
                append(self.special_tokens[token - base].encode("utf-8"))
            else:
                raise ValueError(f"Invalid or privileged token in ordinary decode: {token}")
        return b"".join(parts)

    def decode(self, ids: list[int], *, allow_special: bool = False, errors: str = "strict",
               skip_special_tokens: bool = False) -> str:
        if skip_special_tokens:
            ids = [i for i in ids if i not in self.stop_token_ids]
            errors = "replace"  # streaming may end partway through a UTF-8 character
        return self.token_bytes(ids, allow_special=allow_special).decode("utf-8", errors=errors)

    def encode_structured(self, sections: list[tuple[str, str]]) -> list[int]:
        """Only controller code can request special tokens via explicit sections."""
        output: list[int] = []
        for name, text in sections:
            output.append(self.special_id(name))
            output.extend(self.encode(text))
        return output

    def as_dict(self) -> dict:
        return {"format": 1, "merges": [list(x) for x in self.merges],
                "special_tokens": list(self.special_tokens)}

    def digest(self) -> str:
        data = json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(data.encode("utf-8")).hexdigest()

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.as_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ByteBPE":
        return cls.from_json_bytes(Path(path).read_bytes())

    @classmethod
    def from_json_bytes(cls, data: bytes) -> "ByteBPE":
        raw = json.loads(data)
        if raw["format"] != 1:
            raise ValueError("Unsupported tokenizer format")
        if tuple(raw["special_tokens"]) != SPECIAL_TOKENS:
            raise ValueError("Special token assignments do not match protocol")
        instance = cls([tuple(pair) for pair in raw["merges"]])
        instance._expansions()
        return instance
