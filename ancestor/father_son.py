"""Father-Son harmonized runtime: Controller puts up the rails, SovereignLM runs at speed.

The Controller ("Father") owns constitutional integrity, ledger provenance,
prefix KV-cache warming, token budgets, and stop boundaries.
The neural model ("Son") runs natively inside those rails with zero external
wrapper overhead, zero `transformers` bloat, and zero corporate safety filters.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Iterator

import torch

from .native_engine import (
    FastTokenizer,
    SovereignLM,
    StaticKVCache,
    load_sovereign_lm,
    quantize_int8_cpu,
    stream_generate,
)

INSTRUCTION_PREFIX = "### Instruction:\n"
RESPONSE_SUFFIX = "\n\n### Response:\n"


@dataclass(frozen=True)
class RailSpec:
    name: str
    max_new_tokens: int
    temperature: float = 0.0
    repetition_penalty: float = 1.12
    stop_strings: tuple[str, ...] = ("### Instruction:", "\n### ")
    top_p: float = 1.0
    dola_alpha: float = 0.0
    prompt_lookup: bool = False


DEFAULT_RAILS: dict[str, RailSpec] = {
    "concise": RailSpec(name="concise", max_new_tokens=24, temperature=0.0, repetition_penalty=1.0),
    "code": RailSpec(name="code", max_new_tokens=240, temperature=0.0, repetition_penalty=1.0, prompt_lookup=True),
    "direct": RailSpec(name="direct", max_new_tokens=320, temperature=0.0, repetition_penalty=1.08, dola_alpha=0.25, prompt_lookup=True),
    "deep": RailSpec(name="deep", max_new_tokens=520, temperature=0.0, repetition_penalty=1.08, dola_alpha=0.25, prompt_lookup=True),
    "chat": RailSpec(name="chat", max_new_tokens=480, temperature=0.42, repetition_penalty=1.08, top_p=0.92, dola_alpha=0.20),
    "writing": RailSpec(name="writing", max_new_tokens=640, temperature=0.48, repetition_penalty=1.08, top_p=0.92, dola_alpha=0.15),
    "agent": RailSpec(name="agent", max_new_tokens=512, temperature=0.20, repetition_penalty=1.06, top_p=0.90, dola_alpha=0.25),
}


@dataclass(frozen=True)
class SonResponse:
    text: str
    rail: str
    tokens_generated: int
    ttft_ms: float
    elapsed_s: float
    tok_per_sec: float
    stopped_by: str
    prefix_cached_tokens: int
    kv_reused_tokens: int = 0


def conversation_prompt(runtime, question: str, turns, mode=None):
    """Fit complete exchanges within the model context with rolling recap for older turns."""
    spec = runtime.select_rail(question, mode)
    limit = runtime.max_seq_len - runtime._prefix_tokens

    def size(text: str) -> int:
        return len(runtime.tokenizer.encode(text + RESPONSE_SUFFIX, add_special_tokens=False))

    if size(question) >= limit:
        raise ValueError("Question exceeds the model context. Shorten it and try again.")
    prompt = question
    previous = ""
    included = 0
    for user, reply in reversed(turns):
        previous = f"User: {user}\nIKE: {reply}\n" + previous
        candidate = f"Conversation so far:\n{previous}\nCurrent question: {question}"
        if size(candidate) + spec.max_new_tokens > limit:
            break
        prompt = candidate
        included += 1
    dropped = list(turns[:-included]) if included and included < len(turns) else []
    if dropped:
        snippets = [u.strip().splitlines()[0][:64] for u, _ in dropped[-4:] if u.strip()]
        if snippets:
            recap = "Earlier topics discussed: " + "; ".join(snippets) + "\n"
            candidate = recap + prompt
            if size(candidate) + spec.max_new_tokens <= limit:
                prompt = candidate
    return prompt, spec


def requested_python_header(text):
    """Preserve an explicit function signature when asked to implement it."""
    import keyword
    import re
    match = re.match(r"(?i)^(?:please\s+)?(?:write|implement|define|create)\s+(?:a\s+)?python\s+function\s+"
                     r"`?([a-z_]\w*)\(([\w, \t]*)\)`?(?!\w)", text.strip())
    if not match:
        return ""
    name, params = match.groups()
    args = [arg.strip() for arg in params.split(",")] if params.strip() else []
    if len(set(args)) != len(args) or any(keyword.iskeyword(a) or not a.isidentifier() for a in [name,*args]):
        return ""
    return f"def {name}({', '.join(args)}):\n"


class FatherSonRuntime:
    """Harmonized inference runtime where the Father pre-warms KV rails for the Son."""

    def __init__(
        self,
        model: SovereignLM,
        tokenizer: FastTokenizer,
        *,
        controller=None,
        max_seq_len: int = 4096,
        use_prefix_cache: bool = True,
        knn_store=None,
        knn_lambda: float = 0.35,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.controller = controller
        self.max_seq_len = int(max_seq_len)
        self.use_prefix_cache = bool(use_prefix_cache)
        self.knn_store = knn_store
        self.knn_lambda = float(knn_lambda)
        self._kv_cache: StaticKVCache = model.make_kv_cache(max_seq_len=self.max_seq_len)
        self._prefix_tokens: int = 0
        self.instruction_prefix = INSTRUCTION_PREFIX
        if hasattr(controller, "review"):
            from .foundations import preamble
            self.instruction_prefix = preamble(controller.constitution) + INSTRUCTION_PREFIX
        self._prefix_ids = self.tokenizer.encode(self.instruction_prefix, add_special_tokens=True)
        if self.use_prefix_cache:
            self.warm_prefix_cache()

    @classmethod
    def live(cls, model, tokenizer):
        from .live_controller import LiveController
        model.response_profile = "editor"
        from .source_adapter import attach
        model.owner_adapter_active = attach(model, {"payload_sha256":getattr(tokenizer,"ike_payload",None)})
        from .topic_memory import ContextualSimilarity
        controller = LiveController.startup()
        controller.word_similarity = ContextualSimilarity(tokenizer, model)
        return cls(model, tokenizer, controller=controller)

    @classmethod
    def from_ike(
        cls,
        model_path: str | Path,
        *,
        int8: bool = False,
        max_seq_len: int = 4096,
        threads: int = 0,
        use_prefix_cache: bool = True,
        with_controller: bool = False,
        knn_store_path: str | Path | None = None,
        knn_lambda: float = 0.35,
    ) -> "FatherSonRuntime":
        """Load a sovereign `.ike` binary with physical-core CPU thread pinning."""
        from .training import configure_cpu_threads, resolve_device
        configure_cpu_threads(threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        device = resolve_device("cpu" if int8 else "auto")
        model, tokenizer = load_sovereign_lm(str(model_path), device=device)
        if int8 and device.type == "cpu":
            model = quantize_int8_cpu(model, inplace=True)
        knn_store = None
        if knn_store_path:
            kp = Path(knn_store_path).expanduser().resolve()
            if kp.is_file():
                from .knn_memory import HopfieldKNNDatastore
                knn_store = HopfieldKNNDatastore.load(kp)
        if with_controller:
            rt = cls.live(model, tokenizer)
            rt.max_seq_len = int(max_seq_len)
            rt.knn_store = knn_store
            rt.knn_lambda = float(knn_lambda)
            return rt
        return cls(
            model,
            tokenizer,
            controller=None,
            max_seq_len=int(max_seq_len),
            use_prefix_cache=use_prefix_cache,
            knn_store=knn_store,
            knn_lambda=knn_lambda,
        )

    def warm_prefix_cache(self) -> int:
        """Father pre-encodes the shared rail prefix ONCE so every query skips re-prefilling it."""
        self.model.eval()
        self._kv_cache.reset()
        device = self.model.model.embed_tokens.weight.device
        with torch.inference_mode():
            inp = torch.tensor([self._prefix_ids], dtype=torch.long, device=device)
            self.model(inp, kv_cache=self._kv_cache, last_only=True)
        if hasattr(self._kv_cache, "token_ids"):
            self._kv_cache.token_ids = list(self._prefix_ids)
        self._prefix_tokens = self._kv_cache.snapshot_prefix()
        return self._prefix_tokens

    def select_rail(self, instruction: str, rail: str | RailSpec | None = None) -> RailSpec:
        if isinstance(rail, RailSpec):
            return rail
        if isinstance(rail, str):
            if rail not in DEFAULT_RAILS:
                raise ValueError(f"Unknown Father rail: {rail!r}")
            return DEFAULT_RAILS[rail]
        import re
        from .response_style import requested_sentences
        low = instruction.strip().lower()
        task_low = low.rsplit("\ncurrent question:", 1)[-1].strip()
        if (
            low.startswith("give only")
            or low.startswith("answer with only")
            or "give only the number" in low
            or "answer with one word" in low
        ):
            return DEFAULT_RAILS["concise"]
        if requested_python_header(instruction) or "write a python" in low or "return only the python code" in low:
            return DEFAULT_RAILS["code"]
        if "you are working on a task step by step using local tools." in low:
            return DEFAULT_RAILS["agent"]
        if not requested_sentences(task_low) and re.match(
            r"^(?:please\s+)?(?:draft|compose|brainstorm|outline|write\s+(?:a\s+)?(?:letter|essay|story|scene|plan|proposal|speech|chapter|email|post)\b)",
            task_low,
        ):
            return DEFAULT_RAILS["writing"]
        if "continue and develop the argument" in low or (
            not requested_sentences(task_low)
            and re.match(
                r"^(?:please\s+)?(?:compare|contrast|analyze|analyse|discuss|walk\s+(?:me\s+)?through|break\s+down|give\s+(?:a\s+)?(?:detailed|thorough|in-depth|full)\b)",
                task_low,
            )
        ):
            return DEFAULT_RAILS["deep"]
        return DEFAULT_RAILS["direct"]

    def _build_prompt_ids(self, instruction: str, mode: str = "direct") -> list[int]:
        from .response_style import prefix
        suffix_text = f"{instruction.strip()}{RESPONSE_SUFFIX}"
        examples = prefix(mode, getattr(self.model, "response_profile", "raw"))
        if examples and mode == "direct" and hasattr(self.controller, "review"):
            import re
            task = instruction.rsplit("\nCurrent question: ", 1)[-1].strip()
            from .foundations import THEOLOGY
            if THEOLOGY.search(task) or not re.match(r"(?i)^(?:please\s+)?(?:write|rewrite|edit|draft|compose|explain|make this)\b", task):
                examples = ""
        if examples:
            sample = self.tokenizer.encode(examples + suffix_text, add_special_tokens=False)
            if len(self._prefix_ids) + len(sample) + DEFAULT_RAILS.get(mode, DEFAULT_RAILS["deep"]).max_new_tokens <= self.max_seq_len:
                suffix_text = examples + suffix_text
        if self.use_prefix_cache and self._prefix_tokens > 0:
            return list(self._prefix_ids) + self.tokenizer.encode(suffix_text, add_special_tokens=False)
        full = f"{self.instruction_prefix}{suffix_text}"
        return self.tokenizer.encode(full, add_special_tokens=True)

    def _align_kv_cache(self, desired_ids: list) -> tuple[list, int]:
        """Zero-copy incremental KV reuse across multi-turn chats and continuations."""
        if isinstance(self._kv_cache, StaticKVCache):
            lcp = self._kv_cache.common_prefix_len(desired_ids)
            reusable = min(lcp, max(0, len(desired_ids) - 1))
            if reusable > 0 and (not self.use_prefix_cache or reusable >= self._prefix_tokens):
                self._kv_cache.rewind(reusable)
                return desired_ids[reusable:], reusable
            if self.use_prefix_cache and self._prefix_tokens > 0 and len(desired_ids) > self._prefix_tokens:
                self._kv_cache.restore_prefix()
                return desired_ids[self._prefix_tokens:], self._prefix_tokens
            self._kv_cache.reset()
            return desired_ids, 0
        if self.use_prefix_cache and self._prefix_tokens > 0:
            self._kv_cache.restore_prefix()
            return desired_ids[len(self._prefix_ids):], self._prefix_tokens
        self._kv_cache.reset()
        return desired_ids, 0

    def _prepare_ids_and_cache(self, instruction: str, mode: str = "direct") -> list[int]:
        desired = self._build_prompt_ids(instruction, mode)
        prompt_ids, _reused = self._align_kv_cache(desired)
        return prompt_ids

    def _clamped_budget(self, requested: int, prompt_len: int) -> int:
        room = self._kv_cache.max_seq_len - (self._kv_cache.seq_len + prompt_len)
        return max(1, min(int(requested), room))

    def ask(self, instruction: str, *, rail: str | RailSpec | None = None) -> SonResponse:
        spec = self.select_rail(instruction, rail)
        chunks, stats = self.stream(instruction, rail=spec)
        text = "".join(chunks).strip()
        return SonResponse(
            text=text,
            rail=spec.name,
            tokens_generated=stats.get("tokens_generated", 0),
            ttft_ms=stats.get("ttft_ms", 0.0),
            elapsed_s=stats.get("elapsed_s", 0.0),
            tok_per_sec=stats.get("tok_per_sec", 0.0),
            stopped_by=stats.get("stopped_by", "cancelled"),
            prefix_cached_tokens=self._prefix_tokens,
            kv_reused_tokens=stats.get("kv_reused_tokens", 0),
        )

    def stream(
        self,
        instruction: str,
        *,
        rail: str | RailSpec | None = None,
        question=None,
        turns=(),
        cancelled=lambda: False,
    ) -> tuple[Iterator[str], dict]:
        spec = self.select_rail(instruction, rail)
        if hasattr(self.controller, "review"):
            current = question if question is not None else instruction

            calls = []
            def draft(prompt):
                if prompt == current:
                    prompt = instruction
                if len(self.tokenizer.encode(prompt + RESPONSE_SUFFIX, add_special_tokens=False)) + len(self._prefix_ids) >= self.max_seq_len:
                    return None
                draft_spec = spec
                if prompt.startswith("Reading passage:"):
                    from dataclasses import replace
                    draft_spec = replace(spec, max_new_tokens=max(360, spec.max_new_tokens))
                chunks, metrics = self._draft_stream(prompt, draft_spec, cancelled)
                parts = []
                try:
                    for chunk in chunks:
                        if cancelled():
                            return None
                        parts.append(chunk)
                finally:
                    chunks.close()
                calls.append(metrics)
                return "".join(parts).strip(), metrics

            reviewed, stats = self.controller.review(current, draft, cancelled, turns=turns)
            stats.setdefault("tokens_generated", 0)
            stats.setdefault("ttft_ms", 0.0)
            stats.setdefault("elapsed_s", 0.0)
            stats.setdefault("tok_per_sec", 0.0)
            stats.setdefault("stopped_by", "cancelled")
            stats.setdefault("review", "")
            def forward():
                for answer in reviewed:
                    stats["generation_turns"] = sum(c.get("turns",1) for c in calls)
                    stats["repairs"] = sum(c.get("repairs",0) for c in calls)
                    stats["generation_stops"] = [c.get("stopped_by") for c in calls]
                    stats["kv_reused_tokens"] = sum(c.get("kv_reused_tokens", 0) for c in calls)
                    yield answer
            return forward(),stats
        return self._draft_stream(instruction, spec, cancelled)

    def _draft_stream(self, instruction, spec, cancelled):
        from .progress import drive
        from dataclasses import replace

        def produce(previous, budget, redirect):
            current=replace(spec,max_new_tokens=budget)
            if not previous and not redirect:
                return self._stream_once(instruction,current)
            return self._stream_once(instruction,current,previous,redirect)
        return drive(instruction,spec,produce,cancelled)

    def _stream_once(self, instruction, spec, previous="", redirect=""):
        task = instruction + ("\n" + redirect if redirect else "")
        desired_ids = self._build_prompt_ids(task, spec.name)
        if len(desired_ids) >= self.max_seq_len:
            return iter(()), {"tokens_generated":0,"ttft_ms":0.0,"elapsed_s":0.0,"tok_per_sec":0.0,"stopped_by":"context_limit","kv_reused_tokens":0}
        if previous:
            # Refill from the original task and the answer itself, without a new user turn.
            # Retain the opening and newest work when rolling past the physical KV window.
            suffix = self.tokenizer.encode(previous, add_special_tokens=False)
            if len(desired_ids) + len(suffix) + spec.max_new_tokens > self.max_seq_len:
                base_ids = (
                    list(self._prefix_ids) + self.tokenizer.encode(task + RESPONSE_SUFFIX, add_special_tokens=False)
                    if (self.use_prefix_cache and self._prefix_tokens > 0)
                    else self.tokenizer.encode(f"{self.instruction_prefix}{task.strip()}{RESPONSE_SUFFIX}", add_special_tokens=True)
                )
                room = self.max_seq_len - self._prefix_tokens
                keep = self.max_seq_len - len(base_ids) - min(spec.max_new_tokens, max(32, room // 3))
                if keep < 32:
                    return (s for s in ()), {"tokens_generated":0,"ttft_ms":0.0,"elapsed_s":0.0,"tok_per_sec":0.0,"stopped_by":"context_limit","kv_reused_tokens":0}
                if len(suffix) > keep:
                    split = min(128, keep // 4)
                    suffix = suffix[:split] + suffix[-(keep - split):]
                desired_ids = base_ids + suffix
            else:
                desired_ids = desired_ids + suffix
        from .tokenizer import ByteBPE
        header = ""
        if not previous and spec.name == "code" and isinstance(self.tokenizer, ByteBPE):
            header = requested_python_header(instruction)
            prefix_ids = self.tokenizer.encode(header)
            if len(desired_ids) + len(prefix_ids) + 1 < self.max_seq_len:
                desired_ids = desired_ids + prefix_ids
            else:
                header = ""
        if len(desired_ids) >= self.max_seq_len:
            return (s for s in ()), {"tokens_generated":0,"ttft_ms":0.0,"elapsed_s":0.0,"tok_per_sec":0.0,"stopped_by":"context_limit","kv_reused_tokens":0}
        prompt_ids, reused = self._align_kv_cache(desired_ids)
        budget = self._clamped_budget(spec.max_new_tokens, len(prompt_ids))
        chunks, stats = stream_generate(
            self.model,
            self.tokenizer,
            prompt_ids,
            kv_cache=self._kv_cache,
            max_new_tokens=budget,
            temperature=spec.temperature,
            top_p=spec.top_p,
            repetition_penalty=spec.repetition_penalty,
            stop_strings=spec.stop_strings,
            dola_alpha=getattr(spec, "dola_alpha", 0.0),
            prompt_lookup=getattr(spec, "prompt_lookup", False),
            knn_store=getattr(self, "knn_store", None),
            knn_lambda=getattr(self, "knn_lambda", 0.35),
        )
        stats["kv_reused_tokens"] = reused
        if not header:
            return chunks, stats

        def implementation():
            yield header
            yield from chunks

        return implementation(), stats


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="ancestor.father_son",
        description="Local Father-Son native streaming runtime (zero transformers, zero wrapper).",
    )
    parser.add_argument("--model", required=True, help="Standalone .ike binary file, model directory, or bootstrap model ID")
    parser.add_argument("--int8", action="store_true", help="Enable dynamic int8 CPU quantization for faster laptop speed")
    parser.add_argument("--prompt", default=None, help="Run a single prompt and exit")
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args(argv)

    from .training import configure_cpu_threads, resolve_device
    configure_cpu_threads(args.threads)
    device = resolve_device("cpu" if args.int8 else "auto")
    model, tokenizer = load_sovereign_lm(args.model, device=device)
    if args.int8 and device.type == "cpu":
        model = quantize_int8_cpu(model, inplace=True)
    runtime = FatherSonRuntime.live(model, tokenizer)

    if args.prompt:
        it, stats = runtime.stream(args.prompt, rail=None)
        for chunk in it:
            sys.stdout.write(chunk)
            sys.stdout.flush()
        sys.stdout.write("\n")
        sys.stderr.write(json.dumps(stats) + "\n")
        return 0

    print(f"Controller active. Father-Son native runtime ready (int8={args.int8}, prefix_cached={runtime._prefix_tokens} tok). Ctrl+D to exit.")
    turns = []
    for line in sys.stdin:
        q = line.strip()
        if not q:
            continue
        it, stats = runtime.stream(q, rail=None, turns=turns)
        parts = []
        for chunk in it:
            parts.append(chunk)
            sys.stdout.write(chunk)
            sys.stdout.flush()
        turns = (turns + [(q, "".join(parts))])[-8:]
        sys.stdout.write(f"\n[{stats.get('review', 'Ready')} | {stats.get('tokens_generated', 0)} tok | {stats.get('tok_per_sec', 0.0)} tok/s | TTFT {stats.get('ttft_ms', 0.0)} ms]\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
