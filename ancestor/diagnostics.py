"""Direct neural weight diagnostics: no retrieval, no lookup, no templates.

Examines what the neural weights themselves produce on both direct questions
and continuous passage prompts matching the owner's training format.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import torch

from .checkpoints import _hash
from .governance import Constitution
from .model import AncestorModel, ModelConfig
from .tokenizer import ByteBPE
from .training import configure_cpu_threads, resolve_device

DEFAULT_CONTINUATION_PROMPT = "Continue the author's own passage, retaining its terminology and reasoning."

QUESTIONS = (
    ("conversation", "Hello. How are you today?", None),
    ("conversation", "What can you help me with?", None),
    ("vocabulary", "Define the word hierarchy.", None),
    ("reading", "A farmer sells wheat and buys tools. What did the farmer purchase?", "tools"),
    ("metaphysics", "Explain what it means for identity to be relational.", None),
    ("theology", "What is the difference between the Creator and a creature?", None),
    ("economics", "Why does specialization increase dependence on other producers?", None),
    ("mathematics", "Give only the number: 7 plus 5 equals", "12"),
    ("changed_premise", "Give only the number: 7 plus 6 equals", "13"),
    ("axioms", "State the three governing imperatives.", None),
)

CONTINUATION_PROBES = (
    (
        "continuation_theology",
        "The Creator stands distinct from every finite creature, and all created order depends upon His sovereign law.",
    ),
    (
        "continuation_economics",
        "When central authorities manipulate credit and restrict voluntary production, capital misallocation follows inevitably.",
    ),
    (
        "continuation_metaphysics",
        "Identity is not an isolated point suspended in emptiness, for every finite being exists in ordered relation.",
    ),
    (
        "continuation_law",
        "Where civil magistrates disarm lawful households while failing to punish violent offenders, disorder spreads.",
    ),
)


def _decode_with_repetition_guard(
    model: AncestorModel,
    ids: list[int],
    *,
    dev: torch.device,
    end_id: int,
    base_vocab: int,
    max_tokens: int = 160,
    repetition_penalty: float = 1.18,
    penalty_window: int = 48,
) -> list[int]:
    max_gen = min(max_tokens, model.cfg.context_length - len(ids))
    if max_gen <= 0:
        return []
    generated: list[int] = []
    logits, past_kv = model.forward_with_cache(
        torch.tensor([ids], dtype=torch.long, device=dev),
        past_kv=None,
        last_only=True,
    )
    for step in range(max_gen):
        scores = logits[0, -1].clone().float()
        end_score = scores[end_id].clone()
        scores[base_vocab:] = -torch.inf
        scores[end_id] = end_score
        if repetition_penalty > 1.0 and generated:
            recent = set(generated[-penalty_window:])
            for tok in recent:
                if tok == end_id:
                    continue
                if scores[tok] > 0:
                    scores[tok] /= repetition_penalty
                else:
                    scores[tok] *= repetition_penalty
        token = int(scores.argmax())
        if token == end_id:
            break
        generated.append(token)
        if step + 1 < max_gen:
            logits, past_kv = model.forward_with_cache(
                torch.tensor([[token]], dtype=torch.long, device=dev),
                past_kv=past_kv,
                last_only=True,
            )
    return generated


def examine(path, tokenizer, constitution, *, device="auto", repetition_penalty: float = 1.18):
    path = Path(path)
    meta = json.loads(path.with_suffix(".json").read_text())
    if _hash(path) != meta["sha256"]:
        raise ValueError("Checkpoint hash mismatch")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["tokenizer_hash"] != tokenizer.digest() or state["constitution_hash"] != constitution.digest():
        raise ValueError("Checkpoint input identity mismatch")
    dev = resolve_device(device)
    model = AncestorModel(ModelConfig(**state["model_config"])).to(dev)
    model.load_state_dict(state["model_state"], strict=True)
    model.eval()
    axiom_prefix = constitution.axiom_prefix()
    end = tokenizer.special_id("<|END|>")
    base_vocab = tokenizer.base_vocab_size
    rows = []
    continuations = []
    with torch.inference_mode():
        for category, prompt, expected in QUESTIONS:
            ids = tokenizer.encode_structured([
                ("<|AXIOM|>", axiom_prefix),
                ("<|CONTEXT|>", ""),
                ("<|DERIVE|>", prompt + "\n"),
            ])
            generated = _decode_with_repetition_guard(
                model, ids, dev=dev, end_id=end, base_vocab=base_vocab,
                repetition_penalty=repetition_penalty,
            )
            answer = tokenizer.decode(generated, errors="replace") if generated else ""
            rows.append({
                "category": category,
                "prompt": prompt,
                "answer": answer,
                "expected": expected,
                "exact_pass": None if expected is None else answer.strip().casefold() == expected.casefold(),
            })

        for category, context_seed in CONTINUATION_PROBES:
            ids = tokenizer.encode_structured([
                ("<|AXIOM|>", axiom_prefix),
                ("<|CONTEXT|>", context_seed),
                ("<|DERIVE|>", DEFAULT_CONTINUATION_PROMPT + "\n"),
            ])
            generated = _decode_with_repetition_guard(
                model, ids, dev=dev, end_id=end, base_vocab=base_vocab,
                repetition_penalty=repetition_penalty,
            )
            answer = tokenizer.decode(generated, errors="replace") if generated else ""
            continuations.append({
                "category": category,
                "prompt": context_seed,
                "answer": answer,
            })

    return {
        "checkpoint_updates": state["completed_updates"],
        "weight_updates": state.get("weight_updates", state["completed_updates"]),
        "context": model.cfg.context_length,
        "vocab_size": tokenizer.vocab_size,
        "rows": rows,
        "continuations": continuations,
    }


def main():
    p = argparse.ArgumentParser()
    for arg in ("checkpoint", "tokenizer", "governance", "output"):
        p.add_argument("--" + arg, required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--threads", type=int, default=0)
    a = p.parse_args()
    configure_cpu_threads(a.threads)
    result = examine(a.checkpoint, ByteBPE.load(a.tokenizer), Constitution.load(a.governance), device=a.device)
    Path(a.output).write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
