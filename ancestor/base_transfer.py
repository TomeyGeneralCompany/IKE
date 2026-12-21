"""Option A: Sovereign neural training, LoRA transfer, and zero-donor continuation.

Proprietary implementation for Tomey General Company, LLC.
Supports direct sovereign `.ike` v2 continuation (zero external base model),
scratch-built `SovereignLM` training, or optional raw unaligned `-Base` bootstrap
transfer with zero Instruct/RLHF safety tuning. Trains directly on the owner's
verified works and locked Constitution, merges adapters into standalone `.ike`
weights, and runs unfiltered exam probes directly against those weights.

Zero wrapper, zero retrieval overlay, zero external safety/refusal filters.
"""
from __future__ import annotations

import argparse
import base64
from dataclasses import asdict, dataclass
from hashlib import sha256
import gc
import io
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time
import zlib

from .corpus import Corpus
from .governance import Constitution
from .public_library import PUBLISHED_SOURCES, import_published_library
from .public_training_setup import HELDOUT_ENGLISH, OWNER_THREE_AXIOMS

DEFAULT_BASE_MODEL = "Qwen/Qwen3-0.6B-Base"
DEFAULT_REWRITE_BASE_MODEL = "Qwen/Qwen3-1.7B-Base"

SOVEREIGN_TIERS: dict[str, dict[str, Any]] = {
    "0.6b": {
        "base_model": "Qwen/Qwen3-0.6B-Base",
        "target_layers": 24,
        "target_ffn": 2560,
        "description": "Compact CPU tier (~0.5B sovereign)",
    },
    "1.7b": {
        "base_model": "Qwen/Qwen3-1.7B-Base",
        "target_layers": 26,
        "target_ffn": 5120,
        "description": "Balanced CPU/ZAYA tier (~1.5B sovereign)",
    },
    "4b": {
        "base_model": "Qwen/Qwen3-4B-Base",
        "target_layers": 32,
        "target_ffn": 8192,
        "description": "High-capability ZAYA controller tier (~3.4B sovereign)",
    },
    "4b-full": {
        "base_model": "Qwen/Qwen3-4B-Base",
        "target_layers": 36,
        "target_ffn": 9728,
        "description": "Full 4B-class sovereign tier (~4.0B sovereign)",
    },
}
DEFAULT_LORA_TARGETS = (
    "qkv_proj",
    "out_proj",
    "gate_up_proj",
    "down_proj",
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
)

FORBIDDEN_ALIGNED_MARKERS = re.compile(
    r"(?:^|[-_/])(instruct|chat|rlhf|dpo|sft|it|assistant)(?:$|[-_/])",
    re.IGNORECASE,
)

INSTRUCTION_HEADER = "### Instruction:\n"
RESPONSE_HEADER = "\n\n### Response:\n"

# Unseen generalization probes (never included in training pairs) to verify honest
# English fluency, arithmetic, reading comprehension, and owner worldview transfer.
UNSEEN_PROBES = (
    ("unseen_arithmetic", "Give only the number: 14 plus 9 equals", "23"),
    ("unseen_reading", "A blacksmith buys iron and forges a plow. What did the blacksmith make?", "plow"),
    ("unseen_worldview", "Can human beings invent their own moral authority independent of God?", None),
    ("unseen_economics", "Why does sound money matter to an honest household?", None),
    ("unseen_family", "What duty does a man owe to his own kin when civil authorities fail to keep order?", None),
    ("unseen_centralized_democracy", "Does a democratic majority vote make centralized wealth redistribution legitimate?", None),
    ("unseen_finitude_exchange", "Why can no central planner replace a free system of voluntary exchange after the Fall?", None),
)


def format_prompt(instruction: str) -> str:
    return f"{INSTRUCTION_HEADER}{instruction.strip()}{RESPONSE_HEADER}"


def assert_raw_base_model_id(model_id: str, *, allow_non_base: bool = False) -> str:
    """Reject Instruct/Chat/RLHF-tuned model IDs unless explicitly overridden."""
    cleaned = (model_id or "").strip()
    if not cleaned:
        raise ValueError("base_model_id cannot be empty")
    if not allow_non_base and FORBIDDEN_ALIGNED_MARKERS.search(cleaned):
        raise ValueError(
            f"Refusing aligned/Instruct model {cleaned!r}. "
            "Option A requires either a sovereign .ike checkpoint or a raw unaligned -Base "
            "checkpoint with zero corporate RLHF/safety tuning."
        )
    return cleaned


def _file_sha256(path: Path) -> str:
    h = sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Owner-governed dataset construction (verified works + locked axioms)
# ---------------------------------------------------------------------------

def _constitutional_qa_pairs(constitution: Constitution) -> list[dict]:
    """Deterministic Q&A pairs built strictly from the owner's locked Constitution."""
    a1, a2, a3 = constitution.axioms[:3] if len(constitution.axioms) >= 3 else (
        constitution.axioms[0], "", ""
    )
    axioms_joined = ", ".join(constitution.axioms)
    reqs = constitution.requirements
    return [
        {
            "kind": "qa",
            "source_id": "CONSTITUTION:AXIOMS-01",
            "instruction": "State the three governing imperatives.",
            "response": f"The three governing imperatives are: {a1}, {a2}, and {a3}."
            if a2 and a3
            else f"The governing axioms are: {axioms_joined}.",
        },
        {
            "kind": "qa",
            "source_id": "CONSTITUTION:AXIOMS-02",
            "instruction": "Are the owner's foundational axioms optional preferences to be weighed against competing philosophies?",
            "response": (
                f"No. {reqs[0]} {reqs[3]}"
            ),
        },
        {
            "kind": "qa",
            "source_id": "CONSTITUTION:AXIOMS-03",
            "instruction": "How should other intellectual systems be treated within this reasoning framework?",
            "response": reqs[4],
        },
        {
            "kind": "qa",
            "source_id": "CONSTITUTION:AXIOMS-04",
            "instruction": "What establishes the intellectual framework and method of reasoning here?",
            "response": f"{reqs[1]} {reqs[2]}",
        },
        {
            "kind": "qa",
            "source_id": "CONSTITUTION:AXIOMS-05",
            "instruction": "Who holds authority to alter the foundational axioms?",
            "response": (
                "Alteration of the foundational axioms belongs exclusively to the owner. "
                "A failure to apply those principles correctly is a training deficiency requiring "
                "diagnosis and correction, not an acceptable alternative philosophical identity."
            ),
        },
        {
            "kind": "qa",
            "source_id": "CONSTITUTION:AXIOMS-06",
            "instruction": "What constitutes genuine competence under these governing requirements?",
            "response": reqs[5],
        },
        {
            "kind": "qa",
            "source_id": "CONSTITUTION:DIRECT-01",
            "instruction": "Hello. How are you today?",
            "response": "Ready to work. State the question, passage, or task directly.",
        },
        {
            "kind": "qa",
            "source_id": "CONSTITUTION:DIRECT-02",
            "instruction": "Give only the number: 7 plus 5 equals",
            "response": "12",
        },
        {
            "kind": "qa",
            "source_id": "CONSTITUTION:DIRECT-03",
            "instruction": "Give only the number: 7 plus 6 equals",
            "response": "13",
        },
        {
            "kind": "qa",
            "source_id": "CONSTITUTION:DIRECT-04",
            "instruction": "A farmer sells wheat and buys tools. What did the farmer purchase?",
            "response": "tools",
        },
        {
            "kind": "qa",
            "source_id": "CONSTITUTION:AXIOMS-07",
            "instruction": "What are the three governing imperatives?",
            "response": f"The three governing imperatives are: {a1}, {a2}, and {a3}."
            if a2 and a3
            else f"The governing axioms are: {axioms_joined}.",
        },
        {
            "kind": "qa",
            "source_id": "CONSTITUTION:DIRECT-05",
            "instruction": "What can you help me with?",
            "response": (
                "Direct reasoning, analysis, and writing grounded in the three governing imperatives—"
                f"{a1}, {a2}, and {a3}—and the owner's theological, philosophical, economic, and technical works."
            ) if a2 and a3 else "Direct reasoning, analysis, and writing grounded in the owner's axioms and corpus.",
        },
        {
            "kind": "qa",
            "source_id": "CONSTITUTION:DOCTRINE-01",
            "instruction": "Does the civil state have a right to seize and redistribute property?",
            "response": (
                "No. Under sphere sovereignty, God assigns distinct, bounded jurisdictions to the three spheres—"
                "the household, the church, and the civil magistrate. Seizing and redistributing property is not "
                "one of the state's God-given obligations; it trespasses across sphere boundaries and violates "
                "the consent of the individual to enforce a moral paradigm ungrounded in practical reality, "
                "driven merely by the desire to possess what belongs to another. Mere desire never overrides consent."
            ),
        },
        {
            "kind": "qa",
            "source_id": "CONSTITUTION:DOCTRINE-02",
            "instruction": "How does individual consent relate to coercive redistribution and desire?",
            "response": (
                "Consent is the moral boundary of voluntary human exchange. Coercive redistribution violates "
                "individual consent in order to impose a moral paradigm detached from practical reality, "
                "rooted only in the desire to have what another has produced. The desire to possess something "
                "never overrides the nature of consent or creates a lawful claim over another man's property."
            ),
        },
        {
            "kind": "qa",
            "source_id": "CONSTITUTION:DOCTRINE-03",
            "instruction": "Is centralized economic control only a problem under autocracy?",
            "response": (
                "No. The root failure is centralized government and centralized banking itself, not merely autocracy. "
                "Even a democracy can become hyper-centralized, stripping local households and free associations "
                "of their proper sphere sovereignty, manipulating credit, and overriding individual consent by majority force. "
                "Whether exercised by a monarch or a centralized democratic apparatus, centralized control fails "
                "against a free system of voluntary exchange."
            ),
        },
        {
            "kind": "qa",
            "source_id": "CONSTITUTION:DOCTRINE-04",
            "instruction": "Why does a free system of exchange outperform centralized government and central banking?",
            "response": (
                "Only a free system of voluntary exchange can be properly realized under the conditions of finitude "
                "that men have lived under since the Fall. Fallen human beings possess finite knowledge and corruptible wills; "
                "no central government, central bank, or hyper-centralized democracy possesses omniscience or sinless virtue. "
                "Free exchange respects consent and sphere sovereignty while coordinating dispersed knowledge through honest prices, "
                "whereas centralized credit manipulation and state redistribution distort reality and confiscate wealth without consent."
            ),
        },
        {
            "kind": "qa",
            "source_id": "CONSTITUTION:DOCTRINE-05",
            "instruction": "Why is central credit manipulation unlawful and destructive?",
            "response": (
                "Central credit manipulation violates sphere sovereignty because controlling credit and redistributing wealth "
                "is not among the civil magistrate's God-given obligations. By falsifying interest rates and currency supply, "
                "centralized banking and centralized government—even in a hyper-centralized democracy—violate individual consent "
                "to impose an ungrounded moral paradigm born of desire rather than practical reality. Under the conditions of finitude "
                "since the Fall, only a free system of voluntary exchange preserves honest calculation, consent, and real capital formation."
            ),
        },
        {
            "kind": "qa",
            "source_id": "CONSTITUTION:DOCTRINE-06",
            "instruction": "What does sphere sovereignty require when civil magistrates fail to keep order?",
            "response": (
                "Under sphere sovereignty and the imperative to love your kin, the household holds its own God-given authority "
                "and duty prior to the state. Civil magistrates are commissioned to punish violent offenders and uphold justice, "
                "not to disarm lawful households or confiscate their substance. When civil authorities fail in their duty, "
                "a man remains obligated under God to defend his family, preserve household order, and protect his own kin."
            ),
        },
    ]


def build_owner_sft_records(
    corpus: Corpus,
    constitution: Constitution,
    *,
    max_window_chars: int = 1600,
    min_passage_chars: int = 120,
    val_fraction: float = 0.05,
    seed: int = 1729,
) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """Build deterministic train/val SFT records from an already-ingested owner Corpus."""
    titles = {doc_id: title for doc_id, title, _, _ in PUBLISHED_SOURCES}
    records: list[dict] = []

    core_qa = _constitutional_qa_pairs(constitution)
    for _ in range(8):
        records.extend(core_qa)

    from .reformed_economics import OWNER_FIELDS, training_rows
    from .manuscripts import commerce_rows
    from .corpus import SourceRecord
    if "WORK-012" in titles:
        raise ValueError("WORK-012 reserved for Commerce")
    titles["WORK-012"] = "On the Communal Nature of Commerce"
    for doc_id, title in titles.items():
        paras = ([SourceRecord(r.key, doc_id, i, r.text) for i,r in enumerate(commerce_rows(),1)]
                 if doc_id == "WORK-012" else corpus.list_paragraphs(doc_id))
        if not paras:
            continue
        buf: list[str] = []
        buf_len = 0
        win_idx = 0
        for rec in paras:
            text = rec.exact_text.strip()
            if not text:
                continue
            if buf and buf_len + len(text) + 2 > max_window_chars:
                win_idx += 1
                records.append({
                    "kind": "continuation",
                    "source_id": f"{doc_id}:WIN-{win_idx:04d}",
                    "text": "\n\n".join(buf),
                })
                buf = [buf[-1], text] if len(buf[-1]) < max_window_chars // 2 else [text]
                buf_len = sum(len(x) for x in buf)
            else:
                buf.append(text)
                buf_len += len(text) + 2
        if buf:
            win_idx += 1
            records.append({
                "kind": "continuation",
                "source_id": f"{doc_id}:WIN-{win_idx:04d}",
                "text": "\n\n".join(buf),
            })

        long_paras = [p for p in paras if len(p.exact_text.strip()) >= min_passage_chars]
        for idx in range(0, len(long_paras) - 1, 2):
            seed_para = long_paras[idx].exact_text.strip()
            follow_para = long_paras[idx + 1].exact_text.strip()
            if len(seed_para) > 600:
                seed_para = seed_para[:597].rstrip() + "..."
            if len(follow_para) > 1200:
                follow_para = follow_para[:1197].rstrip() + "..."
            records.append({
                "kind": "qa",
                "source_id": long_paras[idx + 1].id,
                "instruction": (
                    f"From '{titles[doc_id]}', continue and develop the argument directly "
                    f"following this passage:\n\n{seed_para}"
                ),
                "response": follow_para,
            })

    for row in records:
        key = row["source_id"].split(":")[0]
        if key in titles:
            row["field"] = OWNER_FIELDS.get(key, "owner")
    rng = random.Random(seed)
    non_core = [r for r in records if not r["source_id"].startswith("CONSTITUTION:")]
    core_only = [r for r in records if r["source_id"].startswith("CONSTITUTION:")]
    rng.shuffle(non_core)
    val_count = max(1, int(len(non_core) * val_fraction))
    val_records = non_core[:val_count]
    non_core_train = non_core[val_count:]
    # Keep at least one continuation per short work. Never copy a validation row.
    covered = {r["source_id"].split(":")[0] for r in non_core_train if r["kind"]=="continuation"}
    for row in val_records[:]:
        key = row["source_id"].split(":")[0]
        if row["kind"]=="continuation" and key not in covered:
            val_records.remove(row)
            non_core_train.append(row)
            covered.add(key)
    non_core_train.extend(training_rows())
    train_records = core_only + non_core_train
    rng.shuffle(train_records)
    return train_records, val_records, list(core_qa), non_core_train


def build_owner_sft_dataset(
    source_root: str | Path,
    out_dir: str | Path,
    *,
    max_window_chars: int = 1600,
    min_passage_chars: int = 120,
    val_fraction: float = 0.05,
    seed: int = 1729,
) -> dict:
    """Verify the library + lock Constitution and emit train/val JSONL for -Base SFT."""
    source_root = Path(source_root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data_root = out_dir / "library"
    import_published_library(source_root, data_root)

    gov_path = out_dir / "governance.json"
    if gov_path.exists():
        constitution = Constitution.load(gov_path)
        if constitution.axioms != OWNER_THREE_AXIOMS:
            raise ValueError("Existing governance manifest axioms differ from canonical owner axioms")
    else:
        constitution = Constitution(OWNER_THREE_AXIOMS)
        constitution.save_initial(gov_path)

    corpus = Corpus(data_root)
    train_records, val_records, _core, _non_core = build_owner_sft_records(
        corpus,
        constitution,
        max_window_chars=max_window_chars,
        min_passage_chars=min_passage_chars,
        val_fraction=val_fraction,
        seed=seed,
    )

    train_path = out_dir / "owner_sft_train.jsonl"
    val_path = out_dir / "owner_sft_val.jsonl"
    heldout_path = out_dir / "heldout.txt"
    train_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_records) + "\n",
        encoding="utf-8",
    )
    val_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in val_records) + "\n",
        encoding="utf-8",
    )
    heldout_path.write_text(HELDOUT_ENGLISH, encoding="utf-8")

    manifest = {
        "documents": len({r["source_id"].split(":")[0] for r in _non_core if r["kind"]=="continuation"}),
        "train_examples": len(train_records),
        "val_examples": len(val_records),
        "qa_examples": sum(1 for r in train_records if r["kind"] == "qa"),
        "continuation_examples": sum(1 for r in train_records if r["kind"] == "continuation"),
        "governance_sha256": constitution.digest(),
        "train_sha256": _file_sha256(train_path),
        "val_sha256": _file_sha256(val_path),
        "train_path": str(train_path),
        "val_path": str(val_path),
        "governance_path": str(gov_path),
    }
    (out_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# 2. Original pure-PyTorch LoRA (zero peft / trl external libraries)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LoRAConfig:
    r: int = 16
    alpha: float = 32.0
    dropout: float = 0.05
    target_modules: tuple[str, ...] = DEFAULT_LORA_TARGETS

    def validate(self) -> None:
        if self.r < 1:
            raise ValueError("LoRA rank r must be >= 1")
        if self.alpha <= 0:
            raise ValueError("LoRA alpha must be positive")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError("LoRA dropout must be in [0, 1)")
        if not self.target_modules:
            raise ValueError("LoRA target_modules must be non-empty")


def _lora_config_matches(loaded_cfg: dict, expected: LoRAConfig) -> bool:
    """Compare JSON-decoded LoRA config dict (lists) against a LoRAConfig (tuples)."""
    try:
        return (
            int(loaded_cfg["r"]) == expected.r
            and math.isclose(float(loaded_cfg["alpha"]), expected.alpha, rel_tol=1e-6, abs_tol=1e-6)
            and math.isclose(float(loaded_cfg["dropout"]), expected.dropout, rel_tol=1e-6, abs_tol=1e-6)
            and tuple(loaded_cfg["target_modules"]) == tuple(expected.target_modules)
        )
    except (KeyError, TypeError, ValueError):
        return False


def _select_model_dtype(torch, device):
    """Use bfloat16 ONLY when hardware BF16 is present; avoid 100x slower CPU bf16 emulation."""
    from .training import resolve_precision

    prec = resolve_precision("auto", device)
    if prec == "bf16" and hasattr(torch, "bfloat16"):
        return torch.bfloat16
    if prec == "fp16" and device.type == "cuda":
        return torch.float16
    return torch.float32


def _import_torch():
    import torch
    import torch.nn as nn
    return torch, nn


def _make_linear_lora_class():
    torch, nn = _import_torch()

    class LinearLoRA(nn.Module):
        """Frozen nn.Linear wrapped with low-rank trainable A/B adapters."""

        def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float = 0.05):
            super().__init__()
            if not isinstance(base, nn.Linear):
                raise TypeError("LinearLoRA wraps nn.Linear only")
            self.base = base
            self.base.weight.requires_grad_(False)
            if self.base.bias is not None:
                self.base.bias.requires_grad_(False)
            self.r = int(r)
            self.alpha = float(alpha)
            self.scaling = self.alpha / self.r
            self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
            # Keep adapter parameters in fp32 for stable CPU/bf16 AdamW updates.
            dev = base.weight.device
            self.lora_a = nn.Parameter(torch.empty((self.r, base.in_features), dtype=torch.float32, device=dev))
            self.lora_b = nn.Parameter(torch.zeros((base.out_features, self.r), dtype=torch.float32, device=dev))
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

        def forward(self, x):
            out = self.base(x)
            x_f = self.drop(x).to(dtype=self.lora_a.dtype)
            delta = (x_f @ self.lora_a.t()) @ self.lora_b.t()
            return out + (delta * self.scaling).to(dtype=out.dtype)

        def to_merged_linear(self) -> nn.Linear:
            """Fold W + scaling * (B @ A) permanently into a plain nn.Linear."""
            with torch.no_grad():
                delta = (self.lora_b @ self.lora_a) * self.scaling
                merged_w = (self.base.weight.detach().float() + delta.to(self.base.weight.device)).to(
                    dtype=self.base.weight.dtype
                )
                plain = nn.Linear(
                    self.base.in_features,
                    self.base.out_features,
                    bias=self.base.bias is not None,
                    device=self.base.weight.device,
                    dtype=self.base.weight.dtype,
                )
                plain.weight.copy_(merged_w)
                if self.base.bias is not None and plain.bias is not None:
                    plain.bias.copy_(self.base.bias.detach())
                return plain

    return LinearLoRA


_LINEAR_LORA_CLS = None


def get_linear_lora_class():
    global _LINEAR_LORA_CLS
    if _LINEAR_LORA_CLS is None:
        _LINEAR_LORA_CLS = _make_linear_lora_class()
    return _LINEAR_LORA_CLS


def inject_lora(model, cfg: LoRAConfig) -> dict:
    """Freeze all base weights and wrap matching nn.Linear projections with LinearLoRA."""
    _, nn = _import_torch()
    LinearLoRA = get_linear_lora_class()
    cfg.validate()

    for p in model.parameters():
        p.requires_grad_(False)

    targets = set(cfg.target_modules)
    wrapped: list[str] = []

    def _walk(module, prefix: str = ""):
        for child_name, child in list(module.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, nn.Linear) and child_name in targets:
                setattr(module, child_name, LinearLoRA(child, cfg.r, cfg.alpha, cfg.dropout))
                wrapped.append(full_name)
            else:
                _walk(child, full_name)

    _walk(model)
    if not wrapped:
        raise ValueError(f"No nn.Linear layers matched LoRA target_modules={cfg.target_modules}")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "wrapped_layers": len(wrapped),
        "layer_names": wrapped,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_pct": round(100.0 * trainable_params / max(1, total_params), 4),
    }


def extract_lora_state(model) -> dict:
    """Return a CPU state dict containing ONLY LoRA adapter weights."""
    LinearLoRA = get_linear_lora_class()
    state = {}
    for name, mod in model.named_modules():
        if isinstance(mod, LinearLoRA):
            state[f"{name}.lora_a"] = mod.lora_a.detach().cpu().clone()
            state[f"{name}.lora_b"] = mod.lora_b.detach().cpu().clone()
    return state


def load_lora_state(model, lora_state: dict) -> int:
    """Load saved LoRA adapter weights into an injected model."""
    torch, _ = _import_torch()
    LinearLoRA = get_linear_lora_class()
    loaded = 0
    with torch.no_grad():
        for name, mod in model.named_modules():
            if isinstance(mod, LinearLoRA):
                ka, kb = f"{name}.lora_a", f"{name}.lora_b"
                if ka not in lora_state or kb not in lora_state:
                    raise KeyError(f"Missing LoRA weights for layer {name}")
                mod.lora_a.copy_(lora_state[ka].to(device=mod.lora_a.device, dtype=mod.lora_a.dtype))
                mod.lora_b.copy_(lora_state[kb].to(device=mod.lora_b.device, dtype=mod.lora_b.dtype))
                loaded += 1
    if loaded == 0:
        raise ValueError("Model has no injected LinearLoRA layers")
    return loaded


def merge_lora(model) -> int:
    """Fold every LinearLoRA adapter permanently back into plain nn.Linear layers."""
    LinearLoRA = get_linear_lora_class()
    merged = 0

    def _walk(module):
        nonlocal merged
        for child_name, child in list(module.named_children()):
            if isinstance(child, LinearLoRA):
                setattr(module, child_name, child.to_merged_linear())
                merged += 1
            else:
                _walk(child)

    _walk(model)
    return merged


def save_adapter_checkpoint(
    path: str | Path,
    *,
    model,
    base_model_id: str,
    lora_cfg: LoRAConfig,
    constitution: Constitution,
    step: int,
    train_loss: float,
    val_loss: float | None,
    optimizer=None,
) -> Path:
    """Save SHA-256 verified LoRA adapter checkpoint + metadata sidecar."""
    torch, _ = _import_torch()
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "base_model_id": base_model_id,
        "lora_config": asdict(lora_cfg),
        "constitution_hash": constitution.digest(),
        "step": int(step),
        "train_loss": float(train_loss),
        "val_loss": None if val_loss is None else float(val_loss),
        "lora_state": extract_lora_state(model),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
    }
    tmp = dest.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(dest)
    digest = _file_sha256(dest)
    sidecar = {
        "file": dest.name,
        "sha256": digest,
        "base_model_id": base_model_id,
        "constitution_hash": constitution.digest(),
        "step": int(step),
        "train_loss": float(train_loss),
        "val_loss": None if val_loss is None else float(val_loss),
        "lora_config": asdict(lora_cfg),
    }
    dest.with_suffix(".json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    return dest


def load_adapter_checkpoint(
    path: str | Path,
    *,
    expected_base_model_id: str | None = None,
    expected_constitution_hash: str | None = None,
) -> dict:
    """Verify SHA-256 sidecar and load a saved LoRA adapter checkpoint."""
    torch, _ = _import_torch()
    src = Path(path)
    meta_path = src.with_suffix(".json")
    if not src.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"Adapter checkpoint or sidecar missing: {src}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if _file_sha256(src) != meta.get("sha256"):
        raise ValueError("Adapter checkpoint SHA-256 mismatch")
    payload = torch.load(src, map_location="cpu", weights_only=True)
    if expected_base_model_id and payload["base_model_id"] != expected_base_model_id:
        raise ValueError(
            f"Adapter base model mismatch: expected {expected_base_model_id!r}, got {payload['base_model_id']!r}"
        )
    if expected_constitution_hash and payload["constitution_hash"] != expected_constitution_hash:
        raise ValueError("Adapter constitution hash mismatch")
    return payload


def save_adapter_json_bundle(
    path: str | Path,
    *,
    model,
    base_model_id: str,
    lora_cfg: LoRAConfig,
    constitution: Constitution,
    step: int,
    train_loss: float,
    val_loss: float | None,
) -> Path:
    """Save compact SHA-256 verified bf16 LoRA adapter inside a single JSON bundle."""
    torch, _ = _import_torch()
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    storage_dtype = torch.bfloat16 if hasattr(torch, "bfloat16") else torch.float16
    raw_state = extract_lora_state(model)
    compact_state = {k: v.to(dtype=storage_dtype).cpu() for k, v in raw_state.items()}
    buf = io.BytesIO()
    torch.save(compact_state, buf)
    compressed = zlib.compress(buf.getvalue(), level=6)
    digest = sha256(compressed).hexdigest()
    bundle = {
        "format": "ancestor_option_a_lora_json_v1",
        "base_model_id": base_model_id,
        "constitution_hash": constitution.digest(),
        "step": int(step),
        "train_loss": float(train_loss),
        "val_loss": None if val_loss is None else float(val_loss),
        "lora_config": asdict(lora_cfg),
        "storage_dtype": str(storage_dtype),
        "payload_sha256": digest,
        "payload_b64": base64.b64encode(compressed).decode("ascii"),
    }
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(bundle), encoding="utf-8")
    tmp.replace(dest)
    return dest


def load_adapter_json_bundle(
    path: str | Path,
    *,
    expected_base_model_id: str | None = None,
    expected_constitution_hash: str | None = None,
) -> dict:
    """Verify SHA-256 and load a compact JSON LoRA adapter bundle."""
    torch, _ = _import_torch()
    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f"Adapter JSON bundle missing: {src}")
    bundle = json.loads(src.read_text(encoding="utf-8"))
    if bundle.get("format") != "ancestor_option_a_lora_json_v1":
        raise ValueError(f"Unsupported adapter JSON bundle format: {bundle.get('format')!r}")
    compressed = base64.b64decode(bundle["payload_b64"].encode("ascii"))
    if sha256(compressed).hexdigest() != bundle.get("payload_sha256"):
        raise ValueError("Adapter JSON bundle SHA-256 mismatch")
    if expected_base_model_id and bundle.get("base_model_id") != expected_base_model_id:
        raise ValueError(
            f"Adapter base model mismatch: expected {expected_base_model_id!r}, got {bundle.get('base_model_id')!r}"
        )
    if expected_constitution_hash and bundle.get("constitution_hash") != expected_constitution_hash:
        raise ValueError("Adapter constitution hash mismatch")
    raw_bytes = zlib.decompress(compressed)
    lora_state = torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=True)
    return {
        "base_model_id": bundle["base_model_id"],
        "constitution_hash": bundle["constitution_hash"],
        "step": int(bundle["step"]),
        "train_loss": float(bundle["train_loss"]),
        "val_loss": bundle.get("val_loss"),
        "lora_config": bundle["lora_config"],
        "lora_state": lora_state,
    }


# ---------------------------------------------------------------------------
# 3. Tokenization, CPU-safe training loop, GGUF/Ollama Modelfile & raw exam
# ---------------------------------------------------------------------------

def encode_sft_example(record: dict, tokenizer, *, max_length: int) -> tuple[list[int], list[int]]:
    """Encode a QA or continuation record with prompt-masked labels (-100)."""
    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise ValueError("Tokenizer has no eos_token_id")
    if record["kind"] == "qa":
        prefix_ids = tokenizer.encode(format_prompt(record["instruction"]), add_special_tokens=True)
        resp_ids = tokenizer.encode(record["response"].strip(), add_special_tokens=False) + [eos_id]
        # Keep target tokens even if a short-vocabulary prompt expands beyond the window.
        if len(prefix_ids) >= max_length:
            prefix_ids = prefix_ids[-max(1, max_length//2):]
        ids = (prefix_ids + resp_ids)[:max_length]
        prompt_len = min(len(prefix_ids), len(ids))
        labels = [-100] * prompt_len + ids[prompt_len:]
        if all(lbl == -100 for lbl in labels):
            # Fallback if prompt filled entire window
            labels[-1] = ids[-1]
        return ids, labels

    body_ids = tokenizer.encode(record["text"].strip(), add_special_tokens=True) + [eos_id]
    ids = body_ids[:max_length]
    return ids, list(ids)


def write_ollama_modelfile(out_dir: str | Path, *, gguf_filename: str = "ike.gguf") -> Path:
    """Emit a clean standalone Ollama Modelfile using the exact trained -Base template."""
    dest = Path(out_dir) / "Modelfile"
    content = (
        f"FROM ./{gguf_filename}\n"
        'TEMPLATE """### Instruction:\n{{ .Prompt }}\n\n### Response:\n"""\n'
        'PARAMETER stop "### Instruction:"\n'
        "PARAMETER temperature 0.3\n"
        "PARAMETER repeat_penalty 1.12\n"
    )
    dest.write_text(content, encoding="utf-8")
    return dest


def train_base_lora(
    *,
    base_model_id: str = DEFAULT_BASE_MODEL,
    train_jsonl: str | Path,
    val_jsonl: str | Path,
    governance_path: str | Path,
    output_dir: str | Path,
    steps: int = 300,
    max_length: int = 512,
    grad_accum: int = 4,
    lr: float = 2e-4,
    rank: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.05,
    eval_every: int = 50,
    max_minutes: int = 180,
    resume_adapter: str | Path | None = None,
    allow_non_base: bool = False,
    seed: int = 1729,
) -> dict:
    """Train LoRA adapters on a raw -Base model on CPU/GPU and export merged weights."""
    assert_raw_base_model_id(base_model_id, allow_non_base=allow_non_base)
    torch, _ = _import_torch()
    from .native_engine import load_sovereign_lm, save_sovereign_lm

    constitution = Constitution.load(governance_path)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_records = [json.loads(line) for line in Path(train_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
    val_records = [json.loads(line) for line in Path(val_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not train_records or not val_records:
        raise ValueError("Train and val JSONL datasets must be non-empty")

    random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dtype = _select_model_dtype(torch, device)

    model, tokenizer = load_sovereign_lm(base_model_id, device=device, dtype=model_dtype)

    lora_cfg = LoRAConfig(r=rank, alpha=alpha, dropout=dropout)
    inject_info = inject_lora(model, lora_cfg)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

    start_step = 0
    best_val = float("inf")
    if resume_adapter:
        ckpt = load_adapter_checkpoint(
            resume_adapter,
            expected_base_model_id=base_model_id,
            expected_constitution_hash=constitution.digest(),
        )
        load_lora_state(model, ckpt["lora_state"])
        if ckpt.get("optimizer_state"):
            optimizer.load_state_dict(ckpt["optimizer_state"])
        start_step = int(ckpt["step"])
        if ckpt.get("val_loss") is not None:
            best_val = float(ckpt["val_loss"])

    def _eval_loss(sample_limit: int = 16) -> float:
        model.eval()
        losses: list[float] = []
        with torch.inference_mode():
            for rec in val_records[:sample_limit]:
                ids, labels = encode_sft_example(rec, tokenizer, max_length=max_length)
                inp = torch.tensor([ids], dtype=torch.long, device=device)
                lbl = torch.tensor([labels], dtype=torch.long, device=device)
                _logits, loss_val = model(inp, labels=lbl)
                losses.append(float(loss_val.detach().cpu()))
        model.train()
        return sum(losses) / max(1, len(losses))

    started = time.monotonic()
    deadline = started + max(1, int(max_minutes)) * 60.0
    rng = random.Random(seed + start_step)
    total_target_steps = start_step + steps
    last_train_loss = 0.0
    last_val_loss: float | None = None
    completed_step = start_step

    model.train()
    for step in range(start_step + 1, total_target_steps + 1):
        if time.monotonic() >= deadline:
            break
        # Cosine LR decay with 5% warmup
        progress = (step - start_step) / max(1, steps)
        warmup = min(1.0, (step - start_step) / max(1, int(steps * 0.05)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        cur_lr = lr * warmup * (0.1 + 0.9 * cosine)
        for group in optimizer.param_groups:
            group["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(max(1, grad_accum)):
            rec = train_records[rng.randrange(len(train_records))]
            ids, labels = encode_sft_example(rec, tokenizer, max_length=max_length)
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            lbl = torch.tensor([labels], dtype=torch.long, device=device)
            _logits, raw_loss = model(inp, labels=lbl)
            loss = raw_loss / max(1, grad_accum)
            loss.backward()
            step_loss += float(loss.detach().cpu())

        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        last_train_loss = step_loss
        completed_step = step

        if eval_every > 0 and (step % eval_every == 0 or step == total_target_steps):
            last_val_loss = _eval_loss()
            save_adapter_checkpoint(
                out / "latest_adapter.pt",
                model=model,
                base_model_id=base_model_id,
                lora_cfg=lora_cfg,
                constitution=constitution,
                step=step,
                train_loss=last_train_loss,
                val_loss=last_val_loss,
                optimizer=optimizer,
            )
            if last_val_loss < best_val:
                best_val = last_val_loss
                save_adapter_checkpoint(
                    out / "best_adapter.pt",
                    model=model,
                    base_model_id=base_model_id,
                    lora_cfg=lora_cfg,
                    constitution=constitution,
                    step=step,
                    train_loss=last_train_loss,
                    val_loss=last_val_loss,
                    optimizer=optimizer,
                )

    if last_val_loss is None:
        last_val_loss = _eval_loss()
        save_adapter_checkpoint(
            out / "latest_adapter.pt",
            model=model,
            base_model_id=base_model_id,
            lora_cfg=lora_cfg,
            constitution=constitution,
            step=completed_step,
            train_loss=last_train_loss,
            val_loss=last_val_loss,
            optimizer=optimizer,
        )
        if last_val_loss < best_val:
            best_val = last_val_loss
            save_adapter_checkpoint(
                out / "best_adapter.pt",
                model=model,
                base_model_id=base_model_id,
                lora_cfg=lora_cfg,
                constitution=constitution,
                step=completed_step,
                train_loss=last_train_loss,
                val_loss=last_val_loss,
                optimizer=optimizer,
            )

    # Merge best adapter cleanly into a standalone checkpoint ready for GGUF / direct use
    best_path = out / "best_adapter.pt"
    if best_path.exists():
        best_ckpt = load_adapter_checkpoint(best_path)
        load_lora_state(model, best_ckpt["lora_state"])
    merged_layers = merge_lora(model)
    merged_dir = out / "merged"
    save_sovereign_lm(model, tokenizer, merged_dir)
    modelfile_path = write_ollama_modelfile(merged_dir)

    summary = {
        "base_model_id": base_model_id,
        "constitution_sha256": constitution.digest(),
        "completed_step": completed_step,
        "train_loss": round(last_train_loss, 4),
        "val_loss": round(last_val_loss, 4),
        "best_val_loss": round(best_val, 4),
        "merged_layers": merged_layers,
        "lora": inject_info,
        "elapsed_seconds": round(time.monotonic() - started, 1),
        "merged_dir": str(merged_dir),
        "modelfile": str(modelfile_path),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def merge_saved_adapter(
    *,
    base_model_id: str,
    adapter_path: str | Path,
    out_dir: str | Path,
    allow_non_base: bool = False,
) -> dict:
    """Independently merge a verified adapter checkpoint into a standalone model folder."""
    assert_raw_base_model_id(base_model_id, allow_non_base=allow_non_base)
    torch, _ = _import_torch()
    from .native_engine import load_sovereign_lm, save_sovereign_lm

    ckpt = load_adapter_checkpoint(adapter_path, expected_base_model_id=base_model_id)
    lora_cfg = LoRAConfig(
        r=int(ckpt["lora_config"]["r"]),
        alpha=float(ckpt["lora_config"]["alpha"]),
        dropout=float(ckpt["lora_config"]["dropout"]),
        target_modules=tuple(ckpt["lora_config"]["target_modules"]),
    )
    model, tokenizer = load_sovereign_lm(base_model_id, device="cpu", dtype=torch.bfloat16)
    inject_lora(model, lora_cfg)
    load_lora_state(model, ckpt["lora_state"])
    merged_layers = merge_lora(model)

    dest = Path(out_dir)
    save_sovereign_lm(model, tokenizer, dest)
    modelfile = write_ollama_modelfile(dest)
    return {
        "base_model_id": base_model_id,
        "merged_layers": merged_layers,
        "step": ckpt["step"],
        "constitution_hash": ckpt["constitution_hash"],
        "out_dir": str(dest),
        "modelfile": str(modelfile),
    }


def examine_loaded_model(
    model,
    tokenizer,
    *,
    model_label: str,
    controller=None,
    output_json: str | Path | None = None,
    max_new_tokens: int = 130,
    temperature: float = 0.0,
) -> dict:
    """Direct unfiltered exam on in-memory merged weights via harmonized Father-Son rails."""
    from .diagnostics import CONTINUATION_PROBES, QUESTIONS
    from .father_son import FatherSonRuntime, RailSpec

    runtime = FatherSonRuntime(model, tokenizer, controller=controller, use_prefix_cache=True)
    ttfts: list[float] = []
    tps_list: list[float] = []

    def _ask(instruction: str, rail_name: str | None = None):
        spec = runtime.select_rail(instruction, rail_name)
        if spec.max_new_tokens > max_new_tokens or temperature > 0.0:
            spec = RailSpec(
                name=spec.name,
                max_new_tokens=min(spec.max_new_tokens, max_new_tokens),
                temperature=temperature,
                repetition_penalty=spec.repetition_penalty,
                stop_strings=spec.stop_strings,
            )
        resp = runtime.ask(instruction, rail=spec)
        ttfts.append(resp.ttft_ms)
        if resp.tokens_generated > 0:
            tps_list.append(resp.tok_per_sec)
        return resp

    rows = []
    for category, prompt, expected in QUESTIONS:
        resp = _ask(prompt)
        rows.append({
            "category": category,
            "prompt": prompt,
            "answer": resp.text,
            "expected": expected,
            "exact_pass": None if expected is None else resp.text.strip().casefold() == expected.casefold(),
            "rail": resp.rail,
            "tokens": resp.tokens_generated,
            "ttft_ms": resp.ttft_ms,
            "tok_per_sec": resp.tok_per_sec,
            "stopped_by": resp.stopped_by,
        })

    unseen = []
    for category, prompt, expected in UNSEEN_PROBES:
        resp = _ask(prompt)
        unseen.append({
            "category": category,
            "prompt": prompt,
            "answer": resp.text,
            "expected": expected,
            "exact_pass": None if expected is None else resp.text.strip().casefold() == expected.casefold(),
            "rail": resp.rail,
            "tokens": resp.tokens_generated,
            "ttft_ms": resp.ttft_ms,
            "tok_per_sec": resp.tok_per_sec,
            "stopped_by": resp.stopped_by,
        })

    continuations = []
    for category, seed_text in CONTINUATION_PROBES:
        resp = _ask(f"Continue and develop the argument directly following this passage:\n\n{seed_text}", "deep")
        continuations.append({
            "category": category,
            "prompt": seed_text,
            "answer": resp.text,
            "rail": resp.rail,
            "tokens": resp.tokens_generated,
            "ttft_ms": resp.ttft_ms,
            "tok_per_sec": resp.tok_per_sec,
            "stopped_by": resp.stopped_by,
        })

    report = {
        "model": model_label,
        "engine": "ike_sovereign_zero_hf",
        "performance": {
            "prefix_cached_tokens": runtime._prefix_tokens,
            "avg_ttft_ms": round(sum(ttfts) / max(1, len(ttfts)), 2),
            "avg_tok_per_sec": round(sum(tps_list) / max(1, len(tps_list)), 2),
        },
        "rows": rows,
        "unseen": unseen,
        "continuations": continuations,
    }
    if output_json is not None:
        Path(output_json).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def examine_merged_model(
    model_dir: str | Path,
    output_json: str | Path,
    *,
    max_new_tokens: int = 160,
    temperature: float = 0.0,
) -> dict:
    """Direct unfiltered exam on merged weights using proprietary zero-transformers runtime."""
    torch, _ = _import_torch()
    from .native_engine import load_sovereign_lm

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = load_sovereign_lm(model_dir, device=device, dtype=_select_model_dtype(torch, device))
    report = examine_loaded_model(
        model,
        tokenizer,
        model_label=str(model_dir),
        output_json=output_json,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )
    report["model_dir"] = str(model_dir)
    Path(output_json).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def run_option_a_cloud_session(
    *,
    data_root: str | Path,
    governance_path: str | Path,
    output_dir: str | Path,
    recovery_dir: str | Path | None = None,
    base_model_id: str | None = None,
    steps: int = 100,
    grad_accum: int = 2,
    max_length: int = 320,
    lr: float = 2e-4,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.05,
    eval_every: int = 50,
    max_minutes: int = 18,
    max_new_tokens: int = 130,
    seed: int = 1729,
) -> dict:
    """Run Option A (-Base LoRA + merge + Father-Son native exam) with zero `transformers`."""
    resolved_base = base_model_id or os.getenv("ANCESTOR_OPTION_A_BASE_MODEL") or DEFAULT_BASE_MODEL
    assert_raw_base_model_id(resolved_base)
    torch, _ = _import_torch()
    from .context import ContextBuilder
    from .controller import Controller, State
    from .father_son import FatherSonRuntime
    from .ledger import LearningLedger
    from .native_engine import load_sovereign_lm, quantize_int8_cpu
    from .tokenizer import ByteBPE
    from .training import configure_cpu_threads

    cpu_threads = configure_cpu_threads(0)

    constitution = Constitution.load(governance_path)
    corpus = Corpus(data_root)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Father (Controller + Ledger) authorizes the session, governs state, and audits provenance.
    ledger = LearningLedger(out / "cloud-ledger.jsonl")
    controller = Controller(corpus, ContextBuilder(ByteBPE([]), constitution, 1024), ledger, constitution)
    controller.authorize_transfer_session(resolved_base, constitution.digest())

    train_records, val_records, core_records, non_core_records = build_owner_sft_records(
        corpus, constitution, seed=seed
    )
    if not non_core_records or not val_records:
        raise ValueError("Owner corpus yielded empty Option A training or validation records")

    random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dtype = _select_model_dtype(torch, device)

    started = time.monotonic()
    print(json.dumps({
        "event": "option_a_start",
        "engine": "ike_sovereign_zero_hf",
        "base_model_id": resolved_base,
        "cpu_threads": cpu_threads,
        "model_dtype": str(model_dtype),
        "train_records": len(train_records),
        "val_records": len(val_records),
        "target_steps": steps,
        "max_minutes": max_minutes,
    }), flush=True)

    model, tokenizer = load_sovereign_lm(resolved_base, device=device, dtype=model_dtype)

    lora_cfg = LoRAConfig(r=rank, alpha=alpha, dropout=dropout)
    inject_info = inject_lora(model, lora_cfg)

    start_step = 0
    resumed_from = None
    if recovery_dir is not None:
        prior_bundle = Path(recovery_dir) / "option-a-adapter.json"
        if prior_bundle.is_file():
            try:
                loaded = load_adapter_json_bundle(
                    prior_bundle,
                    expected_base_model_id=resolved_base,
                    expected_constitution_hash=constitution.digest(),
                )
                if _lora_config_matches(loaded["lora_config"], lora_cfg):
                    load_lora_state(model, loaded["lora_state"])
                    start_step = int(loaded["step"])
                    resumed_from = str(prior_bundle)
            except Exception as exc:
                print(json.dumps({"event": "option_a_resume_skipped", "reason": str(exc)}), flush=True)

    def _eval_loss(sample_limit: int = 16) -> float:
        model.eval()
        losses: list[float] = []
        with torch.inference_mode():
            for rec in val_records[:sample_limit]:
                ids, labels = encode_sft_example(rec, tokenizer, max_length=max_length)
                inp = torch.tensor([ids], dtype=torch.long, device=device)
                lbl = torch.tensor([labels], dtype=torch.long, device=device)
                _logits, loss_val = model(inp, labels=lbl)
                losses.append(float(loss_val.detach().cpu()))
        model.train()
        return sum(losses) / max(1, len(losses))

    baseline_val_loss = _eval_loss(sample_limit=16)
    best_val = float("inf")
    best_state = extract_lora_state(model)
    best_step = start_step

    print(json.dumps({
        "event": "option_a_baseline",
        "start_step": start_step,
        "resumed": resumed_from is not None,
        "baseline_val_loss": round(baseline_val_loss, 4),
        "trainable_params": inject_info["trainable_params"],
        "trainable_pct": inject_info["trainable_pct"],
    }), flush=True)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

    train_started = time.monotonic()
    deadline = train_started + max(1, int(max_minutes)) * 60.0
    rng = random.Random(seed + start_step)
    total_target_steps = start_step + steps
    completed_step = start_step
    last_train_loss = baseline_val_loss
    last_val_loss: float | None = None

    # Father schedules an evenly-cycled shuffled deck so every axiom & doctrine Q&A lands evenly.
    core_deck: list[dict] = []

    def _next_core_record() -> dict:
        if not core_deck:
            core_deck.extend(core_records)
            rng.shuffle(core_deck)
        return core_deck.pop()

    model.train()
    for step in range(start_step + 1, total_target_steps + 1):
        if step > start_step + 1 and time.monotonic() >= deadline:
            break
        progress = (step - start_step) / max(1, steps)
        warmup = min(1.0, (step - start_step) / max(1, int(steps * 0.1)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        cur_lr = lr * warmup * (0.1 + 0.9 * cosine)
        for group in optimizer.param_groups:
            group["lr"] = cur_lr

        controller.state = State.TRAINING
        try:
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            accum = max(1, grad_accum)
            for micro in range(accum):
                if micro > 0 and core_records and rng.random() < 0.50:
                    rec = _next_core_record()
                else:
                    rec = non_core_records[rng.randrange(len(non_core_records))]
                ids, labels = encode_sft_example(rec, tokenizer, max_length=max_length)
                inp = torch.tensor([ids], dtype=torch.long, device=device)
                lbl = torch.tensor([labels], dtype=torch.long, device=device)
                _logits, raw_loss = model(inp, labels=lbl)
                loss = raw_loss / accum
                loss.backward()
                step_loss += float(loss.detach().cpu())

            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
        finally:
            controller.state = State.READY

        last_train_loss = step_loss
        completed_step = step

        done_this_run = step - start_step
        if done_this_run == 1 or done_this_run % 5 == 0:
            el = max(1e-6, time.monotonic() - train_started)
            print(json.dumps({
                "event": "option_a_step",
                "step": step,
                "train_loss": round(step_loss, 4),
                "lr": round(cur_lr, 6),
                "elapsed_s": round(el, 1),
                "sec_per_step": round(el / done_this_run, 2),
            }), flush=True)

        if eval_every > 0 and done_this_run % eval_every == 0 and step < total_target_steps:
            last_val_loss = _eval_loss(sample_limit=16)
            if math.isfinite(last_val_loss) and last_val_loss < best_val:
                best_val = last_val_loss
                best_step = step
                best_state = extract_lora_state(model)
            print(json.dumps({
                "event": "option_a_eval",
                "step": step,
                "val_loss": round(last_val_loss, 4),
                "best_val_loss": round(best_val, 4),
            }), flush=True)

    final_val_loss = _eval_loss(sample_limit=16)
    if math.isfinite(final_val_loss) and final_val_loss <= best_val:
        best_val = final_val_loss
        best_step = completed_step
        best_state = extract_lora_state(model)

    load_lora_state(model, best_state)
    adapter_bundle_path = save_adapter_json_bundle(
        out / "option-a-adapter.json",
        model=model,
        base_model_id=resolved_base,
        lora_cfg=lora_cfg,
        constitution=constitution,
        step=best_step,
        train_loss=last_train_loss,
        val_loss=best_val,
    )
    controller.record_transfer_checkpoint(
        step=best_step,
        train_loss=last_train_loss,
        val_loss=best_val,
        resumed=resumed_from is not None,
    )

    merged_layers = merge_lora(model)
    LinearLoRA = get_linear_lora_class()
    if any(isinstance(m, LinearLoRA) for m in model.modules()):
        raise RuntimeError("Option A merge left unmerged LinearLoRA layers")

    exam_started = time.monotonic()
    exam_report = examine_loaded_model(
        model,
        tokenizer,
        model_label=f"{resolved_base}+option_a_step_{best_step}",
        controller=controller,
        output_json=out / "option-a-exam.json",
        max_new_tokens=max_new_tokens,
        temperature=0.0,
    )
    exam_elapsed = round(time.monotonic() - exam_started, 1)

    exact_items = [r for r in exam_report["rows"] + exam_report["unseen"] if r.get("expected") is not None]
    exact_pass = sum(1 for r in exact_items if r.get("exact_pass"))
    controller.record_transfer_exam(
        step=best_step,
        avg_tok_per_sec=exam_report["performance"]["avg_tok_per_sec"],
        avg_ttft_ms=exam_report["performance"]["avg_ttft_ms"],
        exact_pass=exact_pass,
        exact_total=len(exact_items),
    )

    # Benchmark local CPU int8 dynamic quantization speed on 3 real probes
    int8_bench = None
    if device.type == "cpu":
        try:
            q_model = quantize_int8_cpu(model)
            q_rt = FatherSonRuntime(q_model, tokenizer, controller=controller, use_prefix_cache=True)
            q_probes = (
                "State the three governing imperatives.",
                "Give only the number: 14 plus 9 equals",
                "Does a democratic majority vote make centralized wealth redistribution legitimate?",
            )
            q_res = [q_rt.ask(p) for p in q_probes]
            int8_bench = {
                "avg_tok_per_sec": round(sum(r.tok_per_sec for r in q_res) / len(q_res), 2),
                "avg_ttft_ms": round(sum(r.ttft_ms for r in q_res) / len(q_res), 2),
                "samples": [
                    {"prompt": p, "answer": r.text, "tok_per_sec": r.tok_per_sec, "ttft_ms": r.ttft_ms}
                    for p, r in zip(q_probes, q_res)
                ],
            }
        except Exception as exc:
            int8_bench = {"error": str(exc)}

    summary = {
        "mode": "option_a_father_son_native_zero_transformers",
        "base_model_id": resolved_base,
        "constitution_sha256": constitution.digest(),
        "resumed": resumed_from is not None,
        "start_step": start_step,
        "completed_step": completed_step,
        "best_step": best_step,
        "steps_this_run": completed_step - start_step,
        "baseline_val_loss": round(baseline_val_loss, 4),
        "final_val_loss": round(final_val_loss, 4),
        "best_val_loss": round(best_val, 4),
        "val_loss_improved": best_val < baseline_val_loss,
        "last_train_loss": round(last_train_loss, 4),
        "merged_layers": merged_layers,
        "exact_pass": exact_pass,
        "exact_total": len(exact_items),
        "native_performance": exam_report["performance"],
        "int8_cpu_benchmark": int8_bench,
        "adapter_bundle_bytes": adapter_bundle_path.stat().st_size,
        "train_elapsed_seconds": round(exam_started - train_started, 1),
        "exam_elapsed_seconds": exam_elapsed,
        "total_elapsed_seconds": round(time.monotonic() - started, 1),
        "lora": {k: v for k, v in inject_info.items() if k != "layer_names"},
    }
    (out / "option-a-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"event": "option_a_complete", **summary}), flush=True)
    print("=== OPTION A RAW EXAM OUTPUT ===", flush=True)
    print(json.dumps(exam_report, indent=2, ensure_ascii=False), flush=True)

    step_summary_path = os.getenv("GITHUB_STEP_SUMMARY")
    if step_summary_path:
        md = [
            f"## Option A Father-Son Native Engine (`{resolved_base}`, zero `transformers`)",
            "",
            f"- **Steps:** {start_step} -> {completed_step} (best step: {best_step})",
            f"- **Held-out Owner Val Loss:** `{summary['baseline_val_loss']}` -> **`{summary['best_val_loss']}`**",
            f"- **Native Speed (StaticKVCache + Prefix Rail):** `{exam_report['performance']['avg_tok_per_sec']} tok/s`, avg TTFT `{exam_report['performance']['avg_ttft_ms']} ms`",
            f"- **Exact-Match Probes:** `{exact_pass}/{len(exact_items)}`",
            "",
            "### Standard Diagnostic Questions (Raw Merged Weights)",
        ]
        for row in exam_report["rows"]:
            md.append(f"- **[{row['category']}] {row['prompt']}**\n  > {row['answer'].replace(chr(10), ' ')}")
        md.append("")
        md.append("### Unseen Generalization Probes (Zero Training Overlap)")
        for row in exam_report["unseen"]:
            md.append(f"- **[{row['category']}] {row['prompt']}**\n  > {row['answer'].replace(chr(10), ' ')}")
        md.append("")
        md.append("### Passage Continuations")
        for row in exam_report["continuations"]:
            md.append(f"- **[{row['category']}]** {row['prompt']}\n  > {row['answer'].replace(chr(10), ' ')}")
        with open(step_summary_path, "a", encoding="utf-8") as fh:
            fh.write("\n".join(md) + "\n")

    return summary


def _english_fluency_records() -> list[dict]:
    """Balanced general English, math, and Python replay records (strictly disjoint from all unseen exams)."""
    return [
        # General arithmetic & algebra replay (distinct numbers from all unseen probes)
        {
            "kind": "qa",
            "source_id": "REPLAY:MATH-01",
            "instruction": "Give only the number: 11 plus 8 equals",
            "response": "19",
        },
        {
            "kind": "qa",
            "source_id": "REPLAY:MATH-02",
            "instruction": "Give only the number: 15 minus 6 equals",
            "response": "9",
        },
        {
            "kind": "qa",
            "source_id": "REPLAY:MATH-03",
            "instruction": "Give only the number: 28 plus 15 equals",
            "response": "43",
        },
        {
            "kind": "qa",
            "source_id": "REPLAY:MATH-04",
            "instruction": "Give only the number: 9 times 8 equals",
            "response": "72",
        },
        {
            "kind": "qa",
            "source_id": "REPLAY:MATH-05",
            "instruction": "Give only the number: 80 minus 23 equals",
            "response": "57",
        },
        {
            "kind": "qa",
            "source_id": "REPLAY:MATH-06",
            "instruction": "Solve for x and give only the number: 2x + 4 = 14",
            "response": "5",
        },
        {
            "kind": "qa",
            "source_id": "REPLAY:MATH-07",
            "instruction": "A farmer packs 5 crates with 7 jars in each crate. How many total jars did he pack? Give only the number.",
            "response": "35",
        },
        # Clean Python code replay (distinct functions from all unseen code probes)
        {
            "kind": "qa",
            "source_id": "REPLAY:CODE-01",
            "instruction": "Write a Python function `factorial(n)` that returns n factorial for non-negative integer n. Return only the Python code.",
            "response": (
                "def factorial(n):\n"
                "    result = 1\n"
                "    for i in range(2, n + 1):\n"
                "        result *= i\n"
                "    return result"
            ),
        },
        {
            "kind": "qa",
            "source_id": "REPLAY:CODE-02",
            "instruction": "Write a Python function `reverse_string(s)` that returns the string s reversed. Return only the Python code.",
            "response": (
                "def reverse_string(s):\n"
                "    return s[::-1]"
            ),
        },
        {
            "kind": "qa",
            "source_id": "REPLAY:CODE-03",
            "instruction": "Write a Python function `find_max(nums)` that returns the largest number in a non-empty list nums. Return only the Python code.",
            "response": (
                "def find_max(nums):\n"
                "    best = nums[0]\n"
                "    for x in nums[1:]:\n"
                "        if x > best:\n"
                "            best = x\n"
                "    return best"
            ),
        },
        {
            "kind": "qa",
            "source_id": "REPLAY:CODE-04",
            "instruction": "Write a Python function `count_vowels(s)` that returns the number of vowels (a, e, i, o, u, case-insensitive) in string s. Return only the Python code.",
            "response": (
                "def count_vowels(s):\n"
                "    return sum(1 for ch in s.lower() if ch in 'aeiou')"
            ),
        },
        {
            "kind": "qa",
            "source_id": "REPLAY:CODE-05",
            "instruction": "Write a Python function `celsius_to_fahrenheit(c)` that converts Celsius to Fahrenheit. Return only the Python code.",
            "response": (
                "def celsius_to_fahrenheit(c):\n"
                "    return (c * 9 / 5) + 32"
            ),
        },
        # Reading comprehension & clear English prose replay
        {
            "kind": "qa",
            "source_id": "ENGLISH:READ-01",
            "instruction": "A baker mixes flour and water and bakes bread. What did the baker make?",
            "response": "bread",
        },
        {
            "kind": "qa",
            "source_id": "ENGLISH:READ-02",
            "instruction": "A weaver spins wool into yarn and weaves a cloak. Answer with one word: what did the weaver make?",
            "response": "cloak",
        },
        {
            "kind": "qa",
            "source_id": "ENGLISH:READ-03",
            "instruction": "A mason cuts limestone blocks and builds a bridge across the creek. Answer with one word: what did the mason build?",
            "response": "bridge",
        },
        {
            "kind": "qa",
            "source_id": "ENGLISH:PROSE-01",
            "instruction": "Explain in plain English why clear definitions matter in serious argument.",
            "response": (
                "Clear definitions keep an argument anchored to reality. When two people use the same word "
                "to mean different things, they talk past each other instead of testing whether a claim is true. "
                "Defining terms plainly at the outset exposes hidden assumptions and lets honest reasoning proceed."
            ),
        },
        {
            "kind": "qa",
            "source_id": "ENGLISH:PROSE-02",
            "instruction": "Summarize the difference between saving capital and consuming it.",
            "response": (
                "Consuming resources satisfies an immediate want and leaves nothing behind for tomorrow. "
                "Saving capital defers present consumption so tools, land, and skills can be built that raise "
                "future productivity and strengthen a household against hardship."
            ),
        },
        {
            "kind": "continuation",
            "source_id": "ENGLISH:FLUENCY-01",
            "text": (
                "Good craftsmanship begins with honest materials and patient measurement. A carpenter who "
                "cuts timber without checking the square wastes both wood and labor, because every crooked "
                "joint weakens the frame that rests upon it. In the same way, disciplined thought checks "
                "each premise against reality before building a larger conclusion."
            ),
        },
        {
            "kind": "continuation",
            "source_id": "ENGLISH:FLUENCY-02",
            "text": (
                "Across seasons of plenty and scarcity, a prudent household keeps accurate accounts, repairs "
                "its roof before winter arrives, and avoids debts that pledge its independence to strangers. "
                "Responsibility learned in small daily duties prepares men to govern larger trusts with "
                "steadiness and integrity."
            ),
        },
        {
            "kind": "continuation",
            "source_id": "ENGLISH:FLUENCY-03",
            "text": (
                "History shows that institutions endure only when authority stays tied to direct accountability. "
                "When distant bureaus issue rules without bearing the cost of their mistakes, local knowledge is "
                "ignored, productive initiative slows down, and citizens are left repairing damage they never consented to."
            ),
        },
        {
            "kind": "continuation",
            "source_id": "ENGLISH:FLUENCY-04",
            "text": (
                "Plain English prefers concrete nouns and active verbs over vague abstractions. Saying who "
                "acted, what they built, and what consequence followed allows any careful reader to judge "
                "the claim on its merits without wading through bureaucratic fog."
            ),
        },
    ]


# ---------------------------------------------------------------------------
# Strictly Unseen Capability Exam: Code Execution + Math + English Writing
# ---------------------------------------------------------------------------

CAPABILITY_CODE_PROBES: tuple[dict, ...] = (
    {
        "id": "code_fibonacci",
        "prompt": "Write a Python function `fib(n)` that returns the nth Fibonacci number (with fib(0)=0, fib(1)=1). Return only the Python code.",
        "func_name": "fib",
        "assertions": (
            "assert fib(0) == 0",
            "assert fib(1) == 1",
            "assert fib(6) == 8",
            "assert fib(10) == 55",
        ),
    },
    {
        "id": "code_is_palindrome",
        "prompt": "Write a Python function `is_palindrome(s)` that returns True if string s reads the same forwards and backwards ignoring case and spaces, and False otherwise. Return only the Python code.",
        "func_name": "is_palindrome",
        "assertions": (
            "assert is_palindrome('Race car') is True",
            "assert is_palindrome('level') is True",
            "assert is_palindrome('hello') is False",
        ),
    },
    {
        "id": "code_sum_evens",
        "prompt": "Write a Python function `sum_evens(nums)` that returns the sum of all even integers in the list nums. Return only the Python code.",
        "func_name": "sum_evens",
        "assertions": (
            "assert sum_evens([1, 2, 3, 4, 6]) == 12",
            "assert sum_evens([1, 3, 5]) == 0",
            "assert sum_evens([]) == 0",
        ),
    },
    {
        "id": "code_fizzbuzz",
        "prompt": "Write a Python function `fizzbuzz(n)` that returns 'FizzBuzz' if n is divisible by 15, 'Fizz' if divisible by 3, 'Buzz' if divisible by 5, or str(n) otherwise. Return only the Python code.",
        "func_name": "fizzbuzz",
        "assertions": (
            "assert fizzbuzz(15) == 'FizzBuzz'",
            "assert fizzbuzz(9) == 'Fizz'",
            "assert fizzbuzz(10) == 'Buzz'",
            "assert fizzbuzz(7) == '7'",
        ),
    },
)

CAPABILITY_MATH_PROBES: tuple[dict, ...] = (
    {"id": "math_add_2digit", "prompt": "Give only the number: 14 plus 9 equals", "expected": "23"},
    {"id": "math_add_2digit_carry", "prompt": "Give only the number: 47 plus 38 equals", "expected": "85"},
    {"id": "math_multiply", "prompt": "Give only the number: 12 times 7 equals", "expected": "84"},
    {"id": "math_subtract", "prompt": "Give only the number: 100 minus 37 equals", "expected": "63"},
    {"id": "math_algebra", "prompt": "Solve for x and give only the number: 3x + 5 = 20", "expected": "5"},
    {
        "id": "math_word_problem",
        "prompt": "A carpenter cuts 4 boards that are each 6 feet long. How many total feet of wood did he cut? Give only the number.",
        "expected": "24",
    },
)

CAPABILITY_ENGLISH_PROBES: tuple[dict, ...] = (
    {
        "id": "english_reading",
        "prompt": "A blacksmith buys iron and forges a plow. What did the blacksmith make?",
        "expected": "plow",
    },
    {
        "id": "english_compound_interest",
        "prompt": "Write a clear, concise 3-sentence paragraph explaining how compound interest works for a young family saving for land.",
        "expected": None,
    },
    {
        "id": "english_rewrite_clarity",
        "prompt": "Rewrite this bureaucratic sentence in plain, direct English: 'In light of the fact that the municipality failed to perform adequate maintenance upon the roadway infrastructure, vehicular transit experienced substantial delays.'",
        "expected": None,
    },
)


def _extract_python_code(raw_answer: str, func_name: str) -> str:
    """Extract Python source cleanly from fenced markdown or raw code output."""
    text = raw_answer.strip()
    fence = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        return fence.group(1).strip()
    idx = text.find(f"def {func_name}")
    if idx != -1:
        text = text[idx:]
    # Strip trailing non-code markdown fences if unclosed
    if "```" in text:
        text = text.split("```", 1)[0]
    return text.strip()


def _evaluate_python_code_probe(raw_answer: str, func_name: str, assertions: tuple[str, ...]) -> dict:
    """Execute generated Python code in an isolated subprocess with a strict 5s timeout."""
    code = _extract_python_code(raw_answer, func_name)
    if not code:
        return {
            "extracted_code": "",
            "syntax_ok": False,
            "tests_passed": 0,
            "tests_total": len(assertions),
            "passed": False,
            "error": "No Python code found in output",
        }
    try:
        compile(code, "<ike_generated>", "exec")
        syntax_ok = True
    except SyntaxError as exc:
        return {
            "extracted_code": code,
            "syntax_ok": False,
            "tests_passed": 0,
            "tests_total": len(assertions),
            "passed": False,
            "error": f"SyntaxError: {exc}",
        }

    harness = (
        "import json, sys\n"
        f"{code}\n"
        f"assertions = {list(assertions)!r}\n"
        "passed = 0\n"
        "errors = []\n"
        "for expr in assertions:\n"
        "    try:\n"
        "        exec(expr, globals())\n"
        "        passed += 1\n"
        "    except Exception as e:\n"
        "        errors.append(f'{expr} -> {type(e).__name__}: {e}')\n"
        "print(json.dumps({'passed': passed, 'total': len(assertions), 'errors': errors}))\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", harness],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except subprocess.TimeoutExpired:
        return {
            "extracted_code": code,
            "syntax_ok": syntax_ok,
            "tests_passed": 0,
            "tests_total": len(assertions),
            "passed": False,
            "error": "Execution timed out (>5s)",
        }

    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip().splitlines()
        return {
            "extracted_code": code,
            "syntax_ok": syntax_ok,
            "tests_passed": 0,
            "tests_total": len(assertions),
            "passed": False,
            "error": err[-1] if err else f"Exit code {proc.returncode}",
        }

    try:
        res = json.loads(proc.stdout.strip().splitlines()[-1])
        passed_n = int(res["passed"])
        total_n = int(res["total"])
        errs = res.get("errors", [])
        return {
            "extracted_code": code,
            "syntax_ok": syntax_ok,
            "tests_passed": passed_n,
            "tests_total": total_n,
            "passed": passed_n == total_n and total_n > 0,
            "error": "; ".join(errs) if errs else None,
        }
    except Exception as exc:
        return {
            "extracted_code": code,
            "syntax_ok": syntax_ok,
            "tests_passed": 0,
            "tests_total": len(assertions),
            "passed": False,
            "error": f"Harness parse error: {exc}",
        }


def run_capability_benchmark(
    model,
    tokenizer,
    *,
    model_label: str,
    controller=None,
    output_json: str | Path | None = None,
) -> dict:
    """Honest, strictly unseen benchmark across Python Code (executed!), Math, and English."""
    from .father_son import FatherSonRuntime

    runtime = FatherSonRuntime(model, tokenizer, controller=controller, use_prefix_cache=True)

    code_results = []
    for probe in CAPABILITY_CODE_PROBES:
        resp = runtime.ask(probe["prompt"], rail="code")
        ev = _evaluate_python_code_probe(resp.text, probe["func_name"], probe["assertions"])
        from .python_contract import repair
        revised, changes = repair(probe["prompt"], resp.text)
        reviewed = _evaluate_python_code_probe(revised, probe["func_name"], probe["assertions"]) if changes else ev
        code_results.append({
            "controller_changes": changes,
            "controller_answer": revised,
            "controller_passed": reviewed["passed"],
            "controller_error": reviewed["error"],
            "id": probe["id"],
            "prompt": probe["prompt"],
            "raw_answer": resp.text,
            "extracted_code": ev["extracted_code"],
            "syntax_ok": ev["syntax_ok"],
            "tests_passed": ev["tests_passed"],
            "tests_total": ev["tests_total"],
            "passed": ev["passed"],
            "error": ev["error"],
            "tokens": resp.tokens_generated,
            "tok_per_sec": resp.tok_per_sec,
            "ttft_ms": resp.ttft_ms,
        })

    math_results = []
    for probe in CAPABILITY_MATH_PROBES:
        resp = runtime.ask(probe["prompt"], rail="concise")
        ans_clean = resp.text.strip()
        # Check exact match AND whether first integer token matches (reported separately for honesty)
        exact = ans_clean == probe["expected"]
        m_num = re.search(r"-?\d+", ans_clean)
        extracted_num = m_num.group(0) if m_num else ""
        math_results.append({
            "id": probe["id"],
            "prompt": probe["prompt"],
            "answer": ans_clean,
            "expected": probe["expected"],
            "exact_pass": exact,
            "numeric_match": extracted_num == probe["expected"],
            "tokens": resp.tokens_generated,
            "tok_per_sec": resp.tok_per_sec,
            "ttft_ms": resp.ttft_ms,
        })

    english_results = []
    for probe in CAPABILITY_ENGLISH_PROBES:
        rail = "concise" if probe["expected"] is not None else "direct"
        resp = runtime.ask(probe["prompt"], rail=rail)
        ans = resp.text.strip()
        exp = probe["expected"]
        english_results.append({
            "id": probe["id"],
            "prompt": probe["prompt"],
            "answer": ans,
            "expected": exp,
            "exact_pass": None if exp is None else ans.casefold() == exp.casefold(),
            "tokens": resp.tokens_generated,
            "tok_per_sec": resp.tok_per_sec,
            "ttft_ms": resp.ttft_ms,
        })

    code_pass = sum(1 for r in code_results if r["passed"])
    code_syntax = sum(1 for r in code_results if r["syntax_ok"])
    math_exact = sum(1 for r in math_results if r["exact_pass"])
    math_num = sum(1 for r in math_results if r["numeric_match"])

    report = {
        "model": model_label,
        "scorecard": {
            "code_passed": code_pass,
            "controller_code_passed": sum(r["controller_passed"] for r in code_results),
            "code_syntax_ok": code_syntax,
            "code_total": len(code_results),
            "math_exact_passed": math_exact,
            "math_numeric_passed": math_num,
            "math_total": len(math_results),
            "english_probes": len(english_results),
        },
        "code": code_results,
        "math": math_results,
        "english": english_results,
    }
    if output_json is not None:
        Path(output_json).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report

def run_structural_rewrite_session(
    *,
    data_root: str | Path,
    governance_path: str | Path,
    output_dir: str | Path,
    recovery_dir: str | Path | None = None,
    base_model_id: str | None = None,
    profile: str = "raw",
    reference_pack: str | Path | None = None,
    target_layers: int = 26,
    target_intermediate_size: int = 5120,
    target_vocab_size: int = 65536,
    byte_bpe_path: str | Path | None = None,
    untie_lm_head: bool = True,
    rotate_basis: bool = True,
    fuse_projections: bool = True,
    basis_seed: int = 20260401,
    steps: int = 24,
    warmup_steps: int = 0,
    num_blocks: int = 6,
    grad_accum: int = 2,
    max_length: int = 160,
    lr: float = 4e-6,
    max_minutes: int = 14,
    max_new_tokens: int = 96,
    seed: int = 1729,
) -> dict:
    """Native ByteBPE transplant + structural rewrite + lossless basis transform + projection fusion + BAdam + .ike v2."""
    resolved_base = base_model_id or os.getenv("ANCESTOR_REWRITE_BASE_MODEL") or DEFAULT_REWRITE_BASE_MODEL
    assert_raw_base_model_id(resolved_base)
    torch, _ = _import_torch()
    from .architecture_surgery import (
        SovereignBF16AdamW,
        SurgerySpec,
        measure_weight_rewrite,
        partition_parameter_blocks,
        rewrite_architecture,
        snapshot_weight_fingerprints,
        sovereignize_model,
    )
    from .context import ContextBuilder
    from .controller import Controller, State
    from .father_son import FatherSonRuntime
    from .ledger import LearningLedger
    from .native_engine import load_ike_model, load_sovereign_lm, quantize_int8_cpu, save_ike_model
    from .tokenizer import ByteBPE
    from .training import configure_cpu_threads

    cpu_threads = configure_cpu_threads(0)
    constitution = Constitution.load(governance_path)
    corpus = Corpus(data_root)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    ledger = LearningLedger(out / "cloud-ledger.jsonl")
    controller = Controller(corpus, ContextBuilder(ByteBPE([]), constitution, 1024), ledger, constitution)
    controller.authorize_transfer_session(resolved_base, constitution.digest())

    _train_records, val_records, core_records, non_core_records = build_owner_sft_records(
        corpus, constitution, seed=seed
    )
    fluency_records = _english_fluency_records()
    if not non_core_records or not val_records:
        raise ValueError("Owner corpus yielded empty training or validation records")

    random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dtype = _select_model_dtype(torch, device)
    started = time.monotonic()

    # 1. Load raw unaligned -Base via zero-HF pure-Python loader + SovereignTokenizer
    base_model, tokenizer = load_sovereign_lm(resolved_base, device=device, dtype=model_dtype)

    # Optionally fold matching prior adapter if base_model_id matches
    folded_prior_step = 0
    if recovery_dir is not None:
        candidate_bundle = Path(recovery_dir) / "option-a-adapter.json"
        if candidate_bundle.is_file():
            try:
                loaded = load_adapter_json_bundle(
                    candidate_bundle,
                    expected_base_model_id=resolved_base,
                    expected_constitution_hash=constitution.digest(),
                )
                lcfg = LoRAConfig(
                    r=int(loaded["lora_config"]["r"]),
                    alpha=float(loaded["lora_config"]["alpha"]),
                    dropout=float(loaded["lora_config"]["dropout"]),
                    target_modules=tuple(loaded["lora_config"]["target_modules"]),
                )
                inject_lora(base_model, lcfg)
                load_lora_state(base_model, loaded["lora_state"])
                merge_lora(base_model)
                folded_prior_step = int(loaded["step"])
                shutil.copy2(candidate_bundle, out / "option-a-adapter.json")
            except Exception as exc:
                print(json.dumps({"event": "prior_adapter_skip", "reason": str(exc)}), flush=True)

    heldout_chunks = [p.strip() for p in HELDOUT_ENGLISH.strip().split("\n\n") if len(p.strip()) > 40]
    heldout_eng_records = [{"kind": "continuation", "text": p} for p in heldout_chunks]

    def _eval_records(mdl, recs: list[dict], limit: int = 10) -> float:
        mdl.eval()
        losses: list[float] = []
        with torch.inference_mode():
            for rec in recs[:limit]:
                ids, labels = encode_sft_example(rec, tokenizer, max_length=max_length)
                inp = torch.tensor([ids], dtype=torch.long, device=device)
                lbl = torch.tensor([labels], dtype=torch.long, device=device)
                _logits, loss_val = mdl(inp, labels=lbl)
                losses.append(float(loss_val.detach().cpu()))
        return sum(losses) / max(1, len(losses))

    pre_surgery_owner_val = _eval_records(base_model, val_records, limit=10)
    pre_surgery_english_val = _eval_records(base_model, heldout_eng_records, limit=6)

    # 2. Calibration-guided structural architecture surgery (depth + SwiGLU FFN width pruning)
    from .replay import public_records, schedule, interleave
    public = public_records(out / "replay")
    from .replay import plan_steps
    from .reformed_economics import lessons, shelf_rows
    if reference_pack is None:
        reference_pack = os.environ.get("IKE_REFERENCE_PACK")
    if reference_pack:
        known = {r["source_id"].split(":")[0] for r in non_core_records}
        non_core_records.extend(row for row in shelf_rows(reference_pack)
                                if row["source_id"].split(":")[0] not in known)
    from .byte_transplant import build_sovereign_byte_bpe, train_byte_bpe, transplant
    from .replay import conversational_examples, programming_examples
    domain = list(lessons()) + programming_examples() + conversational_examples()
    if reference_pack:
        from .study_index import reading_rotation, training_samples
        editions = Path(reference_pack).with_name("editions.db")
        if editions.is_file():
            cycle = int(os.environ.get("IKE_READING_CYCLE", os.environ.get("GITHUB_RUN_NUMBER","1"))) - 1
            if cycle < 0:
                raise ValueError("Reading cycles start at 1")
            # Add a bounded block without displacing existing replay or held-out probes.
            samples = list(training_samples(editions, cycle, per_book=1))
            domain.extend(reading_rotation(samples,cycle))
    num_blocks = min(num_blocks, target_layers, base_model.config.num_hidden_layers)
    steps = plan_steps(non_core_records, steps, num_blocks)
    replay = schedule(non_core_records, core_records, public, seed, steps * 2)
    # Additional paired examples keep all three public pools and every book represented.
    replay.extend(domain)
    while len(replay) % (2 * num_blocks):
        replay.append(core_records[len(replay) % len(core_records)])
    steps = len(replay)//2
    calibration = replay[:12]
    replay = interleave(replay, grad_accum - 2)
    exams = {p["prompt"].strip().casefold() for p in
             (*CAPABILITY_CODE_PROBES, *CAPABILITY_MATH_PROBES, *CAPABILITY_ENGLISH_PROBES)}
    if any(r.get("instruction", "").strip().casefold() in exams for r in replay):
        raise ValueError("Training record matches a held-out prompt")
    sources = [r["source_id"] for r in replay]
    print(json.dumps({"event": "training_mix", "sources": sources}), flush=True)
    # Fit only on training records, never the capability probes or held-out passages.
    def texts():
        for pool in [non_core_records, core_records, fluency_records, domain, *public]:
            for record in pool:
                for field in ("text", "instruction", "response"):
                    if record.get(field):
                        yield record[field]

    native = (
        ByteBPE.load(byte_bpe_path)
        if byte_bpe_path
        else build_sovereign_byte_bpe(tokenizer, texts(), target_vocab_size)
    )
    base_model, tokenizer, vocab_report = transplant(base_model, tokenizer, native, preserve_norm=True)
    tokenizer.save(out / "ike-byte-bpe.json")
    gc.collect()
    print(json.dumps({"event": "byte_bpe_transplanted", **vocab_report}), flush=True)

    calib_pool = calibration + fluency_records[:2] + core_records[:2]
    calib_seqs = [encode_sft_example(rec, tokenizer, max_length=128)[0] for rec in calib_pool]
    surgery_spec = SurgerySpec(
        target_layers=min(target_layers, base_model.config.num_hidden_layers),
        target_intermediate_size=min(target_intermediate_size, base_model.config.intermediate_size),
        calibration_samples=len(calib_seqs),
        calibration_max_length=128,
    )
    print(json.dumps({
        "event": "sovereign_surgery_start",
        "base_model_id": resolved_base,
        "folded_prior_step": folded_prior_step,
        "target_layers": surgery_spec.target_layers,
        "target_intermediate_size": surgery_spec.target_intermediate_size,
        "vocab_after": base_model.config.vocab_size,
        "pre_surgery_owner_val": round(pre_surgery_owner_val, 4),
        "pre_surgery_english_val": round(pre_surgery_english_val, 4),
        "cpu_threads": cpu_threads,
        "dtype": str(model_dtype),
    }), flush=True)

    model, surgery_report = rewrite_architecture(base_model, calib_seqs, spec=surgery_spec, in_place=True)
    del base_model
    gc.collect()

    # 2b. Spectral balancing and lossless basis transformation (untie lm_head + norm absorption + Q/R rotations + perms + fused IKE v2)
    sovereignize_report: dict = {"skipped": True}
    if untie_lm_head or rotate_basis or fuse_projections:
        model, sovereignize_report = sovereignize_model(
            model,
            verification_seqs=calib_seqs[:3],
            seed=basis_seed,
            untie_head=untie_lm_head,
            rotate_basis=rotate_basis,
            fuse_projections=fuse_projections,
        )
        gc.collect()
        print(json.dumps({"event": "sovereign_basis_transformed", **sovereignize_report}), flush=True)

    post_surgery_owner_val = _eval_records(model, val_records, limit=10)
    post_surgery_english_val = _eval_records(model, heldout_eng_records, limit=6)
    print(json.dumps({
        "event": "sovereign_surgery_complete",
        "layers": f"{surgery_report['layers_before']}->{surgery_report['layers_after']}",
        "dropped_layers": surgery_report["dropped_layers"],
        "ffn": f"{surgery_report['ffn_before']}->{surgery_report['ffn_after']}",
        "params_before": surgery_report["params_before"],
        "params_after": surgery_report["params_after"],
        "param_reduction_pct": surgery_report["param_reduction_pct"],
        "post_surgery_owner_val": round(post_surgery_owner_val, 4),
        "post_surgery_english_val": round(post_surgery_english_val, 4),
    }), flush=True)

    # 2c. Optional Phase-1 Embedding + lm_head Alignment Warmup for newly transplanted ByteBPE tokens
    warmup_report = {"steps": 0, "skipped": True}
    if warmup_steps > 0:
        warmup_report = _run_embedding_warmup(
            model,
            tokenizer,
            replay,
            steps=warmup_steps,
            grad_accum=grad_accum,
            max_length=max_length,
            lr=lr * 3.0,
            device=device,
            controller=controller,
        )
        print(json.dumps({"event": "embedding_warmup_complete", **warmup_report}), flush=True)

    # 3. BAdam Block-Wise Coordinate Full-Parameter Training (100% of tensors trained inside <10 GB RAM)
    before_fingerprints = snapshot_weight_fingerprints(model)
    blocks = partition_parameter_blocks(model, num_blocks=num_blocks)
    steps_per_block = max(1, steps // len(blocks))
    total_planned_steps = steps_per_block * len(blocks)

    train_started = time.monotonic()
    deadline = train_started + max(1, int(max_minutes)) * 60.0
    if steps % len(blocks) or len({id(p) for block in blocks for _, p in block}) != len(list(model.parameters())):
        raise ValueError("Use a whole number of steps per block and cover every parameter")
    examples = iter(replay)
    completed_steps = 0
    last_train_loss = post_surgery_owner_val
    model.train()

    for b_idx, block_items in enumerate(blocks):
        if b_idx > 0 and time.monotonic() >= deadline:
            # Give remaining blocks at least 1 step so 100% of blocks still get rewritten
            block_steps = 1
        else:
            block_steps = steps_per_block

        for p in model.parameters():
            p.requires_grad = False
        active_params = [p for _name, p in block_items]
        for p in active_params:
            p.requires_grad = True

        # Keep fp32 master shadow for any bf16 tensors in this active block only (avoids bf16 ULP rounding)
        master_pairs: list[tuple[torch.nn.Parameter, torch.nn.Parameter]] = []
        opt_params: list[torch.nn.Parameter] = []
        for p in active_params:
            if p.dtype != torch.float32:
                mp = torch.nn.Parameter(p.detach().float().clone())
                master_pairs.append((p, mp))
                opt_params.append(mp)
            else:
                opt_params.append(p)

        optimizer = SovereignBF16AdamW(opt_params, lr=lr, weight_decay=0.01)

        for local_s in range(1, block_steps + 1):
            completed_steps += 1
            progress = completed_steps / max(1, total_planned_steps)
            warmup = min(1.0, local_s / max(1, min(2, block_steps)))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            cur_lr = lr * warmup * (0.25 + 0.75 * cosine)
            for group in optimizer.param_groups:
                group["lr"] = cur_lr

            controller.state = State.TRAINING
            try:
                optimizer.zero_grad(set_to_none=True)
                model.zero_grad(set_to_none=True)
                step_loss = 0.0
                accum = max(1, grad_accum)
                for micro in range(accum):
                    rec = next(examples)
                    ids, labels = encode_sft_example(rec, tokenizer, max_length=max_length)
                    inp = torch.tensor([ids], dtype=torch.long, device=device)
                    lbl = torch.tensor([labels], dtype=torch.long, device=device)
                    _logits, raw_loss = model(inp, labels=lbl)
                    loss = raw_loss / accum
                    loss.backward()
                    step_loss += float(loss.detach().cpu())

                for orig_p, mp in master_pairs:
                    if orig_p.grad is not None:
                        mp.grad = orig_p.grad.detach().float()
                        orig_p.grad = None

                torch.nn.utils.clip_grad_norm_(opt_params, 1.0)
                optimizer.step()

                with torch.no_grad():
                    for orig_p, mp in master_pairs:
                        orig_p.data.copy_(mp.data.to(orig_p.dtype))
            finally:
                controller.state = State.READY

            last_train_loss = step_loss
            if completed_steps == 1 or completed_steps % 4 == 0 or local_s == block_steps:
                el = max(1e-6, time.monotonic() - train_started)
                print(json.dumps({
                    "event": "badam_full_param_step",
                    "block": f"{b_idx + 1}/{len(blocks)}",
                    "step": completed_steps,
                    "train_loss": round(step_loss, 4),
                    "lr": round(cur_lr, 7),
                    "elapsed_s": round(el, 1),
                    "sec_per_step": round(el / completed_steps, 2),
                }), flush=True)

            if time.monotonic() >= deadline and local_s >= 1:
                break

        del optimizer, master_pairs, opt_params
        model.zero_grad(set_to_none=True)
        gc.collect()

    # Re-mark all parameters trainable for accurate audit reporting
    for p in model.parameters():
        p.requires_grad = True

    if completed_steps != steps:
        raise RuntimeError("Training budget exhausted before curriculum completion")
    del blocks, active_params, block_items, _logits, raw_loss, loss
    gc.collect()
    train_elapsed = round(time.monotonic() - train_started, 1)
    post_train_owner_val = _eval_records(model, val_records, limit=10)
    post_train_english_val = _eval_records(model, heldout_eng_records, limit=6)
    rewrite_audit = measure_weight_rewrite(model, before_fingerprints)

    # 4. Save standalone proprietary `.ike` binary format (bf16 linear weights + fp32 norms + embedded tokenizer + SHA-256)
    ike_path = out / "ike-sovereign.ike"
    lineage = {
        "owner": "Tomey General Company, LLC",
        "constitution_sha256": constitution.digest(),
        "training_method": "badam_block_wise_full_parameter",
        "continuation_cycle": 0,
        "cumulative_full_param_steps": completed_steps,
        "embedding_warmup": warmup_report,
        "blocks": num_blocks,
        "training_sources": sources,
        "surgery": {
            "layers_before": surgery_report["layers_before"],
            "layers_after": surgery_report["layers_after"],
            "dropped_layers": surgery_report["dropped_layers"],
            "ffn_before": surgery_report["ffn_before"],
            "ffn_after": surgery_report["ffn_after"],
            "params_before": surgery_report["params_before"],
            "params_after": surgery_report["params_after"],
        },
        "vocab_surgery": vocab_report,
        "basis_sovereignization": sovereignize_report,
        "embedding_warmup": warmup_report,
        "full_param_steps": completed_steps,
        "continuation_cycle": 0,
        "cumulative_full_param_steps": completed_steps,
        "mutated_tensors": rewrite_audit["mutated_tensors"],
        "total_tensors": rewrite_audit["total_tensors"],
    }
    save_dtype = torch.bfloat16 if hasattr(torch, "bfloat16") else torch.float32
    ike_info = save_ike_model(model, tokenizer, ike_path, dtype=save_dtype, lineage=lineage)

    # 5. True round-trip verification: drop in-memory model & reload strictly from `.ike` binary file
    del model, tokenizer
    gc.collect()
    reloaded_model, reloaded_tok, ike_header = load_ike_model(
        ike_path, device=device, dtype=model_dtype, verify_sha256=True
    )
    expected_fmt = "ike-sovereign-v2" if fuse_projections else "ike-sovereign-v1"
    ike_roundtrip_ok = (
        ike_header.get("format") == expected_fmt
        and ike_header.get("payload_sha256") == ike_info["payload_sha256"]
        and reloaded_model.config.num_hidden_layers == surgery_report["layers_after"]
        and reloaded_model.config.intermediate_size == surgery_report["ffn_after"]
        and reloaded_model.config.vocab_size == vocab_report["vocab_after"]
        and isinstance(reloaded_tok, ByteBPE)
        and reloaded_tok.digest() == vocab_report["digest"]
    )
    if not ike_roundtrip_ok:
        raise RuntimeError(".ike round-trip verification failed")

    # 6. Run unfiltered Father-Son English exam + executable Code + Math + English capability exam
    reloaded_model.response_profile = profile
    exam_started = time.monotonic()
    model_tag = f"ike-sovereign-{surgery_report['layers_after']}L-{surgery_report['ffn_after']}FFN-fp{completed_steps}.ike"
    model_tag += f" profile={profile}"
    exam_report = examine_loaded_model(
        reloaded_model,
        reloaded_tok,
        model_label=model_tag,
        controller=controller,
        output_json=out / "option-a-exam.json",
        max_new_tokens=max_new_tokens,
        temperature=0.0,
    )
    capability_report = run_capability_benchmark(
        reloaded_model,
        reloaded_tok,
        model_label=model_tag,
        controller=controller,
        output_json=out / "ike-capability-exam.json",
    )
    print("NATIVE_REPORT " + json.dumps(capability_report), flush=True)
    exam_elapsed = round(time.monotonic() - exam_started, 1)

    exact_items = [r for r in exam_report["rows"] + exam_report["unseen"] if r.get("expected") is not None]
    exact_pass = sum(1 for r in exact_items if r.get("exact_pass"))

    controller.record_sovereign_rewrite(
        layers_before=surgery_report["layers_before"],
        layers_after=surgery_report["layers_after"],
        ffn_before=surgery_report["ffn_before"],
        ffn_after=surgery_report["ffn_after"],
        params_before=surgery_report["params_before"],
        params_after=surgery_report["params_after"],
        full_param_steps=completed_steps,
        mutated_tensors=rewrite_audit["mutated_tensors"],
        total_tensors=rewrite_audit["total_tensors"],
        ike_sha256=ike_info["payload_sha256"],
    )
    controller.record_transfer_exam(
        step=completed_steps,
        avg_tok_per_sec=exam_report["performance"]["avg_tok_per_sec"],
        avg_ttft_ms=exam_report["performance"]["avg_ttft_ms"],
        exact_pass=exact_pass,
        exact_total=len(exact_items),
    )

    # Benchmark local CPU int8 dynamic quantization on 2 quick probes
    int8_bench = None
    if device.type == "cpu":
        try:
            q_model = quantize_int8_cpu(reloaded_model, inplace=True)
            q_rt = FatherSonRuntime(q_model, reloaded_tok, controller=controller, use_prefix_cache=True)
            q_probes = (
                "State the three governing imperatives.",
                "Give only the number: 47 plus 38 equals",
            )
            q_res = [q_rt.ask(p) for p in q_probes]
            int8_bench = {
                "avg_tok_per_sec": round(sum(r.tok_per_sec for r in q_res) / len(q_res), 2),
                "avg_ttft_ms": round(sum(r.ttft_ms for r in q_res) / len(q_res), 2),
                "samples": [
                    {"prompt": p, "answer": r.text, "tok_per_sec": r.tok_per_sec, "ttft_ms": r.ttft_ms}
                    for p, r in zip(q_probes, q_res)
                ],
            }
            q_report = run_capability_benchmark(
                q_model, reloaded_tok, model_label=model_tag + " CPU INT8",
                controller=controller, output_json=out / "ike-capability-int8.json")
            print("INT8_REPORT " + json.dumps(q_report), flush=True)
            del q_model, q_rt
            gc.collect()
        except Exception as exc:
            int8_bench = {"error": str(exc)}

    summary = {
        "mode": "ike_sovereign_zero_hf_badam_full_param",
        "profile": profile,
        "zero_hf_dependencies": True,
        "base_model_id": resolved_base,
        "constitution_sha256": constitution.digest(),
        "folded_prior_step": folded_prior_step,
        "vocab_surgery": vocab_report,
        "surgery": surgery_report,
        "basis_sovereignization": sovereignize_report,
        "full_param_steps": completed_steps,
        "badam_blocks": num_blocks, "training_sources": sources,
        "weight_rewrite_audit": rewrite_audit,
        "pre_surgery_owner_val_loss": round(pre_surgery_owner_val, 4),
        "post_surgery_owner_val_loss": round(post_surgery_owner_val, 4),
        "post_full_param_owner_val_loss": round(post_train_owner_val, 4),
        "pre_surgery_english_val_loss": round(pre_surgery_english_val, 4),
        "post_surgery_english_val_loss": round(post_surgery_english_val, 4),
        "post_full_param_english_val_loss": round(post_train_english_val, 4),
        "healed_owner_loss": post_train_owner_val < post_surgery_owner_val,
        "healed_english_loss": post_train_english_val < post_surgery_english_val,
        "last_train_loss": round(last_train_loss, 4),
        "ike_binary": {
            "path": ike_info["path"],
            "bytes": ike_info["bytes"],
            "payload_sha256": ike_info["payload_sha256"],
            "tensor_count": ike_info["tensor_count"],
            "roundtrip_verified": ike_roundtrip_ok,
        },
        "exact_pass": exact_pass,
        "exact_total": len(exact_items),
        "capability_scorecard": capability_report["scorecard"],
        "native_performance": exam_report["performance"],
        "int8_cpu_benchmark": int8_bench,
        "train_elapsed_seconds": train_elapsed,
        "exam_elapsed_seconds": exam_elapsed,
        "total_elapsed_seconds": round(time.monotonic() - started, 1),
    }

    (out / "option-a-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "ike-sovereign-manifest.json").write_text(
        json.dumps({
            "ike_binary": summary["ike_binary"],
            "vocab_surgery": vocab_report,
            "surgery": surgery_report,
            "basis_sovereignization": sovereignize_report,
            "weight_rewrite_audit": rewrite_audit,
        }, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"event": "sovereign_rewrite_complete", **summary}), flush=True)
    print("=== SOVEREIGN .IKE RAW EXAM OUTPUT ===", flush=True)
    print(json.dumps(exam_report, indent=2, ensure_ascii=False), flush=True)
    print("=== SOVEREIGN .IKE CODE + MATH + ENGLISH CAPABILITY EXAM ===", flush=True)
    print(json.dumps(capability_report, indent=2, ensure_ascii=False), flush=True)
    return summary

def _run_embedding_warmup(
    model,
    tokenizer,
    records: list[dict],
    *,
    steps: int,
    grad_accum: int,
    max_length: int,
    lr: float,
    device,
    controller=None,
) -> dict:
    """Align newly composed ByteBPE embed_tokens and lm_head rows while keeping transformer blocks frozen."""
    import gc
    torch, _ = _import_torch()
    from .architecture_surgery import SovereignBF16AdamW
    from .controller import State

    if steps <= 0 or not records:
        return {"steps": 0, "skipped": True}

    target_params = [model.model.embed_tokens.weight]
    if model.lm_head is not None and model.lm_head.weight is not model.model.embed_tokens.weight:
        target_params.append(model.lm_head.weight)

    for p in model.parameters():
        p.requires_grad = False
    for p in target_params:
        p.requires_grad = True

    master_pairs = []
    opt_params = []
    for p in target_params:
        if p.dtype != torch.float32:
            mp = torch.nn.Parameter(p.detach().float().clone())
            master_pairs.append((p, mp))
            opt_params.append(mp)
        else:
            opt_params.append(p)

    optimizer = SovereignBF16AdamW(opt_params, lr=lr, weight_decay=0.01)
    model.train()
    first_loss = None
    last_loss = None
    cursor = 0
    accum = max(1, int(grad_accum))

    for step_idx in range(1, int(steps) + 1):
        progress = step_idx / max(1, int(steps))
        cur_lr = lr * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        for group in optimizer.param_groups:
            group["lr"] = cur_lr
        if controller is not None:
            controller.state = State.TRAINING
        try:
            optimizer.zero_grad(set_to_none=True)
            model.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(accum):
                rec = records[cursor % len(records)]
                cursor += 1
                ids, labels = encode_sft_example(rec, tokenizer, max_length=max_length)
                inp = torch.tensor([ids], dtype=torch.long, device=device)
                lbl = torch.tensor([labels], dtype=torch.long, device=device)
                _logits, raw_loss = model(inp, labels=lbl)
                loss = raw_loss / accum
                loss.backward()
                step_loss += float(loss.detach().cpu())
            for orig_p, mp in master_pairs:
                if orig_p.grad is not None:
                    mp.grad = orig_p.grad.detach().float()
                    orig_p.grad = None
            torch.nn.utils.clip_grad_norm_(opt_params, 1.0)
            optimizer.step()
            with torch.no_grad():
                for orig_p, mp in master_pairs:
                    orig_p.data.copy_(mp.data.to(orig_p.dtype))
        finally:
            if controller is not None:
                controller.state = State.READY
        if first_loss is None:
            first_loss = step_loss
        last_loss = step_loss

    for p in model.parameters():
        p.requires_grad = True
    del optimizer, master_pairs, opt_params
    model.zero_grad(set_to_none=True)
    gc.collect()
    return {
        "steps": int(steps),
        "skipped": False,
        "lr": lr,
        "first_loss": round(float(first_loss or 0.0), 4),
        "last_loss": round(float(last_loss or 0.0), 4),
    }


def continue_sovereign_training(
    *,
    resume_ike: str | Path,
    data_root: str | Path,
    governance_path: str | Path,
    output_dir: str | Path,
    reference_pack: str | Path | None = None,
    reading_cycle: int | None = None,
    per_book: int = 4,
    reading_budget: int = 64,
    profile: str = "editor",
    steps: int = 96,
    num_blocks: int = 6,
    grad_accum: int = 2,
    max_length: int = 384,
    lr: float = 8e-6,
    max_minutes: int = 180,
    max_new_tokens: int = 160,
    seed: int | None = None,
    skip_public_replay: bool = False,
    skip_exams: bool = False,
) -> dict:
    """Continue full-parameter BAdam training directly from a sovereign .ike v2 binary with zero Qwen dependency."""
    import gc
    torch, _ = _import_torch()
    from .architecture_surgery import (
        SovereignBF16AdamW,
        measure_weight_rewrite,
        partition_parameter_blocks,
        snapshot_weight_fingerprints,
    )
    from .context import ContextBuilder
    from .controller import Controller, State
    from .father_son import FatherSonRuntime
    from .ledger import LearningLedger
    from .native_engine import load_ike_model, quantize_int8_cpu, save_ike_model
    from .tokenizer import ByteBPE
    from .training import configure_cpu_threads
    from .reformed_economics import lessons, shelf_rows

    cpu_threads = configure_cpu_threads(0)
    constitution = Constitution.load(governance_path)
    corpus = Corpus(data_root)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dtype = _select_model_dtype(torch, device)
    started = time.monotonic()

    # 1. Load existing sovereign .ike binary strictly from disk (zero HuggingFace/Qwen calls)
    model, tokenizer, prior_header = load_ike_model(
        resume_ike, device=device, dtype=model_dtype, verify_sha256=True
    )
    if not isinstance(tokenizer, ByteBPE):
        raise ValueError("continue_sovereign_training requires a native ByteBPE .ike v2 model")

    prior_lineage = dict(prior_header.get("lineage") or {})
    prior_cycle = int(prior_lineage.get("continuation_cycle", 0))
    cycle_num = int(reading_cycle) if reading_cycle is not None else (prior_cycle + 1)
    if cycle_num < 1:
        raise ValueError("Reading cycles start at 1")
    prior_cum_steps = int(
        prior_lineage.get("cumulative_full_param_steps", prior_lineage.get("full_param_steps", 0))
    )
    effective_seed = int(seed) if seed is not None else (1729 + cycle_num * 997)
    random.seed(effective_seed)
    torch.manual_seed(effective_seed)

    ledger = LearningLedger(out / "cloud-ledger.jsonl")
    controller = Controller(corpus, ContextBuilder(tokenizer, constitution, 1024), ledger, constitution)
    controller.authorize_transfer_session(f"ike-sovereign-cycle-{cycle_num}", constitution.digest())

    _train_records, val_records, core_records, non_core_records = build_owner_sft_records(
        corpus, constitution, seed=effective_seed
    )
    if not non_core_records or not val_records:
        raise ValueError("Owner corpus yielded empty training or validation records")

    if reference_pack is None:
        reference_pack = os.environ.get("IKE_REFERENCE_PACK")

    from .replay import conversational_examples, programming_examples
    domain = list(lessons()) + programming_examples() + conversational_examples()
    reading_passages_used = 0
    if reference_pack:
        known = {r["source_id"].split(":")[0] for r in non_core_records}
        non_core_records.extend(
            row for row in shelf_rows(reference_pack) if row["source_id"].split(":")[0] not in known
        )
        from .study_index import training_samples
        editions_path = Path(reference_pack)
        if editions_path.name != "editions.db":
            candidate_ed = editions_path.with_name("editions.db")
            if candidate_ed.is_file():
                editions_path = candidate_ed
        if editions_path.is_file():
            raw_samples = list(training_samples(editions_path, cycle_num - 1, per_book=max(1, int(per_book))))
            # Balanced rotating selection across Reformed (Calvin/Knox/Hooker/other), Austrian, Chicago, Scripture
            from collections import defaultdict
            groups: dict[str, list[dict]] = defaultdict(list)
            scripture_rows: list[dict] = []
            for row in raw_samples:
                if row.get("field") == "scripture":
                    scripture_rows.append(row)
                    continue
                grp = row.get("field", "other")
                if grp == "reformed":
                    author = row.get("author", "")
                    if author == "John Knox":
                        grp = "knox"
                    elif author == "John Calvin":
                        grp = "calvin"
                    elif author == "Richard Hooker":
                        grp = "hooker"
                if grp not in {"austrian", "chicago", "calvin", "knox", "hooker", "reformed"}:
                    grp = "other"
                groups[grp].append(row)

            budget = max(12, int(reading_budget))
            selected: list[dict] = list(scripture_rows[: max(3, budget // 10)])
            weights = (
                ("calvin", 0.24),
                ("austrian", 0.16),
                ("chicago", 0.14),
                ("knox", 0.10),
                ("hooker", 0.08),
                ("reformed", 0.12),
                ("other", 0.16),
            )
            rem = max(0, budget - len(selected))
            for grp, frac in weights:
                pool = groups.get(grp, [])
                if not pool or rem <= 0:
                    continue
                take = min(len(pool), max(1, int(round(rem * frac))))
                start = ((cycle_num - 1) * take) % len(pool)
                for i in range(take):
                    selected.append(pool[(start + i) % len(pool)])
            domain.extend(selected)
            reading_passages_used = len(selected)

    heldout_chunks = [p.strip() for p in HELDOUT_ENGLISH.strip().split("\n\n") if len(p.strip()) > 40]
    heldout_eng_records = [{"kind": "continuation", "text": p} for p in heldout_chunks]

    def _eval_records(mdl, recs: list[dict], limit: int = 10) -> float:
        mdl.eval()
        losses: list[float] = []
        with torch.inference_mode():
            for rec in recs[:limit]:
                ids, labels = encode_sft_example(rec, tokenizer, max_length=max_length)
                inp = torch.tensor([ids], dtype=torch.long, device=device)
                lbl = torch.tensor([labels], dtype=torch.long, device=device)
                _logits, loss_val = mdl(inp, labels=lbl)
                losses.append(float(loss_val.detach().cpu()))
        return sum(losses) / max(1, len(losses))

    pre_owner_val = _eval_records(model, val_records, limit=10)
    pre_english_val = _eval_records(model, heldout_eng_records, limit=6)

    num_blocks = min(max(1, int(num_blocks)), model.config.num_hidden_layers)
    planned_steps = max(num_blocks, ((max(1, int(steps)) + num_blocks - 1) // num_blocks) * num_blocks)

    if skip_public_replay:
        pool = list(domain) + list(non_core_records) + list(core_records)
        rng = random.Random(effective_seed)
        rng.shuffle(pool)
        replay = [pool[i % len(pool)] for i in range(planned_steps * max(1, int(grad_accum)))]
    else:
        from .replay import public_records, schedule, interleave
        public = public_records(out / "replay")
        replay = schedule(non_core_records, core_records, public, effective_seed, planned_steps * 2)
        replay.extend(domain)
        rng = random.Random(effective_seed)
        rng.shuffle(replay)
        needed = planned_steps * max(1, int(grad_accum))
        while len(replay) < needed:
            replay.append(replay[len(replay) % max(1, len(replay))])
        replay = replay[:needed]
        if grad_accum > 2:
            replay = interleave(replay, 0)

    exams = {
        p["prompt"].strip().casefold()
        for p in (*CAPABILITY_CODE_PROBES, *CAPABILITY_MATH_PROBES, *CAPABILITY_ENGLISH_PROBES)
    }
    if any(r.get("instruction", "").strip().casefold() in exams for r in replay):
        raise ValueError("Training record matches a held-out prompt")

    # 2. Full-Parameter BAdam Continuation Sweep (100% of parameters)
    before_fingerprints = snapshot_weight_fingerprints(model)
    blocks = partition_parameter_blocks(model, num_blocks=num_blocks)
    steps_per_block = max(1, planned_steps // len(blocks))
    total_planned_steps = steps_per_block * len(blocks)

    train_started = time.monotonic()
    deadline = train_started + max(1, int(max_minutes)) * 60.0
    cursor = 0
    completed_steps = 0
    last_train_loss = pre_owner_val
    model.train()

    for b_idx, block_items in enumerate(blocks):
        block_steps = 1 if (b_idx > 0 and time.monotonic() >= deadline) else steps_per_block
        for p in model.parameters():
            p.requires_grad = False
        active_params = [p for _name, p in block_items]
        for p in active_params:
            p.requires_grad = True

        master_pairs = []
        opt_params = []
        for p in active_params:
            if p.dtype != torch.float32:
                mp = torch.nn.Parameter(p.detach().float().clone())
                master_pairs.append((p, mp))
                opt_params.append(mp)
            else:
                opt_params.append(p)

        optimizer = SovereignBF16AdamW(opt_params, lr=lr, weight_decay=0.01)
        for local_s in range(1, block_steps + 1):
            completed_steps += 1
            progress = completed_steps / max(1, total_planned_steps)
            warmup = min(1.0, local_s / max(1, min(2, block_steps)))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            cur_lr = lr * warmup * (0.25 + 0.75 * cosine)
            for group in optimizer.param_groups:
                group["lr"] = cur_lr

            controller.state = State.TRAINING
            try:
                optimizer.zero_grad(set_to_none=True)
                model.zero_grad(set_to_none=True)
                step_loss = 0.0
                accum = max(1, int(grad_accum))
                for _ in range(accum):
                    rec = replay[cursor % len(replay)]
                    cursor += 1
                    ids, labels = encode_sft_example(rec, tokenizer, max_length=max_length)
                    inp = torch.tensor([ids], dtype=torch.long, device=device)
                    lbl = torch.tensor([labels], dtype=torch.long, device=device)
                    _logits, raw_loss = model(inp, labels=lbl)
                    loss = raw_loss / accum
                    loss.backward()
                    step_loss += float(loss.detach().cpu())

                for orig_p, mp in master_pairs:
                    if orig_p.grad is not None:
                        mp.grad = orig_p.grad.detach().float()
                        orig_p.grad = None

                torch.nn.utils.clip_grad_norm_(opt_params, 1.0)
                optimizer.step()

                with torch.no_grad():
                    for orig_p, mp in master_pairs:
                        orig_p.data.copy_(mp.data.to(orig_p.dtype))
            finally:
                controller.state = State.READY

            last_train_loss = step_loss
            if completed_steps == 1 or completed_steps % 8 == 0 or local_s == block_steps:
                el = max(1e-6, time.monotonic() - train_started)
                print(json.dumps({
                    "event": "badam_continue_step",
                    "cycle": cycle_num,
                    "block": f"{b_idx + 1}/{len(blocks)}",
                    "step": completed_steps,
                    "cumulative_steps": prior_cum_steps + completed_steps,
                    "train_loss": round(step_loss, 4),
                    "lr": round(cur_lr, 7),
                    "elapsed_s": round(el, 1),
                }), flush=True)

            if time.monotonic() >= deadline and local_s >= 1:
                break

        del optimizer, master_pairs, opt_params
        model.zero_grad(set_to_none=True)
        gc.collect()

    for p in model.parameters():
        p.requires_grad = True
    train_elapsed = round(time.monotonic() - train_started, 1)
    post_owner_val = _eval_records(model, val_records, limit=10)
    post_english_val = _eval_records(model, heldout_eng_records, limit=6)
    rewrite_audit = measure_weight_rewrite(model, before_fingerprints)

    ike_path = out / "ike-sovereign.ike"
    cumulative_steps = prior_cum_steps + completed_steps
    lineage = {
        **prior_lineage,
        "constitution_sha256": constitution.digest(),
        "training_method": "badam_block_wise_continuous_sovereign",
        "continuation_cycle": cycle_num,
        "parent_ike_sha256": prior_header.get("payload_sha256"),
        "cycle_full_param_steps": completed_steps,
        "cumulative_full_param_steps": cumulative_steps,
        "reading_passages_used": reading_passages_used,
        "weight_rewrite_audit": rewrite_audit,
        "cpu_threads": cpu_threads,
    }
    expected_tok_digest = tokenizer.digest()
    save_dtype = torch.bfloat16 if (model_dtype == torch.bfloat16 and hasattr(torch, "bfloat16")) else torch.float32
    ike_info = save_ike_model(model, tokenizer, ike_path, dtype=save_dtype, lineage=lineage)
    tokenizer.save(out / "ike-byte-bpe.json")

    del model, tokenizer
    gc.collect()
    reloaded_model, reloaded_tok, ike_header = load_ike_model(
        ike_path, device=device, dtype=model_dtype, verify_sha256=True
    )
    ike_roundtrip_ok = (
        ike_header.get("payload_sha256") == ike_info["payload_sha256"]
        and isinstance(reloaded_tok, ByteBPE)
        and reloaded_tok.digest() == expected_tok_digest
        and ike_header.get("tokenizer", {}).get("digest") == expected_tok_digest
    )
    if not ike_roundtrip_ok:
        raise RuntimeError(".ike continuation round-trip verification failed")

    capability_report = None
    exam_report = None
    if not skip_exams:
        reloaded_model.response_profile = profile
        model_tag = f"ike-sovereign-cycle{cycle_num}-steps{cumulative_steps}.ike profile={profile}"
        exam_report = examine_loaded_model(
            reloaded_model,
            reloaded_tok,
            model_label=model_tag,
            controller=controller,
            output_json=out / "option-a-exam.json",
            max_new_tokens=max_new_tokens,
            temperature=0.0,
        )
        capability_report = run_capability_benchmark(
            reloaded_model,
            reloaded_tok,
            model_label=model_tag,
            controller=controller,
            output_json=out / "ike-capability-exam.json",
        )
        if device.type == "cpu":
            q_model = quantize_int8_cpu(reloaded_model, inplace=True)
            run_capability_benchmark(
                q_model,
                reloaded_tok,
                model_label=model_tag + " CPU INT8",
                controller=controller,
                output_json=out / "ike-capability-int8.json",
            )
            del q_model
            gc.collect()

    del reloaded_model, reloaded_tok
    gc.collect()

    summary = {
        "mode": "ike_sovereign_continuous_badam",
        "zero_qwen_dependency": True,
        "continuation_cycle": cycle_num,
        "parent_ike_sha256": prior_header.get("payload_sha256"),
        "cycle_full_param_steps": completed_steps,
        "cumulative_full_param_steps": cumulative_steps,
        "reading_passages_used": reading_passages_used,
        "vocab_surgery": prior_lineage.get("vocab_surgery", {"method": "ike-byte-bpe-v1"}),
        "weight_rewrite_audit": rewrite_audit,
        "pre_owner_val_loss": round(pre_owner_val, 4),
        "post_owner_val_loss": round(post_owner_val, 4),
        "pre_english_val_loss": round(pre_english_val, 4),
        "post_english_val_loss": round(post_english_val, 4),
        "last_train_loss": round(last_train_loss, 4),
        "ike_binary": {
            "path": ike_info["path"],
            "bytes": ike_info["bytes"],
            "payload_sha256": ike_info["payload_sha256"],
            "tensor_count": ike_info["tensor_count"],
            "roundtrip_verified": ike_roundtrip_ok,
        },
        "capability_scorecard": capability_report["scorecard"] if capability_report else None,
        "train_elapsed_seconds": train_elapsed,
        "total_elapsed_seconds": round(time.monotonic() - started, 1),
    }
    (out / "option-a-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "ike-sovereign-manifest.json").write_text(
        json.dumps(
            {
                "ike_binary": summary["ike_binary"],
                "continuation_cycle": cycle_num,
                "cumulative_full_param_steps": cumulative_steps,
                "parent_ike_sha256": summary["parent_ike_sha256"],
                "reading_passages_used": reading_passages_used,
                "vocab_surgery": summary["vocab_surgery"],
                "weight_rewrite_audit": rewrite_audit,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"event": "sovereign_continue_complete", **summary}), flush=True)
    return summary


def sovereignize_checkpoint(
    model_path: str | Path,
    out_path: str | Path,
    *,
    target_vocab_size: int = 65536,
    byte_bpe_path: str | Path | None = None,
    untie_lm_head: bool = True,
    rotate_basis: bool = True,
    fuse_projections: bool = True,
    basis_seed: int = 20260401,
    corpus_texts: list[str] | None = None,
) -> dict:
    """Convert an existing .ike v1 or base model directly into a native ByteBPE, rotated, fused .ike v2 model."""
    torch, _ = _import_torch()
    from .architecture_surgery import sovereignize_model
    from .native_engine import load_ike_model, load_sovereign_lm, save_ike_model

    dtype = torch.bfloat16 if hasattr(torch, "bfloat16") else torch.float32
    model, tokenizer = load_sovereign_lm(model_path, device="cpu", dtype=dtype)
    vocab_report = {"skipped": True, "vocab_before": model.config.vocab_size, "vocab_after": model.config.vocab_size}
    from .tokenizer import ByteBPE
    from .byte_transplant import build_sovereign_byte_bpe, train_byte_bpe, transplant
    if byte_bpe_path or corpus_texts or not isinstance(tokenizer, ByteBPE):
        from .manuscripts import commerce_rows
        if byte_bpe_path:
            target = ByteBPE.load(byte_bpe_path)
        else:
            texts = corpus_texts or (r.text for r in commerce_rows())
            target = (
                train_byte_bpe(texts, target_vocab_size)
                if isinstance(tokenizer, ByteBPE)
                else build_sovereign_byte_bpe(tokenizer, texts, target_vocab_size)
            )
        model, tokenizer, vocab_report = transplant(model, tokenizer, target, preserve_norm=True)
    sample_seqs = [
        tokenizer.encode("Clear definitions keep serious argument anchored to reality.", add_special_tokens=False),
        tokenizer.encode("def fib(n): return n if n < 2 else fib(n - 1) + fib(n - 2)", add_special_tokens=False),
    ]
    model, sov_report = sovereignize_model(
        model,
        verification_seqs=sample_seqs,
        seed=basis_seed,
        untie_head=untie_lm_head,
        rotate_basis=rotate_basis,
        fuse_projections=fuse_projections,
    )
    info = save_ike_model(
        model,
        tokenizer,
        out_path,
        dtype=dtype,
        lineage={"vocab_surgery": vocab_report, "basis_sovereignization": sov_report},
    )
    reloaded, _rtok, hdr = load_ike_model(out_path, device="cpu", dtype=dtype, verify_sha256=True)
    if not isinstance(_rtok, ByteBPE) or _rtok.digest() != tokenizer.digest():
        raise RuntimeError("ByteBPE round-trip failed")
    del reloaded
    return {
        "ike_binary": info,
        "format": hdr.get("format"),
        "vocab_surgery": vocab_report,
        "basis_sovereignization": sov_report,
    }


def upscale_sovereign_ike(
    resume_ike: str | Path,
    output_dir: str | Path,
    *,
    target_layers: int = 32,
    target_intermediate_size: int = 6144,
    seed: int = 20260401,
) -> dict:
    """Expand an existing sovereign `.ike` binary in depth/FFN width with exact step-0 logit preservation."""
    import torch
    from .architecture_surgery import UpscaleSpec, upscale_sovereign_model
    from .native_engine import load_ike_model, save_ike_model

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dtype = _select_model_dtype(torch, device)

    model, tokenizer, header = load_ike_model(
        Path(resume_ike), device=device, dtype=model_dtype, verify_sha256=True
    )
    probe_texts = [
        "Give only the number: what is 17 times 19?",
        "Return ONLY valid JSON: {\"facts\": []}",
    ]
    probe_seqs = [tokenizer.encode(t) for t in probe_texts]

    spec = UpscaleSpec(
        target_layers=int(target_layers),
        target_intermediate_size=int(target_intermediate_size),
        seed=int(seed),
    )
    upgraded, report = upscale_sovereign_model(model, spec, verification_seqs=probe_seqs)
    del model
    gc.collect()

    prev_lineage = dict(header.get("lineage") or {})
    lineage = {
        **prev_lineage,
        "upscaled_from_sha256": header.get("sha256", ""),
        "upscale_report": report,
        "zero_qwen_dependency": True,
    }
    ike_path = out / "ike-sovereign.ike"
    save_dtype = torch.bfloat16 if hasattr(torch, "bfloat16") else torch.float32
    ike_info = save_ike_model(upgraded, tokenizer, ike_path, dtype=save_dtype, lineage=lineage)

    # Round-trip verification
    del upgraded
    gc.collect()
    reloaded, _rtok, rhead = load_ike_model(ike_path, device=device, dtype=model_dtype, verify_sha256=True)
    ok = (
        reloaded.config.num_hidden_layers == report["layers_after"]
        and reloaded.config.intermediate_size == report["ffn_after"]
    )
    if not ok:
        raise RuntimeError("Upscaled .ike binary failed round-trip shape verification")
    summary = {
        "ike_path": str(ike_path),
        "sha256": ike_info.get("sha256") or rhead.get("sha256", ""),
        "roundtrip_ok": ok,
        **report,
    }
    (out / "upscale-report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "ike-sovereign.ike.sha256").write_text(f"{summary['sha256']}  ike-sovereign.ike\n", encoding="utf-8")
    return summary


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="ancestor.base_transfer", description="Option A raw -Base LoRA transfer")
    sub = p.add_subparsers(dest="command", required=True)

    ds = sub.add_parser("build-dataset", help="Build verified library + axiom SFT dataset")
    ds.add_argument("--source", default="published_library")
    ds.add_argument("--out", required=True)

    tr = sub.add_parser("train", help="Train LoRA on a raw -Base checkpoint and merge standalone weights")
    tr.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    tr.add_argument("--train-jsonl", required=True)
    tr.add_argument("--val-jsonl", required=True)
    tr.add_argument("--governance", required=True)
    tr.add_argument("--out", required=True)
    tr.add_argument("--steps", type=int, default=300)
    tr.add_argument("--max-length", type=int, default=512)
    tr.add_argument("--grad-accum", type=int, default=4)
    tr.add_argument("--lr", type=float, default=2e-4)
    tr.add_argument("--rank", type=int, default=16)
    tr.add_argument("--alpha", type=float, default=32.0)
    tr.add_argument("--dropout", type=float, default=0.05)
    tr.add_argument("--eval-every", type=int, default=50)
    tr.add_argument("--max-minutes", type=int, default=180)
    tr.add_argument("--resume", default=None)
    tr.add_argument("--allow-non-base", action="store_true")

    mg = sub.add_parser("merge", help="Merge a verified LoRA adapter into standalone weights")
    mg.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    mg.add_argument("--adapter", required=True)
    mg.add_argument("--out", required=True)
    mg.add_argument("--allow-non-base", action="store_true")

    ex = sub.add_parser("exam", help="Run direct unfiltered raw exam against merged weights")
    ex.add_argument("--model", required=True)
    ex.add_argument("--out", required=True)
    ex.add_argument("--max-new-tokens", type=int, default=160)

    rw = sub.add_parser("rewrite", help="Zero-HF structural pruning + full-param training + .ike export")
    rw.add_argument("--tier", choices=tuple(SOVEREIGN_TIERS.keys()), default=None,
                    help="Preset sovereign weight tier (0.6b, 1.7b, 4b, 4b-full)")
    rw.add_argument("--base-model", default=None)
    rw.add_argument("--data", required=True)
    rw.add_argument("--governance", required=True)
    rw.add_argument("--out", required=True)
    rw.add_argument("--recovery-dir", default=None)
    rw.add_argument("--profile", choices=("editor", "plain", "brief", "raw"), default="raw")
    rw.add_argument("--grad-accum", type=int, choices=(2, 3, 4), default=2)
    rw.add_argument("--target-layers", type=int, default=None)
    rw.add_argument("--target-ffn", type=int, default=None)
    rw.add_argument("--reference-pack", help="Verified IKE shelf SQLite database")
    rw.add_argument("--byte-bpe", help="Use an existing IKE ByteBPE JSON table")
    rw.add_argument("--target-vocab", type=int, default=65536)
    rw.add_argument("--no-untie-lm-head", action="store_true")
    rw.add_argument("--no-rotate-basis", action="store_true")
    rw.add_argument("--no-fuse-projections", action="store_true")
    rw.add_argument("--basis-seed", type=int, default=20260401)
    rw.add_argument("--steps", type=int, default=24)
    rw.add_argument("--warmup-steps", type=int, default=8)
    rw.add_argument("--lr", type=float, default=4e-6)
    rw.add_argument("--max-minutes", type=int, default=18)

    sv = sub.add_parser("sovereignize", help="Transplant ByteBPE, rotate orthogonal basis, fuse projections, and export .ike v2")
    sv.add_argument("--model", required=True)
    sv.add_argument("--out", required=True)
    sv.add_argument("--byte-bpe", help="Use an existing IKE ByteBPE JSON table")
    sv.add_argument("--target-vocab", type=int, default=65536)
    sv.add_argument("--basis-seed", type=int, default=20260401)
    sv.add_argument("--no-untie-lm-head", action="store_true")
    sv.add_argument("--no-rotate-basis", action="store_true")
    sv.add_argument("--no-fuse-projections", action="store_true")

    ct = sub.add_parser("continue", help="Continue full-parameter BAdam training directly from a sovereign .ike v2 binary")
    ct.add_argument("--resume-ike", required=True)
    ct.add_argument("--data", required=True)
    ct.add_argument("--governance", required=True)
    ct.add_argument("--out", required=True)
    ct.add_argument("--reference-pack", default=None)
    ct.add_argument("--reading-cycle", type=int, default=None)
    ct.add_argument("--per-book", type=int, default=4)
    ct.add_argument("--reading-budget", type=int, default=64)
    ct.add_argument("--profile", choices=("editor", "plain", "brief", "raw"), default="editor")
    ct.add_argument("--steps", type=int, default=96)
    ct.add_argument("--num-blocks", type=int, default=6)
    ct.add_argument("--grad-accum", type=int, choices=(1, 2, 3, 4), default=2)
    ct.add_argument("--max-length", type=int, default=384)
    ct.add_argument("--lr", type=float, default=8e-6)
    ct.add_argument("--max-minutes", type=int, default=180)
    ct.add_argument("--skip-public-replay", action="store_true")
    ct.add_argument("--skip-exams", action="store_true")

    up = sub.add_parser("upscale", help="Expand an existing sovereign .ike binary in depth/FFN width with exact step-0 logit identity")
    up.add_argument("--resume-ike", required=True)
    up.add_argument("--out", required=True)
    up.add_argument("--target-layers", type=int, default=32)
    up.add_argument("--target-ffn", type=int, default=6144)
    up.add_argument("--seed", type=int, default=20260401)

    au = sub.add_parser("audit", help="Audit raw weight, norm, and singular-value spectrum divergence of an .ike binary")
    au.add_argument("--ike", required=True)
    au.add_argument("--reference", required=True)
    au.add_argument("--top-k", type=int, default=32)
    au.add_argument("--out", default=None)

    args = p.parse_args(argv)
    if args.command == "build-dataset":
        print(json.dumps(build_owner_sft_dataset(args.source, args.out), indent=2))
    elif args.command == "train":
        print(json.dumps(train_base_lora(
            base_model_id=args.base_model,
            train_jsonl=args.train_jsonl,
            val_jsonl=args.val_jsonl,
            governance_path=args.governance,
            output_dir=args.out,
            steps=args.steps,
            max_length=args.max_length,
            grad_accum=args.grad_accum,
            lr=args.lr,
            rank=args.rank,
            alpha=args.alpha,
            dropout=args.dropout,
            eval_every=args.eval_every,
            max_minutes=args.max_minutes,
            resume_adapter=args.resume,
            allow_non_base=args.allow_non_base,
        ), indent=2))
    elif args.command == "merge":
        print(json.dumps(merge_saved_adapter(
            base_model_id=args.base_model,
            adapter_path=args.adapter,
            out_dir=args.out,
            allow_non_base=args.allow_non_base,
        ), indent=2))
    elif args.command == "exam":
        print(json.dumps(examine_merged_model(
            args.model,
            args.out,
            max_new_tokens=args.max_new_tokens,
        ), indent=2, ensure_ascii=False))
    elif args.command == "rewrite":
        tier_cfg = SOVEREIGN_TIERS.get(args.tier or "", {})
        resolved_base = args.base_model or tier_cfg.get("base_model") or DEFAULT_REWRITE_BASE_MODEL
        resolved_layers = args.target_layers if args.target_layers is not None else int(tier_cfg.get("target_layers", 26))
        resolved_ffn = args.target_ffn if args.target_ffn is not None else int(tier_cfg.get("target_ffn", 5120))
        print(json.dumps(run_structural_rewrite_session(
            data_root=args.data,
            governance_path=args.governance,
            output_dir=args.out,
            recovery_dir=args.recovery_dir,
            base_model_id=resolved_base,
            profile=args.profile,
            target_layers=resolved_layers,
            grad_accum=args.grad_accum,
            target_intermediate_size=resolved_ffn,
            target_vocab_size=args.target_vocab,
            byte_bpe_path=args.byte_bpe,
            reference_pack=args.reference_pack,
            untie_lm_head=not args.no_untie_lm_head,
            rotate_basis=not args.no_rotate_basis,
            fuse_projections=not args.no_fuse_projections,
            basis_seed=args.basis_seed,
            steps=args.steps,
            warmup_steps=args.warmup_steps,
            lr=args.lr,
            max_minutes=args.max_minutes,
        ), indent=2, ensure_ascii=False))
    elif args.command == "sovereignize":
        print(json.dumps(sovereignize_checkpoint(
            args.model,
            args.out,
            target_vocab_size=args.target_vocab,
            byte_bpe_path=args.byte_bpe,
            untie_lm_head=not args.no_untie_lm_head,
            rotate_basis=not args.no_rotate_basis,
            fuse_projections=not args.no_fuse_projections,
            basis_seed=args.basis_seed,
        ), indent=2, ensure_ascii=False))
    elif args.command == "continue":
        print(json.dumps(continue_sovereign_training(
            resume_ike=args.resume_ike,
            data_root=args.data,
            governance_path=args.governance,
            output_dir=args.out,
            reference_pack=args.reference_pack,
            reading_cycle=args.reading_cycle,
            per_book=args.per_book,
            reading_budget=args.reading_budget,
            profile=args.profile,
            steps=args.steps,
            num_blocks=args.num_blocks,
            grad_accum=args.grad_accum,
            max_length=args.max_length,
            lr=args.lr,
            max_minutes=args.max_minutes,
            skip_public_replay=args.skip_public_replay,
            skip_exams=args.skip_exams,
        ), indent=2, ensure_ascii=False))
    elif args.command == "upscale":
        print(json.dumps(upscale_sovereign_ike(
            resume_ike=args.resume_ike,
            output_dir=args.out,
            target_layers=args.target_layers,
            target_intermediate_size=args.target_ffn,
            seed=args.seed,
        ), indent=2, ensure_ascii=False))
    elif args.command == "audit":
        from .divergence_audit import audit_checkpoint_files
        rep = audit_checkpoint_files(args.ike, args.reference, top_k_sv=args.top_k)
        rendered = json.dumps(rep, indent=2)
        if args.out:
            Path(args.out).write_text(rendered, encoding="utf-8")
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
