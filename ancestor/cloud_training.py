"""Bounded, resumable GitHub-hosted training on the published owner-provided corpus.

Input axioms are loaded from the approved governance manifest.
No pretrained language-model weights are used.
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import math
import torch
import torch.nn.functional as F
import random

from .checkpoints import save_checkpoint, restore_checkpoint
from .corpus import Corpus
from .controller import Controller, State
from .context import ContextBuilder
from .ledger import LearningLedger
from .governance import Constitution
from .model import AncestorModel, ModelConfig
from .tokenizer import ByteBPE
from .training import (
    TrainConfig,
    Trainer,
    collate_padded_batches,
    configure_cpu_threads,
    controller_completion_batch,
    masked_next_token_loss,
    resolve_device,
    resolve_precision,
)

DEFAULT_PROMPT = "Continue the author's own passage, retaining its terminology and reasoning."


def hash_data(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def source_identity(corpus: Corpus, heldout: bytes) -> str:
    documents = corpus.db.execute(
        "SELECT id,original_sha,exact_text_sha FROM documents ORDER BY id").fetchall()
    if not documents:
        raise ValueError("Private corpus is empty")
    payload = json.dumps(
        {"documents": documents, "heldout_sha256": hash_data(heldout)},
        separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hash_data(payload)


def source_records(corpus: Corpus):
    ids = corpus.db.execute(
        """SELECT id,document_id FROM records
           WHERE kind IN ('paragraph','pdf_page')
           ORDER BY document_id,paragraph_number,id""").fetchall()
    if not ids:
        raise ValueError("No approved learning records in private corpus")
    return [corpus.get(record_id) for record_id, _ in ids]


def safe_token_segments(tokenizer: ByteBPE, text: str, capacity: int) -> list[str]:
    if capacity < 1:
        raise ValueError("Mandatory axiom/context header leaves no target room")
    tokens = tokenizer.encode(text)
    if not tokens:
        raise ValueError("Empty source lesson")
    segments = []
    i = 0
    while i < len(tokens):
        end = min(len(tokens), i + capacity)
        while end > i:
            try:
                segment = tokenizer.decode(tokens[i:end])
                break
            except UnicodeDecodeError:
                end -= 1
        else:
            raise ValueError("Could not segment source at UTF-8 boundary")
        segments.append(segment)
        i = end
    if "".join(segments) != text:
        raise ValueError("Source segmentation altered manuscript text")
    return segments


def _batch_from_prefix_and_answer(
    prefix_ids: list[int],
    answer_ids: list[int],
    end_id: int,
    max_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not answer_ids:
        raise ValueError("Question and target answer must be nonempty")
    ids = prefix_ids + answer_ids + [end_id]
    n = len(ids) - 1
    if n > max_tokens:
        raise ValueError("Controller completion exceeds neural context; segment the target")
    x = torch.tensor([ids[:-1]], dtype=torch.long)
    y = torch.tensor([ids[1:]], dtype=torch.long)
    mask = torch.zeros((1, n), dtype=torch.float32)
    start = len(prefix_ids) - 1
    if start < n:
        mask[0, start:] = 1.0
    return x, y, mask


@dataclass(frozen=True)
class BookWindow:
    """One contiguous top-to-bottom passage window from a single owner manuscript."""
    window_id: str
    document_id: str
    window_index: int
    total_windows_in_book: int
    context_ids: tuple[int, ...]
    target_ids: tuple[int, ...]


def build_sequential_book_windows(
    corpus: Corpus,
    tokenizer: ByteBPE,
    constitution: Constitution,
    capacity: int,
    *,
    prompt: str = DEFAULT_PROMPT,
) -> list[BookWindow]:
    """Slice each approved book sequentially from top to bottom into dense continuous windows.

    Every window stays strictly inside a single book, preserves paragraph breaks in original order,
    carries ~25% immediate preceding book text in <|CONTEXT|>, and trains continuously across the
    remaining ~75% target passage so every token of every book is read in real manuscript order.
    """
    axiom_prefix_ids = [tokenizer.special_id("<|AXIOM|>")] + tokenizer.encode(constitution.axiom_prefix())
    context_marker = tokenizer.special_id("<|CONTEXT|>")
    derive_prefix_ids = [tokenizer.special_id("<|DERIVE|>")] + tokenizer.encode(prompt + "\n")
    base_len = len(axiom_prefix_ids) + 1 + len(derive_prefix_ids)
    available = capacity - base_len - 1
    if available < 32:
        raise ValueError("Mandatory canonical axioms and task exceed model context")

    context_budget = max(16, available // 4)
    target_budget = max(16, available - context_budget)

    doc_rows = corpus.db.execute("SELECT id FROM documents ORDER BY id").fetchall()
    if not doc_rows:
        raise ValueError("Private corpus is empty")

    windows: list[BookWindow] = []
    for (doc_id,) in doc_rows:
        rec_rows = corpus.db.execute(
            """SELECT id FROM records
               WHERE document_id = ? AND kind IN ('paragraph', 'pdf_page')
               ORDER BY paragraph_number, id""",
            (doc_id,),
        ).fetchall()
        if not rec_rows:
            continue
        paragraphs = [corpus.get(rid).exact_text.strip() for (rid,) in rec_rows]
        full_text = "\n\n".join(p for p in paragraphs if p)
        if not full_text:
            continue
        book_tokens = tokenizer.encode(full_text)
        if not book_tokens:
            continue

        slices: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        pos = 0
        total_toks = len(book_tokens)
        while pos < total_toks:
            ctx_start = max(0, pos - context_budget)
            ctx_ids = tuple(book_tokens[ctx_start:pos])
            tgt_end = min(total_toks, pos + target_budget)
            tgt_ids = tuple(book_tokens[pos:tgt_end])
            if tgt_ids:
                slices.append((ctx_ids, tgt_ids))
            pos = tgt_end

        total_in_book = len(slices)
        for idx, (ctx_ids, tgt_ids) in enumerate(slices):
            windows.append(
                BookWindow(
                    window_id=f"{doc_id}:WINDOW-{idx + 1:05d}",
                    document_id=doc_id,
                    window_index=idx + 1,
                    total_windows_in_book=total_in_book,
                    context_ids=ctx_ids,
                    target_ids=tgt_ids,
                )
            )
    if not windows:
        raise ValueError("No approved sequential book windows in corpus")
    return windows


class SequentialWindowBatcher:
    """Builds exact (x, y, mask) training tensors for continuous BookWindow objects."""

    def __init__(self, tokenizer: ByteBPE, constitution: Constitution, capacity: int,
                 prompt: str = DEFAULT_PROMPT):
        self.axiom_prefix_ids = [tokenizer.special_id("<|AXIOM|>")] + tokenizer.encode(constitution.axiom_prefix())
        self.context_marker = tokenizer.special_id("<|CONTEXT|>")
        self.derive_prefix_ids = [tokenizer.special_id("<|DERIVE|>")] + tokenizer.encode(prompt + "\n")
        self.end_id = tokenizer.special_id("<|END|>")
        self.pad_id = tokenizer.special_id("<|PAD|>")
        self.capacity = capacity

    def make_batch(self, window: BookWindow):
        prefix_ids = (
            self.axiom_prefix_ids
            + [self.context_marker]
            + list(window.context_ids)
            + self.derive_prefix_ids
        )
        return _batch_from_prefix_and_answer(prefix_ids, list(window.target_ids), self.end_id, self.capacity)


class LessonCache:
    """Pre-tokenizes immutable axioms, prompt, and corpus paragraphs once per run.

    Produces the exact same token IDs and loss masks as `make_lesson`, while avoiding
    tens of thousands of redundant BPE passes over repeated text.
    """

    def __init__(self, tokenizer: ByteBPE, constitution: Constitution, capacity: int,
                 prompt: str = DEFAULT_PROMPT):
        self.tokenizer = tokenizer
        self.constitution = constitution
        self.capacity = capacity
        self.prompt = prompt
        self.axioms = constitution.axiom_prefix()
        self.axiom_prefix_ids = [tokenizer.special_id("<|AXIOM|>")] + tokenizer.encode(self.axioms)
        self.context_marker = tokenizer.special_id("<|CONTEXT|>")
        self.derive_prefix_ids = [tokenizer.special_id("<|DERIVE|>")] + tokenizer.encode(prompt + "\n")
        self.end_id = tokenizer.special_id("<|END|>")
        self.pad_id = tokenizer.special_id("<|PAD|>")
        self.base_len = len(self.axiom_prefix_ids) + 1 + len(self.derive_prefix_ids)
        self.available = capacity - self.base_len - 1
        if self.available < 16:
            raise ValueError("Mandatory canonical axioms and task exceed model context")
        self.max_prior_tokens = self.available // 4
        self._record_tokens: dict[str, list[int]] = {}
        self._prior_cache: dict[str, list[int]] = {}
        self._segment_cache: dict[tuple[str, int], list[list[int]]] = {}

    def _tokens_for(self, record) -> list[int]:
        cached = self._record_tokens.get(record.id)
        if cached is None:
            cached = self.tokenizer.encode(record.exact_text)
            self._record_tokens[record.id] = cached
        return cached

    def _prior_context_ids(self, previous) -> list[int]:
        cached = self._prior_cache.get(previous.id)
        if cached is not None:
            return cached
        prior_ids = self._tokens_for(previous)
        if len(prior_ids) <= self.max_prior_tokens:
            self._prior_cache[previous.id] = prior_ids
            return prior_ids
        keep = self.max_prior_tokens
        local_context = ""
        while keep:
            try:
                local_context = self.tokenizer.decode(prior_ids[-keep:])
                break
            except UnicodeDecodeError:
                keep -= 1
        ctx_ids = self.tokenizer.encode(local_context) if local_context else []
        self._prior_cache[previous.id] = ctx_ids
        return ctx_ids

    def _segments_for(self, record, limit: int) -> list[list[int]]:
        rec_ids = self._tokens_for(record)
        if not rec_ids:
            raise ValueError("Empty source lesson")
        if len(rec_ids) <= limit:
            return [rec_ids]
        key = (record.id, limit)
        cached = self._segment_cache.get(key)
        if cached is None:
            text_segments = safe_token_segments(self.tokenizer, record.exact_text, limit)
            cached = [self.tokenizer.encode(seg) for seg in text_segments]
            self._segment_cache[key] = cached
        return cached

    def make_lesson(self, record, previous, cycle: int):
        if previous and previous.document_id == record.document_id:
            ctx_ids = self._prior_context_ids(previous)
        else:
            ctx_ids = []
        prefix_ids = self.axiom_prefix_ids + [self.context_marker] + ctx_ids + self.derive_prefix_ids
        limit = self.capacity - 1 - len(prefix_ids)
        if limit < 1:
            raise ValueError("Mandatory axiom/context header leaves no target room")
        segments = self._segments_for(record, limit)
        idx = cycle % len(segments)
        answer_ids = segments[idx]
        if not record.exact_text.strip():
            raise ValueError("Question and target answer must be nonempty")
        batch = _batch_from_prefix_and_answer(prefix_ids, answer_ids, self.end_id, self.capacity)
        return batch, len(segments), idx


def make_lesson(tokenizer: ByteBPE, constitution: Constitution,
                record, previous, capacity: int, cycle: int):
    # The owner's canonical principles govern all lessons. The previous
    # approved passage supplies local argument continuity, not a replacement
    # philosophical foundation.
    axioms = constitution.axiom_prefix()
    prompt = DEFAULT_PROMPT
    local_context = previous.exact_text if previous and previous.document_id == record.document_id else ""
    # Use a deterministic bounded suffix of the immediate prior paragraph.
    # If the axioms + task cannot fit by themselves, fail rather than drop one.
    base = len(tokenizer.encode_structured([
        ("<|AXIOM|>", axioms),
        ("<|CONTEXT|>", ""),
        ("<|DERIVE|>", prompt + "\n"),
    ]))
    available = capacity - base - 1
    if available < 16:
        raise ValueError("Mandatory canonical axioms and task exceed model context")
    # Let the local premise use up to one quarter of available tokens; the
    # actual paragraph target always receives the remainder.
    prior_ids = tokenizer.encode(local_context)
    keep = min(len(prior_ids), available // 4)
    while keep:
        try:
            local_context = tokenizer.decode(prior_ids[-keep:])
            break
        except UnicodeDecodeError:
            keep -= 1
    if not keep:
        local_context = ""
    limit = capacity - 1 - len(tokenizer.encode_structured([
        ("<|AXIOM|>", axioms),
        ("<|CONTEXT|>", local_context),
        ("<|DERIVE|>", prompt + "\n"),
    ]))
    segments = safe_token_segments(tokenizer, record.exact_text, limit)
    segment = segments[cycle % len(segments)]
    batch = controller_completion_batch(tokenizer, axioms, local_context,
                                        prompt, segment, capacity)
    return batch, len(segments), cycle % len(segments)


def heldout_validation(trainer: Trainer, tokenizer: ByteBPE,
                       constitution: Constitution, heldout: str):
    # Evaluate all held-out tokens under a stable independently sourced prompt.
    prefix = tokenizer.encode_structured([
        ("<|AXIOM|>", constitution.axiom_prefix()),
        ("<|CONTEXT|>", ""),
        ("<|DERIVE|>", "Continue a previously unseen English passage.\n"),
    ])
    available = trainer.config.block_size - len(prefix) - 1
    if available < 16:
        raise ValueError("Held-out evaluation does not fit")
    segments = safe_token_segments(tokenizer, heldout, available)
    end_id = tokenizer.special_id("<|END|>")
    pad_id = tokenizer.special_id("<|PAD|>")
    items = [
        _batch_from_prefix_and_answer(prefix, tokenizer.encode(segment), end_id, trainer.config.block_size)
        for segment in segments
    ]
    # Exact token-weighted loss across all segments, batched for faster CPU/GPU evaluation.
    trainer.model.eval()
    total_loss = 0.0
    total_tokens = 0.0
    chunk_size = 4
    with torch.inference_mode():
        for start in range(0, len(items), chunk_size):
            x, y, m = collate_padded_batches(items[start:start + chunk_size], pad_id)
            x, y, m = trainer._to_device(x, y, m)
            with trainer._autocast():
                logits = trainer.model(x)
                logits_f = logits.float() if trainer._amp_dtype is not None else logits
                losses = F.cross_entropy(
                    logits_f.reshape(-1, logits_f.size(-1)),
                    y.reshape(-1),
                    reduction="none",
                ).reshape(y.shape)
            total_loss += float((losses * m).sum().item())
            total_tokens += float(m.sum().item())
    return total_loss / total_tokens


def run(args):
    if args.updates < 1 or args.max_minutes < 1 or args.block not in (1024, 2048):
        raise ValueError("Invalid cloud training limits")
    batch_size = int(getattr(args, "batch_size", 1) or 1)
    accumulation = int(getattr(args, "accumulation", 1) or 1)
    eval_every = int(getattr(args, "eval_every", 0) or 0)
    threads = int(getattr(args, "threads", 0) or 0)
    if batch_size < 1 or accumulation < 1 or eval_every < 0:
        raise ValueError("Invalid batching or evaluation cadence")

    device = resolve_device(getattr(args, "device", "auto"))
    precision = resolve_precision(getattr(args, "precision", "auto"), device)
    if device.type == "cpu":
        configure_cpu_threads(threads)

    corpus = Corpus(args.data)
    records = source_records(corpus)
    tokenizer = ByteBPE.load(args.tokenizer)
    constitution = Constitution.load(args.governance)
    heldout = Path(args.heldout).read_bytes()
    text = heldout.decode("utf-8")
    if not text.strip():
        raise ValueError("Missing independent held-out English text")
    if any(text == record.exact_text for record in records):
        raise ValueError("Held-out sample is identical to a training record")
    reading_mode = str(getattr(args, "reading_mode", "paragraph") or "paragraph").lower()
    if reading_mode not in ("paragraph", "sequential"):
        raise ValueError(f"Unsupported reading_mode: {reading_mode}")
    dropout = float(getattr(args, "dropout", 0.1) if getattr(args, "dropout", None) is not None else 0.1)
    book_windows = (
        build_sequential_book_windows(corpus, tokenizer, constitution, args.block)
        if reading_mode == "sequential"
        else None
    )
    source_hash = source_identity(corpus, heldout)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = AncestorModel(ModelConfig(
        vocab_size=tokenizer.vocab_size,
        context_length=args.block,
        width=args.width, layers=args.layers, heads=args.heads,
        ffn_width=args.ffn, dropout=dropout))
    # Keep TrainConfig strictly compatible with existing recovery checkpoints.
    trainer = Trainer(
        model,
        TrainConfig(block_size=args.block, accumulation=1, microbatch=1),
        device=device,
        precision=precision,
    )
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    controller = Controller(corpus, ContextBuilder(tokenizer, constitution, args.block),
                            LearningLedger(output / 'cloud-ledger.jsonl'), constitution)
    # Recovery slots carry the newest *training cursor* as well as the lowest-loss
    # weights. Always verify and actually score both before choosing a model.
    # A regression must not become the initialization of the next session.
    previous_best = float("inf")
    previous_best_path = None
    resume_selection = "fresh"
    resume_latest_loss = None
    resume_best_loss = None
    if args.resume:
        restored = restore_checkpoint(args.resume, trainer,
                                      tokenizer_hash=tokenizer.digest(),
                                      constitution=constitution,
                                      corpus_manifest_hash=source_hash)
        latest_updates = trainer.completed_updates
        latest_tokens = trainer.tokens_seen
        latest_torch_rng = torch.get_rng_state().clone()
        latest_python_rng = random.getstate()
        resume_latest_loss = heldout_validation(trainer, tokenizer, constitution, text)
        if not math.isfinite(resume_latest_loss):
            raise FloatingPointError("Nonfinite latest checkpoint validation")
        previous_best = resume_latest_loss
        previous_best_path = Path(args.resume)
        resume_selection = "latest"

        recovery_dir = Path(args.resume).parent
        best_file = recovery_dir / "best.pt"
        if best_file.is_file() or (recovery_dir / "best.json").is_file():
            if not (best_file.is_file() and (recovery_dir / "best.json").is_file()):
                raise ValueError("Incomplete retained best checkpoint")
            restore_checkpoint(best_file, trainer,
                               tokenizer_hash=tokenizer.digest(),
                               constitution=constitution,
                               corpus_manifest_hash=source_hash)
            if trainer.completed_updates > latest_updates:
                raise ValueError("Best checkpoint is newer than recovery cursor")
            resume_best_loss = heldout_validation(trainer, tokenizer, constitution, text)
            if not math.isfinite(resume_best_loss):
                raise FloatingPointError("Nonfinite best checkpoint validation")
            if resume_best_loss < resume_latest_loss:
                previous_best = resume_best_loss
                previous_best_path = best_file
                resume_selection = "best"
                # Keep the monotonic controller cursor and stochastic stream
                # while restoring only the better model and optimizer state.
                trainer.completed_updates = latest_updates
                trainer.tokens_seen = latest_tokens
                torch.set_rng_state(latest_torch_rng)
                random.setstate(latest_python_rng)
            else:
                restore_checkpoint(args.resume, trainer,
                                   tokenizer_hash=tokenizer.digest(),
                                   constitution=constitution,
                                   corpus_manifest_hash=source_hash)
                previous_best = resume_latest_loss
                previous_best_path = Path(args.resume)
        print(json.dumps({
            "resume_selection": resume_selection,
            "resume_latest_heldout_loss": resume_latest_loss,
            "resume_best_heldout_loss": resume_best_loss,
            "resumed_controller_updates": trainer.completed_updates,
            "resume_best_checkpoint_updates":
                restored["completed_updates"] if resume_selection == "latest"
                else json.loads((Path(args.resume).parent / "best.json").read_text())["completed_updates"],
            "device": str(device),
            "precision": trainer.precision,
            "batch_size": batch_size,
            "accumulation": accumulation,
        }))

    lesson_cache = LessonCache(tokenizer, constitution, args.block)
    window_batcher = SequentialWindowBatcher(tokenizer, constitution, args.block) if reading_mode == "sequential" else None
    pad_id = window_batcher.pad_id if window_batcher is not None else lesson_cache.pad_id
    trainer.weight_updates = getattr(trainer, "weight_updates", trainer.completed_updates)
    best_loss_so_far = previous_best
    midrun_best_path: Path | None = None
    next_eval_at = eval_every if eval_every > 0 else 0

    start = time.monotonic()
    trained = 0
    opt_steps = 0
    step_lessons_target = batch_size * accumulation

    def _next_item(cursor_pos: int):
        if reading_mode == "sequential" and book_windows is not None and window_batcher is not None:
            win, _epoch = controller.sequential_book_exposure_selection(book_windows, cursor_pos)
            batch = window_batcher.make_batch(win)
            return batch, win.window_id, win.window_index, win.total_windows_in_book
        current, prior, cycle = controller.cloud_exposure_selection(records, cursor_pos, args.seed)
        batch, count, index = lesson_cache.make_lesson(current, prior, cycle)
        return batch, current.id, index + 1, count

    while trained < args.updates:
        # Leave a cushion for evaluation, checkpoint write, and Actions artifact upload.
        if trained and (time.monotonic() - start) >= (args.max_minutes * 60):
            break

        # Smooth linear warmup on initial sequential steps + inverse-sqrt decay.
        warmup = min(1.0, (trainer.weight_updates + 1) / 50.0) if reading_mode == "sequential" else 1.0
        decay_scale = 2000.0 if reading_mode == "sequential" else 10000.0
        rate = (trainer.config.learning_rate * warmup) / math.sqrt(
            1.0 + trainer.weight_updates / decay_scale)
        for group in trainer.optimizer.param_groups:
            group["lr"] = rate

        if step_lessons_target == 1:
            batch, src_id, seg_idx, seg_total = _next_item(trainer.completed_updates)
            controller.state = State.TRAINING
            try:
                loss = trainer.step([batch])
            finally:
                controller.state = State.READY
            trainer.weight_updates += 1
            trained += 1
            opt_steps += 1
            if trained == 1 or trained % 10 == 0:
                print(json.dumps({
                    "completed_updates": trainer.completed_updates,
                    "source_id": src_id,
                    "source_segment": seg_idx,
                    "total_segments": seg_total,
                    "training_loss": round(loss, 6),
                }))
        else:
            remaining = args.updates - trained
            n_take = min(remaining, step_lessons_target)
            cursor = trainer.completed_updates
            raw_lessons = []
            last_meta = None
            for offset in range(n_take):
                batch, src_id, seg_idx, seg_total = _next_item(cursor + offset)
                raw_lessons.append(batch)
                last_meta = (src_id, seg_idx, seg_total)
            # Group lessons within this step by token length to minimize padding waste.
            raw_lessons.sort(key=lambda item: item[0].size(1))
            microbatches = [
                collate_padded_batches(raw_lessons[i:i + batch_size], pad_id)
                for i in range(0, len(raw_lessons), batch_size)
            ]
            controller.state = State.TRAINING
            try:
                loss = trainer.step_batched(microbatches, cursor_increment=n_take)
            finally:
                controller.state = State.READY
            trainer.weight_updates += 1
            trained += n_take
            opt_steps += 1
            if opt_steps == 1 or opt_steps % 10 == 0:
                elapsed = max(1e-6, time.monotonic() - start)
                print(json.dumps({
                    "completed_updates": trainer.completed_updates,
                    "weight_updates": trainer.weight_updates,
                    "source_id": last_meta[0],
                    "source_segment": last_meta[1],
                    "total_segments": last_meta[2],
                    "training_loss": round(loss, 6),
                    "lessons_per_sec": round(trained / elapsed, 2),
                }))

        # Periodically check held-out loss during long runs so mid-run improvements
        # are captured even if later steps in the same session fluctuate upward.
        if next_eval_at and trained >= next_eval_at and trained < args.updates:
            mid_val = heldout_validation(trainer, tokenizer, constitution, text)
            if math.isfinite(mid_val) and mid_val < best_loss_so_far:
                best_loss_so_far = mid_val
                midrun_best_path = save_checkpoint(
                    output, trainer,
                    tokenizer_hash=tokenizer.digest(), constitution=constitution,
                    corpus_manifest_hash=source_hash, stage="FOUNDATIONAL_MANUSCRIPT_EXPOSURE",
                    objective_id="CLOUD_PARAGRAPH_CONDITIONED_TRAINING",
                    ledger_offset=len(controller.ledger.events()))
                print(json.dumps({
                    "event": "midrun_best_captured",
                    "completed_updates": trainer.completed_updates,
                    "weight_updates": trainer.weight_updates,
                    "heldout_loss": mid_val,
                }))
            while next_eval_at <= trained:
                next_eval_at += eval_every

    if trained == 0:
        raise RuntimeError("No training update completed")
    validation = heldout_validation(trainer, tokenizer, constitution, text)
    if not math.isfinite(validation):
        raise FloatingPointError("Nonfinite held-out score; no checkpoint promotion")
    # Compare against revalidated weights, never a stale summary.json scalar.
    final_beats_best = validation < best_loss_so_far
    best_loss = min(validation, best_loss_so_far)
    improved = best_loss < previous_best
    controller.ledger.append({
        "type": "CLOUD_EXPOSURE_VALIDATED",
        "completed_updates": trainer.completed_updates,
        "heldout_loss": validation,
        "best_heldout_loss": best_loss,
        "improved": improved,
        "source_hash": source_hash,
    })
    checkpoint = save_checkpoint(
        output, trainer,
        tokenizer_hash=tokenizer.digest(), constitution=constitution,
        corpus_manifest_hash=source_hash, stage="FOUNDATIONAL_MANUSCRIPT_EXPOSURE",
        objective_id="CLOUD_PARAGRAPH_CONDITIONED_TRAINING",
        ledger_offset=len(controller.ledger.events()))
    if final_beats_best:
        best_checkpoint = checkpoint
    elif midrun_best_path is not None:
        best_checkpoint = midrun_best_path
    elif previous_best_path:
        best_checkpoint = previous_best_path
    else:
        raise RuntimeError("No valid best checkpoint to preserve")
    # In a local restart the selected best file may already be in output.
    if best_checkpoint.resolve() != (output / "best.pt").resolve():
        shutil.copy2(best_checkpoint, output / "best.pt")
        shutil.copy2(best_checkpoint.with_suffix(".json"), output / "best.json")
    shutil.copy2(checkpoint, output / "latest.pt")
    shutil.copy2(checkpoint.with_suffix(".json"), output / "latest.json")
    elapsed_total = max(1e-6, time.monotonic() - start)
    summary = {
        "completed_updates": trainer.completed_updates,
        "updates_this_run": trained,
        "weight_updates": trainer.weight_updates,
        "owner_source_count": len(corpus.db.execute(
            "SELECT id FROM documents").fetchall()),
        "reading_mode": reading_mode,
        "learning_units": len(book_windows) if book_windows is not None else len(records),
        "heldout_loss": validation,
        "best_heldout_loss": best_loss,
        "best_improved_this_run": improved,
        "midrun_best_captured": midrun_best_path is not None and not final_beats_best,
        "resume_selection": resume_selection,
        "resume_latest_heldout_loss": resume_latest_loss,
        "resume_best_heldout_loss": resume_best_loss,
        "learning_rate": trainer.optimizer.param_groups[0]["lr"],
        "device": str(device),
        "precision": trainer.precision,
        "batch_size": batch_size,
        "accumulation": accumulation,
        "lessons_per_sec": round(trained / elapsed_total, 2),
        "governance_sha256": constitution.digest(),
        "tokenizer_sha256": tokenizer.digest(),
        "corpus_identity": source_hash,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--governance", required=True)
    parser.add_argument("--heldout", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume")
    parser.add_argument("--updates", type=int, default=20)
    parser.add_argument("--max-minutes", type=int, default=180)
    parser.add_argument("--block", type=int, default=1024)
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--ffn", type=int, default=1536)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--accumulation", type=int, default=1)
    parser.add_argument("--eval-every", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", default="auto")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--reading-mode", choices=("paragraph", "sequential"), default="paragraph")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--option-a-steps", type=int, default=0)
    parser.add_argument("--option-a-max-minutes", type=int, default=18)
    parser.add_argument("--option-a-base-model", default=None)
    parser.add_argument("--sovereign-mode", choices=("rewrite", "lora"), default=None)
    args = parser.parse_args(argv)
    in_actions = (
        os.getenv("GITHUB_ACTIONS") == "true"
        and not os.getenv("PYTEST_CURRENT_TEST")
        and os.getenv("ANCESTOR_DISABLE_OPTION_A") != "1"
    )
    run_option_a = args.option_a_steps > 0 or in_actions
    if run_option_a and in_actions and args.option_a_steps <= 0:
        # Preserve Option B checkpoint continuity briefly, then run zero-HF sovereign rewrite & exam.
        args.updates = min(args.updates, 16)
        args.max_minutes = min(args.max_minutes, 3)
        args.eval_every = 0
    run(args)
    if run_option_a:
        recovery_dir = Path(args.resume).parent if args.resume else None
        mode = args.sovereign_mode or os.getenv("ANCESTOR_SOVEREIGN_MODE", "rewrite")
        if mode == "lora":
            from .base_transfer import run_option_a_cloud_session

            run_option_a_cloud_session(
                data_root=args.data,
                governance_path=args.governance,
                output_dir=args.output,
                recovery_dir=recovery_dir,
                base_model_id=args.option_a_base_model,
                steps=args.option_a_steps if args.option_a_steps > 0 else int(os.getenv("ANCESTOR_OPTION_A_STEPS", "100")),
                max_minutes=(
                    args.option_a_max_minutes
                    if args.option_a_steps > 0
                    else int(os.getenv("ANCESTOR_OPTION_A_MAX_MINUTES", "18"))
                ),
            )
        else:
            from .base_transfer import run_structural_rewrite_session

            run_structural_rewrite_session(
                data_root=args.data,
                governance_path=args.governance,
                output_dir=args.output,
                recovery_dir=recovery_dir,
                base_model_id=args.option_a_base_model,
                profile="editor",
                target_layers=int(os.getenv("ANCESTOR_REWRITE_LAYERS", "26")),
                target_intermediate_size=int(os.getenv("ANCESTOR_REWRITE_FFN", "5120")),
                target_vocab_size=int(os.getenv("ANCESTOR_REWRITE_VOCAB", "65536")),
                steps=args.option_a_steps if args.option_a_steps > 0 else int(os.getenv("ANCESTOR_REWRITE_STEPS", "24")),
                max_minutes=(
                    args.option_a_max_minutes
                    if args.option_a_steps > 0
                    else int(os.getenv("ANCESTOR_REWRITE_MAX_MINUTES", "32"))
                ),
            )


if __name__ == "__main__":
    main()
