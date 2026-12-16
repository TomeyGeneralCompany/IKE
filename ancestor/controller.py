"""Stage-gated educational controller centered on the owner's source corpus."""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from .corpus import Corpus
from .context import ContextBuilder, ContextWindow
from .governance import Constitution
from .ledger import LearningLedger, StageRequirement

class State(str, Enum):
    READY="READY"
    TRAINING="TRAINING"
    EXAMINING="EXAMINING"
    REMEDIATING="REMEDIATING"
    CHECKPOINTING="CHECKPOINTING"
    PAUSED="PAUSED"
    FAILED="FAILED"
    CERTIFIED="CERTIFIED"

@dataclass(frozen=True)
class Objective:
    objective_id: str
    record_id: str
    task: str
    required_dependencies: tuple[str,...] = ()

class Controller:
    def __init__(self, corpus: Corpus, context: ContextBuilder,
                 ledger: LearningLedger, constitution: Constitution):
        if context.constitution.digest() != constitution.digest():
            raise ValueError("Controller and context governance disagree")
        self.corpus=corpus
        self.context=context
        self.ledger=ledger
        self.constitution=constitution
        self.state=State.READY

    def formulate(self, objective: Objective, generation_reserve: int=128) -> ContextWindow:
        """Construct context with authoritative axioms and exact source prerequisites."""
        if self.state not in (State.READY,State.REMEDIATING):
            raise RuntimeError("Controller state does not permit objective formulation")
        required=[self.corpus.get(sid) for sid in objective.required_dependencies]
        current=self.corpus.get(objective.record_id)
        sources=[(record.id,record.exact_text) for record in [*required,current]]
        window=self.context.build(sources,objective.task,reserve=generation_reserve)
        if window.axiom_digest != self.constitution.digest():
            raise ValueError("Governance changed during context assembly")
        return window

    def record_coverage(self, objective: Objective):
        self.ledger.append({"type":"SOURCE_COVERED","source_id":objective.record_id,
                            "objective_id":objective.objective_id})

    def evaluate(self, exam_id: str, *, passed: bool, evidence: dict,
                 independent: bool):
        if not independent or not evidence:
            raise ValueError("Examinations require independent evidence")
        if "questions" not in evidence or "correct" not in evidence:
            raise ValueError("Missing examination counts")
        if evidence["questions"]<=0 or not 0<=evidence["correct"]<=evidence["questions"]:
            raise ValueError("Invalid examination evidence")
        self.ledger.append({"type":"EXAM_RESULT","exam_id":exam_id,
                            "passed":passed,"evidence":evidence,"independent":True})
        self.state=State.READY if passed else State.REMEDIATING

    def stage_gate(self, requirement: StageRequirement):
        self.ledger.advance(requirement)

    def diagnose(self, failure: str, prerequisite_ids: tuple[str,...]) -> dict:
        if self.state != State.REMEDIATING:
            raise RuntimeError("No failed objective to remediate")
        # No training method or weight resets are invented here.
        response={"failure":failure,"prerequisites":list(prerequisite_ids),
                  "action":"RETEACH_APPROVED_PREREQUISITES"}
        self.ledger.append({"type":"REMEDIATION_REQUESTED",**response})
        return response


    def cloud_exposure_selection(self, records, completed_updates: int, seed: int):
        """Authorize one source lesson under deterministic, replayed, shuffled epochs.

        This is exposure, not a stage advancement. Only run_stage with its exam
        banks may advance formal curriculum stages.
        """
        import random
        if self.state != State.READY:
            raise RuntimeError("Controller must be ready to authorize exposure")
        if completed_updates < 0 or not records:
            raise ValueError("Invalid training cursor or missing approved sources")
        if len({r.id for r in records}) != len(records):
            raise ValueError("Duplicate source record identifiers")
        epoch, slot = divmod(completed_updates, len(records))
        # Shuffle each full epoch; always revisit previously seen records.
        key = (seed, epoch, len(records), records[0].id, records[-1].id)
        if getattr(self, "_cloud_epoch_key", None) != key:
            permitted = {r[0] for r in self.corpus.db.execute("SELECT id FROM documents")}
            for r in records:
                if r.document_id not in permitted:
                    raise ValueError("Controller refused unapproved source")
            indices = list(range(len(records)))
            random.Random(f"{seed}:{epoch}:{self.constitution.digest()}").shuffle(indices)
            self._cloud_epoch_indices = indices
            self._cloud_epoch_key = key
        selected = self._cloud_epoch_indices[slot]
        current = records[selected]
        # The prior paragraph is the prior paragraph in its original document,
        # not the preceding position in the randomized training schedule.
        prev = records[selected - 1] if selected else None
        if prev is not None and prev.document_id != current.document_id:
            prev = None
        return current, prev, epoch

    def sequential_book_exposure_selection(self, windows, completed_updates: int):
        """Authorize the next continuous book window strictly top-to-bottom across owner books.

        Walks WORK-001 page 1 through the final page of the last book in exact manuscript order
        without randomly shuffling disconnected paragraph fragments.
        """
        if self.state != State.READY:
            raise RuntimeError("Controller must be ready to authorize exposure")
        if completed_updates < 0 or not windows:
            raise ValueError("Invalid training cursor or missing approved book windows")
        key = (len(windows), windows[0].window_id, windows[-1].window_id)
        if getattr(self, "_seq_window_key", None) != key:
            permitted = {r[0] for r in self.corpus.db.execute("SELECT id FROM documents")}
            seen: set[str] = set()
            for w in windows:
                if w.document_id not in permitted:
                    raise ValueError("Controller refused unapproved source")
                if w.window_id in seen:
                    raise ValueError("Duplicate book window identifier")
                seen.add(w.window_id)
            self._seq_window_key = key
        epoch, slot = divmod(completed_updates, len(windows))
        return windows[slot], epoch

    def protected_axiom_revision(self, *args, **kwargs):
        raise PermissionError("The educational controller has no authority to change axioms")

    def authorize_architecture_replacement(self, *args, **kwargs):
        raise PermissionError("Training cannot replace neural architecture")

    def authorize_transfer_session(self, base_model_id: str, constitution_digest: str) -> None:
        """Father gate: verify readiness, locked Constitution, and approved corpus before transfer."""
        if self.state != State.READY:
            raise RuntimeError("Controller must be ready to authorize Option A transfer")
        self.constitution.assert_same(constitution_digest)
        doc_count = len(self.corpus.db.execute("SELECT id FROM documents").fetchall())
        if doc_count < 1:
            raise ValueError("Controller refused transfer with empty approved corpus")
        self.ledger.append({
            "type": "OPTION_A_SESSION_AUTHORIZED",
            "base_model_id": base_model_id,
            "constitution_sha256": self.constitution.digest(),
            "approved_documents": doc_count,
        })

    def record_transfer_checkpoint(self, *, step: int, train_loss: float, val_loss: float, resumed: bool) -> None:
        self.ledger.append({
            "type": "OPTION_A_CHECKPOINT",
            "step": int(step),
            "train_loss": round(float(train_loss), 6),
            "val_loss": round(float(val_loss), 6),
            "resumed": bool(resumed),
            "constitution_sha256": self.constitution.digest(),
        })

    def record_transfer_exam(self, *, step: int, avg_tok_per_sec: float, avg_ttft_ms: float, exact_pass: int, exact_total: int) -> None:
        self.ledger.append({
            "type": "OPTION_A_EXAM_RECORDED",
            "step": int(step),
            "avg_tok_per_sec": round(float(avg_tok_per_sec), 2),
            "avg_ttft_ms": round(float(avg_ttft_ms), 2),
            "exact_pass": int(exact_pass),
            "exact_total": int(exact_total),
            "constitution_sha256": self.constitution.digest(),
        })

    def record_sovereign_rewrite(
        self,
        *,
        layers_before: int,
        layers_after: int,
        ffn_before: int,
        ffn_after: int,
        params_before: int,
        params_after: int,
        full_param_steps: int,
        mutated_tensors: int,
        total_tensors: int,
        ike_sha256: str,
    ) -> None:
        self.ledger.append({
            "type": "SOVEREIGN_REWRITE_RECORDED",
            "layers_before": int(layers_before),
            "layers_after": int(layers_after),
            "ffn_before": int(ffn_before),
            "ffn_after": int(ffn_after),
            "params_before": int(params_before),
            "params_after": int(params_after),
            "full_param_steps": int(full_param_steps),
            "mutated_tensors": int(mutated_tensors),
            "total_tensors": int(total_tensors),
            "ike_sha256": str(ike_sha256),
            "constitution_sha256": self.constitution.digest(),
        })
