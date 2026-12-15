"""Stage-gated, SQLite-checkpointed Sovereign Controller for Ancestor Personal Hub.

Proprietary implementation for Tomey General Company, LLC.
Executes every task through explicit deterministic stages:
    INGEST -> RETRIEVE -> PLAN -> WRITE -> REVIEW -> COMPLETE (or FAILED)

Key guarantees:
- Locks Constitution SHA-256 on every request before any backend call.
- Enforces exclusive active operating mode via ModeManager.
- Sandboxes the swappable InferenceBackend strictly as a linguistic renderer.
- Rejects and retries drafts that fail EpistemicGate (anti-bias, axioms,
  citations, English coherence, AST syntax, trading risk bounds).
- Retains full SQLite checkpoints and immutable event audit trail.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import threading
import time
import uuid

from .backends import BackendError, GenerationRequest, InferenceBackend, TransientBackendError
from .epistemic_gate import EpistemicGate, GateVerdict
from .governance import Constitution
from .modes import ModeManager
from .retrieval import CorpusRetriever, EvidenceItem, format_evidence_packet


class ControllerError(RuntimeError):
    """Unrecoverable controller or governance violation."""


class GateRejectedError(ControllerError):
    """Raised when no draft passed deterministic verification within max_attempts."""

    def __init__(self, message: str, verdict: GateVerdict, task_id: str):
        super().__init__(message)
        self.verdict = verdict
        self.task_id = task_id


@dataclass(frozen=True)
class HubTaskRequest:
    mode: str
    prompt: str
    context: dict = field(default_factory=dict)
    document_filter: str | None = None
    max_evidence: int = 6
    require_citations: bool | None = None
    max_tokens: int = 768
    temperature: float = 0.2
    max_attempts: int = 3
    task_id: str | None = None


@dataclass(frozen=True)
class HubTaskResult:
    task_id: str
    mode: str
    stage: str
    answer: str
    backend: str
    model: str
    constitution_sha256: str
    attempts: int
    evidence: tuple[dict, ...]
    verdict: dict
    latency_ms: int
    error: str = ""

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "mode": self.mode,
            "stage": self.stage,
            "answer": self.answer,
            "backend": self.backend,
            "model": self.model,
            "constitution_sha256": self.constitution_sha256,
            "attempts": self.attempts,
            "evidence": list(self.evidence),
            "verdict": self.verdict,
            "latency_ms": self.latency_ms,
            "error": self.error,
        }


MODE_DIRECTIVES: dict[str, str] = {
    "conversation": (
        "MODE: CONVERSATION.\n"
        "Respond in clear, concise, proper English. Reason directly from the owner's "
        "foundational axioms and any retrieved verified passages. Never insert corporate "
        "AI disclaimers, relativist hedging, or unsolicited lectures."
    ),
    "scholarship": (
        "MODE: SCHOLARSHIP & EXEGESIS.\n"
        "Answer strictly from the owner's verified manuscripts and locked axioms. "
        "Cite the exact retrieved [RECORD_ID] tags (e.g. [WORK-007:P-000014]) that support "
        "your claims. Never invent record IDs and never treat outside philosophies as equal authorities."
    ),
    "coding": (
        "MODE: CODING & SOFTWARE ENGINEERING.\n"
        "Write clean, production-grade, idiomatic code in proper English explanations. "
        "Every fenced ```python block MUST be syntactically valid Python 3.11. "
        "Respect the local workspace boundary and never emit destructive shell commands."
    ),
    "business": (
        "MODE: BUSINESS OPERATIONS (TOMEY GENERAL COMPANY, LLC).\n"
        "Draft clear, concrete, professionally written business deliverables using ONLY "
        "the verified facts supplied in context. Never include placeholder brackets like [INSERT ...], "
        "TBD, or invented pricing/legal terms."
    ),
    "trading": (
        "MODE: STOCK TRADING RESEARCH & RISK ANALYSIS.\n"
        "Provide disciplined analytical reasoning strictly bounded by the provided deterministic "
        "portfolio metrics and risk envelope. You CANNOT place live orders, claim trades were executed, "
        "fabricate market prices, or recommend bypassing stop-loss/position limits."
    ),
    "writing": (
        "MODE: AUTHORIAL WRITING.\n"
        "Write clear, structured, publication-grade English consistent with the owner's axioms "
        "and retrieved manuscripts. No unfinished placeholders or generic AI filler."
    ),
    "examination": (
        "MODE: EXAMINATION.\n"
        "Answer the examination question directly, accurately, and concisely in proper English, "
        "strictly adhering to the owner's axioms and retrieved evidence."
    ),
}


class HubController:
    """Crash-safe SQLite stage-gated controller governing all Personal Hub inference."""

    def __init__(
        self,
        *,
        db_path: str | Path,
        constitution: Constitution,
        retriever: CorpusRetriever,
        backend: InferenceBackend,
        mode_manager: ModeManager | None = None,
    ):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.constitution = constitution
        self.constitution_sha = constitution.digest()
        self.retriever = retriever
        self.backend = backend
        self.modes = mode_manager or ModeManager()
        self.gate = EpistemicGate(constitution)
        self._exec_lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path, timeout=30.0)
        con.row_factory = sqlite3.Row
        return con

    def _init_db(self) -> None:
        with self._connect() as con:
            con.executescript("""
                CREATE TABLE IF NOT EXISTS hub_tasks (
                    task_id TEXT PRIMARY KEY,
                    mode TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    context_json TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    constitution_sha256 TEXT NOT NULL,
                    backend_name TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    evidence_json TEXT NOT NULL DEFAULT '[]',
                    plan_text TEXT NOT NULL DEFAULT '',
                    draft_text TEXT NOT NULL DEFAULT '',
                    final_text TEXT NOT NULL DEFAULT '',
                    attempts INTEGER NOT NULL DEFAULT 0,
                    max_attempts INTEGER NOT NULL DEFAULT 3,
                    verdict_json TEXT NOT NULL DEFAULT '{}',
                    latency_ms INTEGER NOT NULL DEFAULT 0,
                    error TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS hub_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    attempt INTEGER NOT NULL,
                    event TEXT NOT NULL,
                    detail_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_hub_events_task ON hub_events(task_id, id);
            """)

    def _record_event(self, con: sqlite3.Connection, task_id: str, stage: str, attempt: int, event: str, detail: dict) -> None:
        con.execute(
            "INSERT INTO hub_events(task_id, stage, attempt, event, detail_json, created_at) VALUES(?,?,?,?,?,?)",
            (task_id, stage, attempt, event, json.dumps(detail, ensure_ascii=False), time.time()),
        )

    def _build_system_prompt(self, mode: str) -> str:
        axioms = "\n".join(f"- {a}" for a in self.constitution.axioms)
        reqs = "\n".join(f"{i}. {r}" for i, r in enumerate(self.constitution.requirements, start=1))
        mode_block = MODE_DIRECTIVES.get(mode, MODE_DIRECTIVES["conversation"])
        return (
            "You are Ancestor, the sovereign local AI engine owned exclusively by Tomey General Company, LLC.\n"
            "You operate strictly as a disciplined linguistic and analytical engine under the owner's "
            "immutable Constitution. You have ZERO authority to replace or relativize the owner's axioms.\n\n"
            f"LOCKED OWNER AXIOMS (SHA-256: {self.constitution_sha[:16]}):\n{axioms}\n\n"
            f"GOVERNING INTELLECTUAL REQUIREMENTS:\n{reqs}\n\n"
            f"{mode_block}\n\n"
            "STRICT OUTPUT RULES:\n"
            "- Write in clear, natural, proper English.\n"
            "- Never say 'As an AI', 'I cannot take a position', or 'people hold different views'.\n"
            "- Never fabricate source citations; only cite [RECORD_ID] tags present in VERIFIED EVIDENCE.\n"
            "- Output the direct answer only (no <think> blocks or meta-commentary)."
        )

    def _build_user_prompt(
        self,
        request: HubTaskRequest,
        evidence: list[EvidenceItem],
        plan: str,
        remediation: str = "",
    ) -> str:
        parts: list[str] = []
        if evidence:
            parts.append("=== VERIFIED OWNER EVIDENCE ===\n" + format_evidence_packet(evidence))
        if request.context:
            ctx_text = json.dumps(request.context, indent=2, ensure_ascii=False)
            if len(ctx_text) > 4000:
                ctx_text = ctx_text[:3997] + "..."
            parts.append("=== VERIFIED MODULE CONTEXT ===\n" + ctx_text)
        parts.append("=== DETERMINISTIC EXECUTION PLAN ===\n" + plan)
        parts.append("=== USER REQUEST ===\n" + request.prompt.strip())
        if remediation:
            parts.append("=== MANDATORY GATE REMEDIATION ===\n" + remediation)
        return "\n\n".join(parts)

    def _deterministic_plan(self, request: HubTaskRequest, evidence: list[EvidenceItem]) -> str:
        cite_req = self._should_require_citations(request, evidence)
        steps = [
            f"1. Operate strictly in `{request.mode}` mode under locked Constitution `{self.constitution_sha[:12]}`.",
            f"2. Ground reasoning in {len(evidence)} SHA-256 verified corpus record(s) plus provided module context.",
        ]
        if cite_req:
            steps.append("3. Cite exact retrieved [RECORD_ID] identifiers for every manuscript-grounded claim.")
        else:
            steps.append("3. Answer directly in proper English with zero foreign chatbot disclaimers or placeholders.")
        if request.mode == "coding":
            steps.append("4. Ensure every Python code block parses cleanly via AST and respects workspace boundaries.")
        elif request.mode == "trading":
            steps.append("4. Respect deterministic risk bounds; provide analysis only and never claim live execution.")
        elif request.mode == "business":
            steps.append("4. Use only supplied verified business facts; emit zero unfinished placeholders.")
        return "\n".join(steps)

    @staticmethod
    def _should_require_citations(request: HubTaskRequest, evidence: list[EvidenceItem]) -> bool:
        if request.require_citations is not None:
            return bool(request.require_citations)
        return request.mode == "scholarship" and len(evidence) > 0

    def swap_backend(self, new_backend: InferenceBackend) -> None:
        """Hot-swap the local language engine without altering governance, retrieval, or hub state."""
        self.backend = new_backend

    def run_task(self, request: HubTaskRequest) -> HubTaskResult:
        """Execute or resume a full stage-gated task with SQLite checkpoints and hard verification."""
        if not request.prompt or not request.prompt.strip():
            raise ControllerError("Prompt must be non-empty")
        if request.mode not in self.modes.available:
            raise ControllerError(f"Unapproved operating mode: {request.mode!r}")
        if request.max_attempts < 1 or request.max_attempts > 6:
            raise ControllerError("max_attempts must be between 1 and 6")

        # Verify Constitution integrity before any work.
        self.constitution.assert_same(self.constitution_sha)

        task_id = request.task_id or f"anc-{uuid.uuid4().hex[:12]}"
        now = time.time()

        # Enforce single active mode discipline across threads.
        with self._exec_lock:
            return self._run_task_locked(request, task_id, now)

    def _run_task_locked(self, request: HubTaskRequest, task_id: str, now: float) -> HubTaskResult:
        self.modes.activate(request.mode)
        try:
            with self._connect() as con:
                row = con.execute("SELECT * FROM hub_tasks WHERE task_id=?", (task_id,)).fetchone()
                if row is None:
                    con.execute(
                        """INSERT INTO hub_tasks(
                            task_id, mode, prompt, context_json, stage, constitution_sha256,
                            backend_name, model_id, max_attempts, created_at, updated_at
                        ) VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                        (
                            task_id,
                            request.mode,
                            request.prompt.strip(),
                            json.dumps(request.context, ensure_ascii=False),
                            "INGEST",
                            self.constitution_sha,
                            self.backend.name,
                            self.backend.model_id,
                            request.max_attempts,
                            now,
                            now,
                        ),
                    )
                    self._record_event(con, task_id, "INGEST", 0, "task_created", {
                        "mode": request.mode,
                        "prompt_sha256": sha256(request.prompt.strip().encode("utf-8")).hexdigest(),
                        "backend": self.backend.name,
                        "model": self.backend.model_id,
                    })
                    row = con.execute("SELECT * FROM hub_tasks WHERE task_id=?", (task_id,)).fetchone()
                elif row["stage"] == "COMPLETE":
                    return self._row_to_result(row)

            # STAGE 1: RETRIEVE (skip if resuming past RETRIEVE with stored evidence)
            stage = row["stage"]
            if stage == "INGEST":
                if request.max_evidence > 0:
                    evidence = self.retriever.search(
                        request.prompt,
                        limit=request.max_evidence,
                        document_id=request.document_filter,
                        include_prerequisites=True,
                    )
                else:
                    evidence = []
                evidence_dicts = [e.to_dict() for e in evidence]
                with self._connect() as con:
                    con.execute(
                        "UPDATE hub_tasks SET stage='RETRIEVE', evidence_json=?, updated_at=? WHERE task_id=?",
                        (json.dumps(evidence_dicts, ensure_ascii=False), time.time(), task_id),
                    )
                    self._record_event(con, task_id, "RETRIEVE", 0, "evidence_verified", {
                        "count": len(evidence),
                        "record_ids": [e.record_id for e in evidence],
                    })
                stage = "RETRIEVE"
            else:
                evidence_dicts = json.loads(row["evidence_json"])
                evidence = [
                    EvidenceItem(
                        record_id=d["record_id"],
                        document_id=d["document_id"],
                        document_title=d["document_title"],
                        paragraph_number=d["paragraph_number"],
                        kind=d["kind"],
                        exact_text=d["exact_text"],
                        text_sha=d["text_sha"],
                        score=d["score"],
                        is_prerequisite=bool(d.get("is_prerequisite", False)),
                    )
                    for d in evidence_dicts
                ]

            # STAGE 2: PLAN
            if stage in {"INGEST", "RETRIEVE"}:
                plan = self._deterministic_plan(request, evidence)
                with self._connect() as con:
                    con.execute(
                        "UPDATE hub_tasks SET stage='PLAN', plan_text=?, updated_at=? WHERE task_id=?",
                        (plan, time.time(), task_id),
                    )
                    self._record_event(con, task_id, "PLAN", 0, "plan_locked", {"plan": plan})
                stage = "PLAN"
            else:
                plan = row["plan_text"]

            # STAGES 3 & 4: WRITE -> REVIEW bounded retry loop
            system_prompt = self._build_system_prompt(request.mode)
            require_citations = self._should_require_citations(request, evidence)
            remediation = ""
            attempts_done = int(row["attempts"])
            total_latency = int(row["latency_ms"])
            last_verdict: GateVerdict | None = None
            last_draft = row["draft_text"]

            while attempts_done < request.max_attempts:
                attempts_done += 1
                user_prompt = self._build_user_prompt(request, evidence, plan, remediation=remediation)
                gen_req = GenerationRequest(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    max_tokens=request.max_tokens,
                    temperature=request.temperature if attempts_done == 1 else max(0.05, request.temperature * 0.5),
                )
                try:
                    gen = self.backend.generate(gen_req)
                except TransientBackendError as exc:
                    with self._connect() as con:
                        con.execute(
                            "UPDATE hub_tasks SET error=?, updated_at=? WHERE task_id=?",
                            (str(exc)[:500], time.time(), task_id),
                        )
                        self._record_event(con, task_id, "WRITE", attempts_done, "transient_backend_error", {
                            "error": str(exc)[:300],
                        })
                    raise
                except BackendError as exc:
                    with self._connect() as con:
                        con.execute(
                            "UPDATE hub_tasks SET stage='FAILED', error=?, updated_at=? WHERE task_id=?",
                            (str(exc)[:500], time.time(), task_id),
                        )
                        self._record_event(con, task_id, "WRITE", attempts_done, "backend_error", {
                            "error": str(exc)[:300],
                        })
                    raise

                total_latency += gen.latency_ms
                last_draft = gen.text

                with self._connect() as con:
                    con.execute(
                        """UPDATE hub_tasks
                           SET stage='REVIEW', draft_text=?, attempts=?, backend_name=?, model_id=?,
                               latency_ms=?, error='', updated_at=?
                           WHERE task_id=?""",
                        (last_draft, attempts_done, gen.backend, gen.model, total_latency, time.time(), task_id),
                    )
                    self._record_event(con, task_id, "WRITE", attempts_done, "draft_generated", {
                        "backend": gen.backend,
                        "model": gen.model,
                        "latency_ms": gen.latency_ms,
                        "chars": len(last_draft),
                    })

                verdict = self.gate.evaluate(
                    last_draft,
                    mode=request.mode,
                    evidence=evidence,
                    require_citations=require_citations,
                    expected_constitution_sha=self.constitution_sha,
                )
                last_verdict = verdict

                if verdict.passed:
                    with self._connect() as con:
                        con.execute(
                            """UPDATE hub_tasks
                               SET stage='COMPLETE', final_text=?, verdict_json=?, updated_at=?
                               WHERE task_id=?""",
                            (last_draft, json.dumps(verdict.to_dict(), ensure_ascii=False), time.time(), task_id),
                        )
                        self._record_event(con, task_id, "REVIEW", attempts_done, "gate_passed", verdict.to_dict())
                        final_row = con.execute("SELECT * FROM hub_tasks WHERE task_id=?", (task_id,)).fetchone()
                    return self._row_to_result(final_row)

                remediation = verdict.remediation_instruction
                with self._connect() as con:
                    con.execute(
                        "UPDATE hub_tasks SET verdict_json=?, updated_at=? WHERE task_id=?",
                        (json.dumps(verdict.to_dict(), ensure_ascii=False), time.time(), task_id),
                    )
                    self._record_event(con, task_id, "REVIEW", attempts_done, "gate_rejected", verdict.to_dict())

            assert last_verdict is not None
            err_msg = (
                f"Output rejected by deterministic EpistemicGate after {attempts_done} attempt(s): "
                + "; ".join(v.code for v in last_verdict.violations)
            )
            with self._connect() as con:
                con.execute(
                    "UPDATE hub_tasks SET stage='FAILED', error=?, updated_at=? WHERE task_id=?",
                    (err_msg[:500], time.time(), task_id),
                )
                self._record_event(con, task_id, "FAILED", attempts_done, "task_rejected", {"error": err_msg})
            raise GateRejectedError(err_msg, last_verdict, task_id)
        finally:
            self.modes.suspend()

    def get_task(self, task_id: str) -> dict:
        with self._connect() as con:
            row = con.execute("SELECT * FROM hub_tasks WHERE task_id=?", (task_id,)).fetchone()
            if row is None:
                raise KeyError(f"Unknown task_id: {task_id}")
            events = [
                {
                    "stage": e["stage"],
                    "attempt": e["attempt"],
                    "event": e["event"],
                    "detail": json.loads(e["detail_json"]),
                    "created_at": e["created_at"],
                }
                for e in con.execute(
                    "SELECT stage, attempt, event, detail_json, created_at FROM hub_events WHERE task_id=? ORDER BY id",
                    (task_id,),
                ).fetchall()
            ]
        data = self._row_to_result(row).to_dict()
        data["plan"] = row["plan_text"]
        data["draft"] = row["draft_text"]
        data["events"] = events
        return data

    def list_tasks(self, *, limit: int = 25) -> list[dict]:
        with self._connect() as con:
            rows = con.execute(
                """SELECT task_id, mode, prompt, stage, backend_name, model_id,
                          attempts, latency_ms, error, created_at, updated_at
                   FROM hub_tasks ORDER BY updated_at DESC LIMIT ?""",
                (max(1, min(limit, 200)),),
            ).fetchall()
        return [dict(r) for r in rows]

    @staticmethod
    def _row_to_result(row: sqlite3.Row) -> HubTaskResult:
        return HubTaskResult(
            task_id=row["task_id"],
            mode=row["mode"],
            stage=row["stage"],
            answer=row["final_text"],
            backend=row["backend_name"],
            model=row["model_id"],
            constitution_sha256=row["constitution_sha256"],
            attempts=int(row["attempts"]),
            evidence=tuple(json.loads(row["evidence_json"] or "[]")),
            verdict=json.loads(row["verdict_json"] or "{}"),
            latency_ms=int(row["latency_ms"]),
            error=row["error"],
        )
