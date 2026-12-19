"""Bounded autonomous task decomposition and worker-clone pool for IKE.

Pure Python stdlib (no torch dependency) so it runs identically on desktop,
server, or constrained devices like KaiOS/Termux. Shares one inference callable
across pooled lightweight worker contexts instead of duplicating model weights.

Invariants:
  - max_depth defaults to 1: parent IKE can spawn worker clones; workers cannot
    spawn nested workers (prevents fork bombs).
  - Every worker receives a locked, read-only SharedBrief so independent
    sections stay consistent in facts, tone, and boundaries.
  - Every worker output passes a deterministic verify_fn gate before assembly;
    rejected drafts retry up to budget.per_worker_passes with feedback.
  - Every lifecycle transition emits a structured Event into an append-only
    EventLog (in-memory and optional JSONL file) for live, hands-off visibility.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable


class RecursionGuardError(RuntimeError):
    """Raised when a worker attempts to spawn beyond budget.max_depth."""


@dataclass(frozen=True)
class WorkerBudget:
    max_depth: int = 1
    max_workers: int = 2
    max_subtasks: int = 12
    per_worker_tokens: int = 512
    per_worker_seconds: float = 90.0
    per_worker_passes: int = 2


@dataclass(frozen=True)
class SharedBrief:
    goal: str
    constraints: tuple[str, ...] = ()
    facts: tuple[str, ...] = ()
    tone: str = ""

    def render(self) -> str:
        lines = [f"GOAL: {self.goal}"]
        if self.tone:
            lines.append(f"TONE: {self.tone}")
        if self.facts:
            lines.append("LOCKED FACTS:")
            lines.extend(f"- {fact}" for fact in self.facts)
        if self.constraints:
            lines.append("CONSTRAINTS:")
            lines.extend(f"- {rule}" for rule in self.constraints)
        return "\n".join(lines)


@dataclass(frozen=True)
class Subtask:
    task_id: str
    index: int
    title: str
    instructions: str
    depth: int = 1
    depends_on: tuple[str, ...] = ()


@dataclass
class WorkerResult:
    task_id: str
    index: int
    title: str
    status: str  # "passed" | "failed"
    output: str
    attempts: int
    duration_s: float
    error: str = ""
    depth: int = 1


@dataclass
class OrchestrationReport:
    goal: str
    brief: SharedBrief
    subtasks: list[Subtask]
    results: list[WorkerResult]
    assembled: str
    missing_task_ids: list[str]
    events: list[dict[str, Any]]
    total_duration_s: float


class EventLog:
    """Thread-safe append-only event stream with optional JSONL persistence."""

    def __init__(
        self,
        jsonl_path: str | Path | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._events: list[dict[str, Any]] = []
        self._jsonl_path = Path(jsonl_path) if jsonl_path else None
        self._on_event = on_event
        if self._jsonl_path is not None:
            self._jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, kind: str, **payload: Any) -> dict[str, Any]:
        event = {
            "ts": round(time.time(), 3),
            "kind": kind,
            **payload,
        }
        with self._lock:
            self._events.append(event)
            if self._jsonl_path is not None:
                with self._jsonl_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(event, ensure_ascii=False) + "\n")
        if self._on_event is not None:
            self._on_event(event)
        return event

    def snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._events)


def format_event(event: dict[str, Any]) -> str:
    """Compact one-line formatter for terminal or flip-phone SSH tailing."""
    kind = event.get("kind", "event")
    tid = event.get("task_id", "")
    title = event.get("title", "")
    if kind == "plan_created":
        return f"[PLAN] {event.get('subtask_count', 0)} subtasks | workers={event.get('max_workers', 1)}"
    if kind == "worker_spawned":
        return f"[SPAWN] {tid} ({title}) attempt {event.get('attempt', 1)}"
    if kind == "worker_passed":
        return f"[PASS]  {tid} ({title}) {event.get('duration_s', 0):.2f}s"
    if kind == "worker_retry":
        return f"[RETRY] {tid} ({title}) reason={event.get('reason', '')}"
    if kind == "worker_rejected":
        return f"[FAIL]  {tid} ({title}) reason={event.get('reason', '')}"
    if kind == "merge_completed":
        return (
            f"[DONE]  passed={event.get('passed', 0)} "
            f"failed={event.get('failed', 0)} "
            f"total={event.get('total_duration_s', 0):.2f}s"
        )
    return f"[{kind.upper()}] {json.dumps(event, ensure_ascii=False)}"


def _parse_planner_output(raw: str, max_subtasks: int) -> list[Subtask]:
    """Parse JSON array or numbered list returned by a planner model."""
    text = raw.strip()
    if not text:
        return []

    # Try fenced or raw JSON array of {title, instructions}.
    json_match = re.search(r"\[.*\]", text, re.DOTALL)
    if json_match:
        try:
            data = json.loads(json_match.group(0))
            if isinstance(data, list):
                tasks: list[Subtask] = []
                for idx, item in enumerate(data[:max_subtasks]):
                    if isinstance(item, str) and item.strip():
                        title = item.strip()[:80]
                        tasks.append(Subtask(f"w{idx + 1:02d}", idx, title, item.strip()))
                    elif isinstance(item, dict):
                        title = str(item.get("title") or f"Section {idx + 1}").strip()
                        inst = str(item.get("instructions") or item.get("prompt") or title).strip()
                        if inst:
                            tasks.append(Subtask(f"w{idx + 1:02d}", idx, title, inst))
                if tasks:
                    return tasks
        except json.JSONDecodeError:
            pass

    # Fallback: numbered or bulleted outline lines.
    lines = [
        re.sub(r"^(?:\d+[.)]|[-*])\s*", "", ln).strip()
        for ln in text.splitlines()
        if re.match(r"^\s*(?:\d+[.)]|[-*])\s+\S", ln)
    ]
    return [
        Subtask(f"w{idx + 1:02d}", idx, ln[:80], ln)
        for idx, ln in enumerate(lines[:max_subtasks])
    ]


def default_decompose(
    goal: str,
    brief: SharedBrief,
    max_subtasks: int = 12,
    planner_fn: Callable[[str], str] | None = None,
) -> list[Subtask]:
    """Split a large goal into bounded Subtask records for worker clones."""
    if planner_fn is not None:
        prompt = (
            "Split the goal into independent ordered subtasks. "
            f"Return a JSON array of at most {max_subtasks} objects with keys "
            '"title" and "instructions". No commentary.\n\n'
            f"{brief.render()}"
        )
        planned = _parse_planner_output(planner_fn(prompt), max_subtasks)
        if planned:
            return planned

    # Explicit numbered/bulleted items in the user goal.
    explicit = _parse_planner_output(goal, max_subtasks)
    if len(explicit) >= 2:
        return explicit

    # Explicit "N chapters/sections/parts" phrasing (e.g., "write a 5 chapter book on ...").
    count_match = re.search(
        r"\b(\d{1,2})\s+(?:chapters?|sections?|parts?|steps?|modules?)\b",
        goal,
        re.IGNORECASE,
    )
    if count_match:
        n = max(1, min(max_subtasks, int(count_match.group(1))))
        label = "Chapter" if "chapter" in count_match.group(0).lower() else "Section"
        return [
            Subtask(
                task_id=f"w{idx + 1:02d}",
                index=idx,
                title=f"{label} {idx + 1}",
                instructions=f"Write {label} {idx + 1} of {n} for: {goal}",
            )
            for idx in range(n)
        ]

    # Multi-clause fallback split on semicolons.
    clauses = [c.strip() for c in re.split(r";+", goal) if c.strip()]
    if len(clauses) >= 2:
        return [
            Subtask(f"w{idx + 1:02d}", idx, cl[:80], cl)
            for idx, cl in enumerate(clauses[:max_subtasks])
        ]

    # Single indivisible goal.
    return [Subtask("w01", 0, goal.strip()[:80] or "Task 1", goal.strip())]


def default_verify(subtask: Subtask, output: str, brief: SharedBrief) -> tuple[bool, str]:
    """Minimal deterministic gate: reject empty outputs or placeholder stubs."""
    cleaned = output.strip()
    if not cleaned:
        return False, "empty_output"
    if re.search(r"\b(?:TODO|TBD|INSERT HERE)\b", cleaned):
        return False, "contains_placeholder"
    return True, "ok"


def build_worker_prompt(
    subtask: Subtask,
    brief: SharedBrief,
    feedback: str = "",
) -> str:
    """Build a lean, self-contained prompt keeping worker context small and fast."""
    parts = [
        brief.render(),
        "",
        f"ASSIGNED SUBTASK ({subtask.task_id}): {subtask.title}",
        subtask.instructions,
    ]
    if feedback:
        parts.extend(["", f"FIX REQUIRED FROM PREVIOUS PASS: {feedback}"])
    return "\n".join(parts)


class WorkerPool:
    """Executes decomposed subtasks across a bounded pool sharing one model runner."""

    def __init__(
        self,
        run_fn: Callable[..., str],
        budget: WorkerBudget | None = None,
        verify_fn: Callable[[Subtask, str, SharedBrief], tuple[bool, str]] | None = None,
        event_log: EventLog | None = None,
    ) -> None:
        self.run_fn = run_fn
        self.budget = budget or WorkerBudget()
        self.verify_fn = verify_fn or default_verify
        self.event_log = event_log or EventLog()

    def _run_one(self, subtask: Subtask, brief: SharedBrief) -> WorkerResult:
        if subtask.depth > self.budget.max_depth:
            raise RecursionGuardError(
                f"Worker {subtask.task_id} depth {subtask.depth} exceeds max_depth {self.budget.max_depth}"
            )
        start = time.monotonic()
        feedback = ""
        last_output = ""
        last_reason = ""
        attempts = 0

        for attempt in range(1, max(1, self.budget.per_worker_passes) + 1):
            attempts = attempt
            if (time.monotonic() - start) >= self.budget.per_worker_seconds:
                last_reason = "timeout_budget_exceeded"
                break
            self.event_log.emit(
                "worker_spawned",
                task_id=subtask.task_id,
                title=subtask.title,
                attempt=attempt,
                depth=subtask.depth,
            )
            prompt = build_worker_prompt(subtask, brief, feedback=feedback)
            try:
                last_output = str(
                    self.run_fn(
                        prompt,
                        max_tokens=self.budget.per_worker_tokens,
                        timeout_s=self.budget.per_worker_seconds,
                        subtask=subtask,
                        brief=brief,
                    )
                )
            except Exception as exc:
                last_reason = f"{type(exc).__name__}: {exc}"
                self.event_log.emit(
                    "worker_retry" if attempt < self.budget.per_worker_passes else "worker_rejected",
                    task_id=subtask.task_id,
                    title=subtask.title,
                    attempt=attempt,
                    reason=last_reason,
                )
                feedback = last_reason
                continue

            self.event_log.emit(
                "worker_checking",
                task_id=subtask.task_id,
                title=subtask.title,
                attempt=attempt,
            )
            ok, reason = self.verify_fn(subtask, last_output, brief)
            if ok:
                dur = round(time.monotonic() - start, 4)
                self.event_log.emit(
                    "worker_passed",
                    task_id=subtask.task_id,
                    title=subtask.title,
                    attempt=attempt,
                    duration_s=dur,
                )
                return WorkerResult(
                    task_id=subtask.task_id,
                    index=subtask.index,
                    title=subtask.title,
                    status="passed",
                    output=last_output.strip(),
                    attempts=attempts,
                    duration_s=dur,
                    depth=subtask.depth,
                )

            last_reason = reason
            feedback = reason
            self.event_log.emit(
                "worker_retry" if attempt < self.budget.per_worker_passes else "worker_rejected",
                task_id=subtask.task_id,
                title=subtask.title,
                attempt=attempt,
                reason=reason,
            )

        dur = round(time.monotonic() - start, 4)
        return WorkerResult(
            task_id=subtask.task_id,
            index=subtask.index,
            title=subtask.title,
            status="failed",
            output=last_output.strip(),
            attempts=attempts,
            duration_s=dur,
            error=last_reason or "verification_failed",
            depth=subtask.depth,
        )

    def run_goal(
        self,
        goal: str,
        *,
        brief: SharedBrief | None = None,
        subtasks: list[Subtask] | None = None,
        planner_fn: Callable[[str], str] | None = None,
        stitch_fn: Callable[[str, SharedBrief], str] | None = None,
    ) -> OrchestrationReport:
        """Decompose a goal, execute worker clones, verify outputs, and assemble."""
        t0 = time.monotonic()
        active_brief = brief or SharedBrief(goal=goal)
        plan = (
            list(subtasks[: self.budget.max_subtasks])
            if subtasks is not None
            else default_decompose(
                goal,
                active_brief,
                max_subtasks=self.budget.max_subtasks,
                planner_fn=planner_fn,
            )
        )
        for task in plan:
            if task.depth > self.budget.max_depth:
                raise RecursionGuardError(
                    f"Subtask {task.task_id} depth {task.depth} exceeds max_depth {self.budget.max_depth}"
                )

        self.event_log.emit(
            "plan_created",
            goal=goal,
            subtask_count=len(plan),
            max_workers=self.budget.max_workers,
            max_depth=self.budget.max_depth,
        )

        results: list[WorkerResult] = []
        workers = max(1, min(self.budget.max_workers, len(plan) or 1))
        if workers == 1:
            for task in plan:
                results.append(self._run_one(task, active_brief))
        else:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = [executor.submit(self._run_one, task, active_brief) for task in plan]
                for fut in as_completed(futures):
                    results.append(fut.result())

        # Deterministic ordering regardless of worker completion order.
        results.sort(key=lambda r: r.index)
        passed = [r for r in results if r.status == "passed"]
        missing = [r.task_id for r in results if r.status != "passed"]

        self.event_log.emit("merge_started", passed=len(passed), failed=len(missing))
        sections = [f"## {r.title}\n\n{r.output}" for r in passed]
        assembled = "\n\n".join(sections)
        if stitch_fn is not None and assembled:
            assembled = stitch_fn(assembled, active_brief)

        total_dur = round(time.monotonic() - t0, 4)
        self.event_log.emit(
            "merge_completed",
            passed=len(passed),
            failed=len(missing),
            total_duration_s=total_dur,
        )
        return OrchestrationReport(
            goal=goal,
            brief=active_brief,
            subtasks=plan,
            results=results,
            assembled=assembled,
            missing_task_ids=missing,
            events=self.event_log.snapshot(),
            total_duration_s=total_dur,
        )

    @staticmethod
    def to_dict(report: OrchestrationReport) -> dict[str, Any]:
        return asdict(report)
