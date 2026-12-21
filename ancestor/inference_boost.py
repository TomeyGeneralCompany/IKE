"""Zero-GPU test-time compute scaling & execution-guided self-repair for IKE.

Makes an existing `.ike` binary punch well above its parameter count strictly in
Python code (no retraining, no GPU, no cloud runners):
- Execution-guided Python self-repair (`verify_and_repair_python`) using IKE's
  isolated `python3 -I` sandbox.
- Deliberative test-time compute (`/think <question>` -> Plan -> Draft -> Critique).
- Deterministic Best-of-N candidate scoring (`score_candidate_answer`).
"""

from __future__ import annotations

import ast
import re
import time
from typing import Any, Callable

from .agent_loop import run_python_sandbox, safe_calc


_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S | re.I)
_MATH_EXPR_RE = re.compile(
    r"(?<![A-Za-z0-9_.])(\(?\s*-?\d+(?:\.\d+)?(?:\s*[\+\-\*/\^]\s*\(?\s*-?\d+(?:\.\d+)?\)?){1,6}\s*\)?)"
)
_WORD_RE = re.compile(r"[a-z0-9]{3,}")
_BOILERPLATE_RE = re.compile(
    r"\b(?:as an ai|i cannot verify|i don't have access|i am unable to)\b",
    re.I,
)


def extract_python_code(text: str) -> str:
    """Extract runnable Python source from fenced markdown or raw code output."""
    raw = (text or "").strip()
    if not raw:
        return ""
    m = _CODE_FENCE_RE.search(raw)
    if m:
        return m.group(1).strip()
    if re.search(r"^(?:def |class |import |from |for |while |if |print\()", raw, re.M):
        return raw
    return ""


def verify_and_repair_python(
    task: str,
    draft_reply: str,
    generate_fn: Callable[[str], str | None],
    *,
    max_repairs: int = 1,
    timeout_s: float = 3.0,
) -> tuple[str, dict[str, Any]]:
    """Compile and sandbox-test generated Python code; feed exact errors back for self-repair."""
    current = (draft_reply or "").strip()
    meta: dict[str, Any] = {"checked": False, "passed": False, "repairs": 0, "error": ""}

    for attempt in range(max_repairs + 1):
        code = extract_python_code(current)
        if not code:
            return current, meta
        meta["checked"] = True
        try:
            ast.parse(code)
            syntax_err = ""
        except SyntaxError as exc:
            syntax_err = f"SyntaxError on line {exc.lineno}: {exc.msg}"

        if syntax_err:
            err_msg = syntax_err
            ok = False
        else:
            ok, out = run_python_sandbox(code, timeout_s=timeout_s)
            err_msg = "" if ok else out

        if ok:
            meta["passed"] = True
            meta["error"] = ""
            return current, meta

        meta["error"] = err_msg
        if attempt >= max_repairs:
            return current, meta

        repair_prompt = (
            "The Python code you drafted failed local verification.\n"
            f"Original task: {task}\n\n"
            f"Draft code:\n```python\n{code}\n```\n\n"
            f"Exact error:\n{err_msg}\n\n"
            "Fix the bug and return ONLY the corrected, runnable Python code."
        )
        repaired = generate_fn(repair_prompt)
        if not repaired or not repaired.strip():
            return current, meta
        current = repaired.strip()
        meta["repairs"] = attempt + 1

    return current, meta


def _verified_math_notes(question: str) -> str:
    """Detect inline arithmetic expressions and compute exact values via safe_calc."""
    notes: list[str] = []
    seen: set[str] = set()
    for m in _MATH_EXPR_RE.finditer(question or ""):
        expr = m.group(1).strip()
        if expr in seen or not any(op in expr for op in "+-*/^"):
            continue
        # Avoid dates like 2026-12-21
        if re.fullmatch(r"\d{4}-\d{1,2}-\d{1,2}", expr):
            continue
        seen.add(expr)
        try:
            val = safe_calc(expr)
            notes.append(f"{expr} = {val}")
        except Exception:
            continue
        if len(notes) >= 4:
            break
    return "; ".join(notes)


def score_candidate_answer(question: str, candidate: str) -> float:
    """Score a candidate reply deterministically for Best-of-N selection."""
    text = (candidate or "").strip()
    if not text:
        return -100.0
    score = 0.0
    words = _WORD_RE.findall(text.lower())
    q_words = set(_WORD_RE.findall((question or "").lower()))
    # 1. Grounding overlap with question terms
    if q_words and words:
        overlap = len(q_words & set(words)) / max(1, min(len(q_words), 10))
        score += overlap * 3.0
    # 2. Clean sentence closure (penalize truncated mid-sentence cutoffs)
    if text[-1] in ".!?\"')]}":
        score += 1.5
    else:
        score -= 2.0
    # 3. Healthy substance without bloat
    if 12 <= len(words) <= 220:
        score += 1.5
    elif len(words) < 5:
        score -= 1.5
    # 4. Penalize repetition loops (repeated 4-grams)
    if len(words) >= 12:
        ngrams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
        unique_ratio = len(set(ngrams)) / max(1, len(ngrams))
        if unique_ratio < 0.72:
            score -= 5.0 * (0.72 - unique_ratio)
    # 5. Penalize generic refusal boilerplate
    if _BOILERPLATE_RE.search(text):
        score -= 2.5
    return round(score, 4)


def best_of_n_select(question: str, candidates: list[str]) -> str:
    """Return the highest-scoring non-empty candidate answer."""
    valid = [c.strip() for c in candidates if c and c.strip()]
    if not valid:
        return ""
    if len(valid) == 1:
        return valid[0]
    return max(valid, key=lambda c: score_candidate_answer(question, c))


def run_deliberation(
    question: str,
    generate_fn: Callable[[str], str | None],
    *,
    memory_context: str = "",
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[str, dict[str, Any]]:
    """CPU-friendly 3-pass test-time compute scaling: Plan -> Draft -> Critique & Polish."""
    t0 = time.perf_counter()
    events: list[dict[str, Any]] = []

    def _emit(kind: str, **payload: Any) -> None:
        ev = {"ts": round(time.time(), 3), "kind": kind, **payload}
        events.append(ev)
        if on_event is not None:
            try:
                on_event(ev)
            except Exception:
                pass

    _emit("think_start", question=question[:160])
    math_notes = _verified_math_notes(question)
    context_block = ""
    if memory_context:
        context_block += f"{memory_context}\n\n"
    if math_notes:
        context_block += f"Verified local arithmetic: {math_notes}\n\n"

    # Pass 1: Compact 3-bullet decomposition plan
    plan_prompt = (
        f"{context_block}"
        "Break this request into 3 short, concrete reasoning steps (1 line each). "
        "Do not write the final answer yet.\n\n"
        f"Request: {question}\n\nPlan:"
    )
    plan = (generate_fn(plan_prompt) or "").strip()
    _emit("think_plan", preview=plan[:180])

    # Pass 2: Grounded full draft following the plan
    draft_prompt = (
        f"{context_block}"
        f"Request: {question}\n\n"
        f"Reasoning plan:\n{plan or 'Answer clearly and directly.'}\n\n"
        "Write a clear, thorough, direct answer following the plan above."
    )
    draft = (generate_fn(draft_prompt) or "").strip()
    _emit("think_draft", chars=len(draft))

    if not draft:
        return "", {"events": events, "math_notes": math_notes, "elapsed_s": round(time.perf_counter() - t0, 3)}

    # Pass 3: Self-critique & tighten (only keep polished version if verifier scores it >= draft)
    critique_prompt = (
        f"{context_block}"
        f"Original request: {question}\n\n"
        f"Draft answer:\n{draft}\n\n"
        "Check this draft for factual slips, missing steps, repetition, or vagueness. "
        "Return ONLY the improved, final answer (no meta commentary)."
    )
    polished = (generate_fn(critique_prompt) or "").strip()
    chosen = best_of_n_select(question, [draft, polished]) if polished else draft

    # If the answer contains Python code, automatically run sandbox self-repair!
    code_meta: dict[str, Any] = {}
    if extract_python_code(chosen):
        chosen, code_meta = verify_and_repair_python(question, chosen, generate_fn, max_repairs=1)

    elapsed = round(time.perf_counter() - t0, 3)
    _emit("think_done", elapsed_s=elapsed, chars=len(chosen), code_verified=bool(code_meta.get("passed")))
    return chosen, {
        "events": events,
        "plan": plan,
        "math_notes": math_notes,
        "code_verification": code_meta,
        "elapsed_s": elapsed,
    }
