"""Bounded sandboxed tool-calling agent loop for IKE.

Pure Python stdlib so it runs identically on CPU laptops, desktop builds, and
GitHub Actions with zero GPU requirement. Every tool runs inside the Father
Controller's explicit security boundaries:
  - File tools are strictly jailed to the owner's approved workspace directory.
  - Python execution runs in an isolated subprocess with a strict timeout.
  - Every step emits structured events for live UI visibility and auditability.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import json
import math
import operator
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable


TOOL_LINE_RE = re.compile(
    r"(?im)^\s*(?:ACTION|TOOL)\s*:\s*([a-z_][a-z0-9_]*)\s*(?:\||:|\s)\s*(.*?)\s*$"
)
FINAL_LINE_RE = re.compile(r"(?is)FINAL(?:\s+ANSWER)?\s*:\s*(.+)$")
CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S | re.I)

_SAFE_BINOPS: dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: lambda a, b: a ** b if abs(b) <= 64 else (_ for _ in ()).throw(ValueError("Exponent too large")),
}
_SAFE_UNARY: dict[type, Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_SAFE_FUNCS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "floor": math.floor,
    "ceil": math.ceil,
    "log": math.log,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
}
_SAFE_CONSTS: dict[str, float] = {"pi": math.pi, "e": math.e}


def safe_calc(expr: str) -> str:
    """Evaluate a mathematical expression safely via AST without eval()."""
    cleaned = (expr or "").strip().replace("^", "**")
    if not cleaned or len(cleaned) > 200:
        raise ValueError("Expression must be 1..200 characters.")
    tree = ast.parse(cleaned, mode="eval")

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name) and node.id in _SAFE_CONSTS:
            return _SAFE_CONSTS[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
            return _SAFE_BINOPS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY:
            return _SAFE_UNARY[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
            args = [_eval(a) for a in node.args]
            return _SAFE_FUNCS[node.func.id](*args)
        raise ValueError(f"Unsupported expression element: {type(node).__name__}")

    val = _eval(tree)
    if isinstance(val, float) and val.is_integer():
        return str(int(val))
    if isinstance(val, float):
        return f"{val:.8g}"
    return str(val)


def run_python_sandbox(code: str, *, timeout_s: float = 4.0) -> tuple[bool, str]:
    """Execute a short Python snippet in an isolated temporary directory."""
    snippet = (code or "").strip()
    if not snippet:
        return False, "No Python code provided."
    if re.search(r"\b(?:subprocess|socket|urllib|http\.client|shutil\.rmtree|os\.system|os\.remove)\b", snippet):
        return False, "Blocked: sandboxed python_run does not permit network, subprocess, or file deletion calls."
    with tempfile.TemporaryDirectory(prefix="ike-py-") as tmpdir:
        script = Path(tmpdir) / "snippet.py"
        script.write_text(snippet + "\n", encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script)],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return False, f"Timed out after {timeout_s:.1f}s."
    out = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()
    if proc.returncode == 0:
        return True, (out or "(executed cleanly with no stdout)")[:1600]
    detail = err or out or f"Exited with code {proc.returncode}"
    return False, detail[:1600]


@dataclass(frozen=True)
class ToolStep:
    step: int
    tool: str
    arg: str
    ok: bool
    output: str
    duration_s: float


@dataclass
class AgentReport:
    goal: str
    answer: str
    steps: list[ToolStep] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    total_duration_s: float = 0.0


class WorkspaceToolbox:
    """Owner-jailed toolset available to IKE during agentic tasks."""

    def __init__(
        self,
        workspace_dir: str | Path,
        *,
        memory=None,
        library_search_fn: Callable[[str], str] | None = None,
    ) -> None:
        self.workspace_dir = Path(workspace_dir).resolve()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.memory = memory
        self.library_search_fn = library_search_fn

    def _safe_path(self, rel: str) -> Path:
        raw = (rel or "").strip().strip("\"'")
        if not raw or raw in (".", "/"):
            return self.workspace_dir
        candidate = (self.workspace_dir / raw).resolve()
        if candidate != self.workspace_dir and self.workspace_dir not in candidate.parents:
            raise ValueError("Path escapes the approved IKE workspace.")
        return candidate

    def describe(self) -> str:
        lines = [
            "- calc | <math expression> : Exact AST arithmetic & math.",
            "- python_run | <python code> : Run and verify Python code in an isolated sandbox.",
            "- list_files | <subdir optional> : List files inside the approved workspace.",
            "- read_file | <relative path> : Read a text file from the approved workspace (up to 4000 chars).",
            "- search_files | <keyword> : Search text files inside the approved workspace.",
            "- write_note | <filename.md> :: <content> : Save a note or draft inside the workspace.",
        ]
        if self.library_search_fn is not None:
            lines.append("- library_search | <topic> : Search IKE's verified offline library.")
        if self.memory is not None:
            lines.append("- memory_recall | <topic> : Recall standing owner notes and past episodes.")
            lines.append("- memory_save | <fact> : Save an important fact to persistent memory.")
        return "\n".join(lines)

    def execute(self, name: str, arg: str) -> tuple[bool, str]:
        tool = (name or "").strip().lower()
        arg = (arg or "").strip()
        try:
            if tool == "calc":
                return True, safe_calc(arg)
            if tool == "python_run":
                m = CODE_BLOCK_RE.search(arg)
                return run_python_sandbox(m.group(1) if m else arg)
            if tool == "list_files":
                target = self._safe_path(arg)
                if not target.exists():
                    return False, f"Directory not found: {arg}"
                items = []
                for p in sorted(target.rglob("*")):
                    if p.name.startswith("."):
                        continue
                    rel = p.relative_to(self.workspace_dir)
                    items.append(f"{'[DIR] ' if p.is_dir() else ''}{rel}")
                    if len(items) >= 60:
                        items.append("... (truncated)")
                        break
                return True, "\n".join(items) if items else "(workspace is empty)"
            if tool == "read_file":
                target = self._safe_path(arg)
                if not target.is_file():
                    return False, f"File not found: {arg}"
                text = target.read_text(encoding="utf-8", errors="replace")
                return True, text[:4000] + ("\n... (truncated)" if len(text) > 4000 else "")
            if tool == "search_files":
                if not arg:
                    return False, "Provide a keyword to search."
                low = arg.lower()
                hits = []
                for p in sorted(self.workspace_dir.rglob("*")):
                    if not p.is_file() or p.stat().st_size > 512_000:
                        continue
                    try:
                        lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
                    except OSError:
                        continue
                    for idx, line in enumerate(lines, 1):
                        if low in line.lower():
                            hits.append(f"{p.relative_to(self.workspace_dir)}:{idx}: {line.strip()[:140]}")
                            if len(hits) >= 25:
                                return True, "\n".join(hits)
                return True, "\n".join(hits) if hits else f"No workspace matches for '{arg}'."
            if tool == "write_note":
                if "::" not in arg:
                    return False, "Use format: filename.md :: content"
                fname, content = arg.split("::", 1)
                target = self._safe_path(fname.strip())
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content.strip() + "\n", encoding="utf-8")
                return True, f"Saved {target.relative_to(self.workspace_dir)} ({len(content.strip())} chars)."
            if tool == "library_search" and self.library_search_fn is not None:
                res = self.library_search_fn(arg)
                return (True, res) if res else (False, f"No offline library passage matched '{arg}'.")
            if tool == "memory_recall" and self.memory is not None:
                ctx = self.memory.format_prompt_context(arg)
                return (True, ctx) if ctx else (False, f"No saved memory matched '{arg}'.")
            if tool == "memory_save" and self.memory is not None:
                fact = self.memory.remember(arg, source="agent")
                return True, f"Saved note #{fact.id} ({fact.category}): {fact.content}"
            return False, f"Unknown tool '{tool}'."
        except Exception as exc:
            return False, f"Tool error ({tool}): {exc}"


def parse_tool_call(text: str) -> tuple[str, str] | None:
    """Parse either `TOOL: name | arg` or compact JSON `{\"tool\": ..., \"arg\": ...}`."""
    raw = (text or "").strip()
    if not raw:
        return None
    m = TOOL_LINE_RE.search(raw)
    if m:
        return m.group(1).strip().lower(), m.group(2).strip()
    if "{" in raw and '"tool"' in raw:
        start = raw.find("{")
        end = raw.rfind("}")
        if end > start:
            try:
                obj = json.loads(raw[start : end + 1])
                if isinstance(obj, dict) and isinstance(obj.get("tool"), str):
                    return obj["tool"].strip().lower(), str(obj.get("arg", "")).strip()
            except Exception:
                pass
    return None


def extract_final_answer(text: str) -> str:
    m = FINAL_LINE_RE.search(text or "")
    return m.group(1).strip() if m else (text or "").strip()


class AgentRunner:
    """Bounded ReAct tool loop for multi-step tasks on CPU models."""

    def __init__(
        self,
        toolbox: WorkspaceToolbox,
        *,
        max_steps: int = 4,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.toolbox = toolbox
        self.max_steps = max(1, min(int(max_steps), 8))
        self.on_event = on_event

    def _emit(self, events: list[dict[str, Any]], kind: str, **payload: Any) -> None:
        ev = {"ts": round(time.time(), 3), "kind": kind, **payload}
        events.append(ev)
        if self.on_event is not None:
            try:
                self.on_event(ev)
            except Exception:
                pass

    def run(
        self,
        goal: str,
        generate: Callable[[str], str | None],
        *,
        cancelled: Callable[[], bool] = lambda: False,
        memory_context: str = "",
    ) -> AgentReport:
        t0 = time.perf_counter()
        events: list[dict[str, Any]] = []
        steps: list[ToolStep] = []
        scratchpad: list[str] = []

        self._emit(events, "agent_start", goal=goal, max_steps=self.max_steps)

        tools_help = self.toolbox.describe()
        final_answer = ""

        for step_idx in range(1, self.max_steps + 1):
            if cancelled():
                break
            history_block = ("\n\n".join(scratchpad) + "\n\n") if scratchpad else ""
            mem_block = (memory_context + "\n\n") if memory_context else ""
            if step_idx < self.max_steps:
                prompt = (
                    f"{mem_block}"
                    f"You are working on a task step by step using local tools.\n"
                    f"Available tools:\n{tools_help}\n\n"
                    f"To use a tool, reply with ONE line:\nTOOL: <tool_name> | <argument>\n"
                    f"When you have enough information to answer clearly, reply with:\nFINAL: <complete answer>\n\n"
                    f"Task: {goal}\n\n"
                    f"{history_block}"
                    f"Step {step_idx}:"
                )
            else:
                prompt = (
                    f"{mem_block}"
                    f"Task: {goal}\n\n"
                    f"{history_block}"
                    f"Synthesize a clear, complete final answer based on the observations above."
                )

            draft = generate(prompt)
            if not draft or cancelled():
                break
            draft = draft.strip()

            call = parse_tool_call(draft) if step_idx < self.max_steps else None
            if call is None:
                final_answer = extract_final_answer(draft)
                break

            tool_name, tool_arg = call
            self._emit(events, "agent_tool_call", step=step_idx, tool=tool_name, arg=tool_arg[:180])
            st = time.perf_counter()
            ok, out = self.toolbox.execute(tool_name, tool_arg)
            dur = round(time.perf_counter() - st, 3)
            steps.append(ToolStep(step=step_idx, tool=tool_name, arg=tool_arg, ok=ok, output=out, duration_s=dur))
            self._emit(
                events,
                "agent_tool_result",
                step=step_idx,
                tool=tool_name,
                ok=ok,
                duration_s=dur,
                preview=out[:180],
            )
            scratchpad.append(
                f"Step {step_idx} tool: {tool_name} | {tool_arg}\n"
                f"Observation ({'ok' if ok else 'error'}): {out}"
            )

        if not final_answer and steps:
            summary_lines = [f"Completed {len(steps)} tool step(s) for: {goal}"]
            for s in steps:
                summary_lines.append(f"- {s.tool}: {s.output[:240]}")
            final_answer = "\n".join(summary_lines)

        total_dur = round(time.perf_counter() - t0, 3)
        self._emit(events, "agent_done", steps=len(steps), duration_s=total_dur)
        return AgentReport(
            goal=goal,
            answer=final_answer,
            steps=steps,
            events=events,
            total_duration_s=total_dur,
        )


def handle_direct_tool_command(
    text: str,
    toolbox: WorkspaceToolbox,
) -> tuple[str, str, list[dict[str, Any]]] | None:
    """Fast deterministic execution for explicit /calc, /run, /files, /read, /write commands."""
    stripped = (text or "").strip()
    m_calc = re.match(r"^/calc\s+(.+)$", stripped, re.I)
    if m_calc:
        ok, out = toolbox.execute("calc", m_calc.group(1))
        return (out, "Tool: calc", [{"kind": "agent_tool_result", "tool": "calc", "ok": ok}])

    m_run = re.match(r"^/run\s+(.+)$", stripped, re.I | re.S)
    if m_run:
        ok, out = toolbox.execute("python_run", m_run.group(1))
        label = "Python sandbox output" if ok else "Python sandbox error"
        return (f"{label}:\n{out}", "Tool: python_run", [{"kind": "agent_tool_result", "tool": "python_run", "ok": ok}])

    m_files = re.match(r"^/files(?:\s+(.*))?$", stripped, re.I)
    if m_files:
        ok, out = toolbox.execute("list_files", m_files.group(1) or "")
        return (f"Workspace ({toolbox.workspace_dir}):\n{out}", "Tool: list_files", [{"kind": "agent_tool_result", "tool": "list_files", "ok": ok}])

    m_read = re.match(r"^/read\s+(.+)$", stripped, re.I)
    if m_read:
        ok, out = toolbox.execute("read_file", m_read.group(1))
        return (out, "Tool: read_file", [{"kind": "agent_tool_result", "tool": "read_file", "ok": ok}])

    m_write = re.match(r"^/write\s+(.+)$", stripped, re.I | re.S)
    if m_write:
        ok, out = toolbox.execute("write_note", m_write.group(1))
        return (out, "Tool: write_note", [{"kind": "agent_tool_result", "tool": "write_note", "ok": ok}])

    return None
