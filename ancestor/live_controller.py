"""Offline review of private chat drafts. Training and raw evaluation stay separate."""
from __future__ import annotations

import operator
import re
import time
from pathlib import Path
from itertools import groupby
from bisect import bisect_right
from tempfile import TemporaryDirectory

from . import evidence as audit
from .context import ContextBuilder
from .controller import Controller
from .corpus import Corpus
from .governance import Constitution
from .ledger import LearningLedger
from .public_library import import_published_library
from .public_training_setup import OWNER_THREE_AXIOMS
from .tokenizer import ByteBPE


OPS = {"+": operator.add, "plus": operator.add, "-": operator.sub,
       "minus": operator.sub, "times": operator.mul, "multiplied by": operator.mul,
       "*": operator.mul, "×": operator.mul, "x": operator.mul}
EXPR = r"(-?\d{1,60})\s*(plus|minus|times|multiplied by|[-+*×x])\s*(-?\d{1,60})"
EQUATION = re.compile(r"(?<![\w.+*/-])" + EXPR + r"\s*=\s*(-?\d{1,121})(?!\w|\.\d)", re.I)
SOURCE = re.compile(r"\b(sources?|citations?|cite|citing|cited|quotes?|evidence|manuscripts?|"
                    r"according to|work-\d+|bibliography|references?|source-backed|"
                    r"fact.check|my books?|my writings?)\b", re.I)
CITATION = re.compile(r"https?://|WORK-\d+|\[\d+\]|\bdoi:|\baccording to\b|\bet al\.", re.I)
STOP = set("what where when which from does about give show with this that your their please "
           "source sources quote quotes evidence cite citation according book books manuscript "
           "manuscripts writings says find tell provide passage have explain text published "
           "and the for are how can you say".split())


def calculation(question):
    question = re.sub(r"^(?:please |(?:can|could) you )", "", question.strip(), flags=re.I)
    question = re.sub(r"^what['’]?s\s+", "what is ", question, flags=re.I)
    match = re.fullmatch(r"(?:give only the number:\s*)?(?:(?:what is|calculate|compute)\s+)?"
                         + EXPR + r"\s*(?:equals|=)?[?.]?", question.strip(), re.I)
    if match:
        a, op, b = match.groups()
        return str(OPS[op.lower()](int(a), int(b)))


def calculation_list(question):
    """Answer only if each complete clause is supported by the exact calculator."""
    parts = re.split(r"(?:[?;]+\s*|\s+(?:and then|and|then)\s+)(?:and\s+)?", question.rstrip(" ?"), flags=re.I)
    values = [calculation(re.sub(r"^(?:please |(?:can|could) you )", "", part.strip(), flags=re.I))
              for part in parts]
    if values and all(value is not None for value in values):
        if len(values) == 1:
            return values[0]
        return "\n".join(f"{i}. {value}" for i, value in enumerate(values, 1))


def deduction(question):
    """Positive atomic facts and single-antecedent rules only."""
    pieces = re.split(r"[;.\n]+", question.strip().rstrip(".?"))
    end = re.fullmatch(r"\s*therefore[ ,:]+(\w+)\s*", pieces[-1], re.I)
    if not end or len(pieces) < 2:
        return None
    known, rules = {}, []
    for part in pieces[:-1]:
        part = part.strip()
        rule = re.fullmatch(r"if (\w+),? then (\w+)|(\w+)\s*(?:->|→)\s*(\w+)", part, re.I)
        if rule:
            rules.append(tuple(x for x in rule.groups() if x))
        elif re.fullmatch(r"\w+", part):
            known[part] = part
        else:
            return None
    changed = True
    while changed:
        changed = False
        for a, b in rules:
            if a in known and b not in known:
                known[b] = known[a] + " → " + b
                changed = True
    target = end[1]
    if target in known:
        return "The conclusion follows. " + known[target]
    return f"{target} does not follow from the supplied facts and rules. Reachable facts include " + (
        ", ".join(known) or "none") + "."


def terms(text):
    return set(re.findall(r"\b[\w'-]{3,}\b", text.casefold())) - STOP


from .categorizer import categorize, generate_social_response
from .conversation import conversation


class LiveController(Controller):
    @classmethod
    def startup(cls, source=None, home=None):
        # Always rebuild from hash-checked originals. Never trust a stale writable index.
        source = source or Path(__file__).resolve().parents[1] / "published_library"
        temp = TemporaryDirectory(prefix="ike-library-")
        import_published_library(source, temp.name)
        constitution = Constitution(OWNER_THREE_AXIOMS)
        instance = cls(Corpus(temp.name), ContextBuilder(ByteBPE([]), constitution, 2048),
                       LearningLedger((home or Path.home() / ".ike") / "reviews.jsonl"), constitution)
        instance.home = Path(home) if home else Path.home() / ".ike"
        instance.online = True
        instance.epistemic_mode = "balanced"
        from .animis_memory import AnimisMemory
        from .canon_vault import CanonVault
        from .neuro_symbolic import SymbolicBrain
        instance.memory = AnimisMemory(instance.home / "animis.db")
        instance.symbolic_brain = SymbolicBrain(instance.home / "knowledge_graph.db")
        instance.canon_vault = CanonVault(instance.home / "canon_vault.db", auto_hydrate=False)
        if home is None and instance.canon_vault.stats()["downloaded_works"] == 0 and instance.canon_vault.packs_dir.is_dir():
            import threading
            threading.Thread(target=instance.canon_vault.hydrate_from_packs, daemon=True).start()
        instance.workspace_dir = instance.home / "workspace"
        instance._temp = temp
        instance.snapshot()
        instance.corpus.db.close()
        return instance

    def toolbox(self):
        from .agent_loop import WorkspaceToolbox
        def _lib_search(query: str) -> str:
            hit = self.search(query)
            if hit:
                key, title, sentence = hit
                return f"{title} [{key}]: {sentence}"
            vault = getattr(self, "canon_vault", None)
            if vault is not None:
                vhits = vault.search(query, limit=2)
                if vhits:
                    h = vhits[0]
                    return f"{h.author} — {h.title} [{h.work_id} | {h.category}]: {h.text[:320]}"
            return ""
        return WorkspaceToolbox(
            getattr(self, "workspace_dir", Path(getattr(self, "home", Path.home() / ".ike")) / "workspace"),
            memory=getattr(self, "memory", None),
            library_search_fn=_lib_search,
        )

    def add_manuscript(self, path):
        from .manuscripts import install
        count = install(self.home, path)
        self.__dict__.pop("_index", None)
        return count

    def snapshot(self):
        # The web server handles requests on different threads. Keep SQLite out of them.
        self.documents = dict(self.corpus.db.execute("SELECT id,title FROM documents"))
        self.passages = tuple(self.corpus.db.execute(
            "SELECT id,document_id,exact_text FROM records WHERE kind='paragraph' ORDER BY id"))
        self.digest = self.constitution.digest()

    def sentences(self, ids):
        # Some PDF extractions have a block break at every printed line.
        for doc, rows in groupby(self.passages, key=lambda row: row[1]):
            if ids and doc not in ids:
                continue
            chunks, keys, offsets = [], [], []
            length = 0
            for key, _, block in rows:
                keys.append(key)
                offsets.append(length)
                chunks.append(block)
                length += len(block) + 2
            text = "\n\n".join(chunks)
            previous = 0
            for match in re.finditer(r"""[.!?]+[”"’)]*(?=\s|$)""", text):
                raw = text[previous:match.end()].strip()
                previous = match.end()
                raw = re.split(r"\[\d+\]\s+", raw)[-1]
                sentence = " ".join(raw.split())
                if not 30 <= len(sentence) <= 650:
                    continue
                start = match.end() - len(raw)
                first = keys[bisect_right(offsets, start) - 1]
                last = keys[bisect_right(offsets, match.end() - 1) - 1]
                yield first if first == last else f"{first} to {last}", doc, sentence

    def search(self, question):
        query = terms(question)
        ids = set(re.findall(r"\b(?:WORK-\d+|REF-[A-Z0-9-]+)", question.upper()))
        query -= {i.lower() for i in ids}
        if not query and not ids:
            return None
        if hasattr(self, "home") and (not ids or "WORK-012" in ids or any(i.startswith("REF-") for i in ids)):
            from .manuscripts import rows, rank
            matches = rank(audit.Index([]), question, [r for r in rows(self.home)
                           if (not ids or r.key.split(":")[0] in ids) and (query or r.key.startswith(("WORK-012:¶","REF-")))])
            if matches and (ids or query & terms(matches[0].text)):
                row = matches[0]
                return row.key, row.title, row.text
        best, score = None, 0
        for key, doc, sentence in self.sentences(ids):
            hits = query & terms(sentence)
            if query and (not hits or len(hits) * 2 < len(query)):
                continue
            rank = 1 + len(hits) + len(hits & terms(self.documents[doc])) / 10
            if sentence[0].isupper() and len(sentence) < 360:
                rank += 0.05
            if rank > score:
                score, best = rank, (key, self.documents[doc], sentence)
        return best

    def review(self, question, draft, cancelled=lambda: False, turns=()):
        from . import routing, turn_plan
        stats = {}

        def run():
            if cancelled():
                return
            if self.constitution.digest() != self.digest:
                raise ValueError("Controller governance changed. Reload IKE.")
            start = time.perf_counter()
            offline = bool(routing.OFFLINE.match(question))
            raw = routing.OFFLINE.sub("", question, count=1)
            stripped_in = raw.strip()

            # 1. Explicit epistemic mode control (/mode balanced | chat | audit | agent)
            mode_cmd = re.match(r"^/mode(?:\s+(\w+))?$", stripped_in, re.I)
            if mode_cmd:
                chosen = (mode_cmd.group(1) or "").lower()
                valid = ("balanced", "chat", "audit", "agent")
                if not chosen:
                    cur_mode = getattr(self, "epistemic_mode", "balanced")
                    reply = (
                        f"Current IKE mode: {cur_mode}. Available modes: "
                        "balanced (default), chat (fluid open dialogue), "
                        "audit (strict source/citation verification), "
                        "agent (multi-step tool execution)."
                    )
                elif chosen in valid:
                    self.epistemic_mode = chosen
                    reply = f"Switched IKE mode to '{chosen}'."
                else:
                    reply = f"Unknown mode '{chosen}'. Choose one of: {', '.join(valid)}."
                elapsed = max(time.perf_counter() - start, 1e-6)
                stats.update(
                    category="control", category_family="control",
                    category_confidence=1.0, response_strategy="mode_control",
                    search_count=0, web_lookup=False, review="Mode control",
                    attempts=0, sources=[], tokens_generated=0,
                    ttft_ms=round(elapsed * 1000, 2), elapsed_s=elapsed,
                    tok_per_sec=0.0, stopped_by="controller",
                )
                yield reply
                return

            # 2. Persistent cross-session memory commands (/remember, /forget, /memory)
            mem_store = getattr(self, "memory", None)
            if mem_store is not None:
                from .animis_memory import handle_memory_command
                mem_hit = handle_memory_command(stripped_in, mem_store)
                if mem_hit is not None:
                    reply, mem_mode = mem_hit
                    elapsed = max(time.perf_counter() - start, 1e-6)
                    self.ledger.append(dict(
                        type="CHAT_REVIEW", review=mem_mode, category="memory",
                        category_family="memory", attempts=0, source_id=None, sources=[],
                    ))
                    stats.update(
                        category="memory", category_family="memory",
                        category_confidence=1.0, response_strategy="animis_memory",
                        search_count=0, web_lookup=False, review=mem_mode,
                        attempts=0, sources=[], tokens_generated=0,
                        ttft_ms=round(elapsed * 1000, 2), elapsed_s=elapsed,
                        tok_per_sec=0.0, stopped_by="controller",
                    )
                    yield reply
                    return

            # 2b. Neuro-Symbolic Knowledge Graph & Datalog commands (/teach, /prove, /kb, /facts, /forget-fact)
            sym_brain = getattr(self, "symbolic_brain", None)
            if sym_brain is not None and stripped_in.startswith(("/teach", "/prove", "/deduce", "/kb", "/facts", "/forget-fact")):
                from .neuro_symbolic import handle_symbolic_command
                sym_reply = handle_symbolic_command(sym_brain, stripped_in)
                if sym_reply is not None:
                    elapsed = max(time.perf_counter() - start, 1e-6)
                    self.ledger.append(dict(
                        type="CHAT_REVIEW", review="Symbolic Knowledge Graph", category="symbolic",
                        category_family="symbolic", attempts=0, source_id=None, sources=[],
                    ))
                    stats.update(
                        category="symbolic", category_family="symbolic",
                        category_confidence=1.0, response_strategy="neuro_symbolic_kb",
                        search_count=0, web_lookup=False, review="Symbolic Knowledge Graph",
                        attempts=0, sources=[], tokens_generated=0,
                        ttft_ms=round(elapsed * 1000, 2), elapsed_s=elapsed,
                        tok_per_sec=0.0, stopped_by="controller",
                    )
                    yield sym_reply
                    return

            # 2c. 500-Work Categorized Canon Vault commands (/vault, /vault-stats, /vault-catalog, /vault-fetch)
            canon_vault = getattr(self, "canon_vault", None)
            if canon_vault is not None and stripped_in.startswith("/vault"):
                from .canon_vault import handle_vault_command
                vault_reply = handle_vault_command(canon_vault, stripped_in)
                if vault_reply is not None:
                    elapsed = max(time.perf_counter() - start, 1e-6)
                    self.ledger.append(dict(
                        type="CHAT_REVIEW", review="Canon Vault", category="canon_vault",
                        category_family="library", attempts=0, source_id=None, sources=[],
                    ))
                    stats.update(
                        category="canon_vault", category_family="library",
                        category_confidence=1.0, response_strategy="canon_vault",
                        search_count=0, web_lookup=False, review="Canon Vault",
                        attempts=0, sources=[], tokens_generated=0,
                        ttft_ms=round(elapsed * 1000, 2), elapsed_s=elapsed,
                        tok_per_sec=0.0, stopped_by="controller",
                    )
                    yield vault_reply
                    return

            # 3. Direct deterministic sandbox tools (/calc, /run, /files, /read, /write)
            if stripped_in.startswith(("/calc", "/run", "/files", "/read", "/write")):
                from .agent_loop import handle_direct_tool_command
                tool_hit = handle_direct_tool_command(stripped_in, self.toolbox())
                if tool_hit is not None:
                    reply, tool_mode, tool_events = tool_hit
                    elapsed = max(time.perf_counter() - start, 1e-6)
                    self.ledger.append(dict(
                        type="CHAT_REVIEW", review=tool_mode, category="agent_tool",
                        category_family="agent", attempts=0, source_id=None, sources=[],
                    ))
                    stats.update(
                        category="agent_tool", category_family="agent",
                        category_confidence=1.0, response_strategy="direct_tool",
                        search_count=0, web_lookup=False, review=tool_mode,
                        attempts=0, sources=[], tokens_generated=0,
                        worker_events=tool_events,
                        ttft_ms=round(elapsed * 1000, 2), elapsed_s=elapsed,
                        tok_per_sec=0.0, stopped_by="controller",
                    )
                    yield reply
                    return

            # 3b. Deliberative test-time compute (/think <question>) and execution-guided code repair (/code <task>)
            think_cmd = re.match(r"^/think\s+(.+)$", stripped_in, re.I | re.S)
            if think_cmd and draft is not None:
                from .inference_boost import run_deliberation
                think_q = think_cmd.group(1).strip()
                think_tokens = 0
                think_attempts = 0
                def _think_gen(prompt_text: str) -> str | None:
                    nonlocal think_tokens, think_attempts
                    if cancelled():
                        return None
                    think_attempts += 1
                    out = draft(prompt_text)
                    if out is None:
                        return None
                    ans, metrics = out
                    think_tokens += metrics.get("tokens_generated", 0)
                    return ans
                def _emit_think_ev(ev):
                    sink = getattr(self, "_worker_event_sink", None)
                    if sink is not None:
                        try:
                            sink(ev)
                        except Exception:
                            pass
                mem_ctx = mem_store.format_prompt_context(think_q) if mem_store is not None else ""
                answer, tmeta = run_deliberation(
                    think_q, _think_gen, memory_context=mem_ctx, on_event=_emit_think_ev
                )
                if mem_store is not None and answer:
                    mem_store.record_episode(think_q, answer, mode="think")
                elapsed = max(time.perf_counter() - start, 1e-6)
                self.ledger.append(dict(
                    type="CHAT_REVIEW", review="Deliberative think", category="reasoning",
                    category_family="think", attempts=think_attempts, source_id=None, sources=[],
                ))
                stats.update(
                    category="reasoning", category_family="think",
                    category_confidence=1.0, response_strategy="test_time_deliberation",
                    search_count=0, web_lookup=False, review="Deliberative think",
                    attempts=think_attempts, sources=[], tokens_generated=think_tokens,
                    worker_events=tmeta.get("events", []),
                    ttft_ms=round(elapsed * 1000, 2), elapsed_s=elapsed,
                    tok_per_sec=round(think_tokens / elapsed, 2), stopped_by="deliberation",
                )
                yield answer
                return

            code_cmd = re.match(r"^/code\s+(.+)$", stripped_in, re.I | re.S)
            if code_cmd and draft is not None:
                from .inference_boost import verify_and_repair_python
                code_task = code_cmd.group(1).strip()
                code_tokens = 0
                code_attempts = 0
                def _code_gen(prompt_text: str) -> str | None:
                    nonlocal code_tokens, code_attempts
                    if cancelled():
                        return None
                    code_attempts += 1
                    out = draft(prompt_text)
                    if out is None:
                        return None
                    ans, metrics = out
                    code_tokens += metrics.get("tokens_generated", 0)
                    return ans
                initial = _code_gen(f"Write clean, runnable Python code for this task:\n{code_task}") or ""
                fixed, cmeta = verify_and_repair_python(code_task, initial, _code_gen, max_repairs=1)
                elapsed = max(time.perf_counter() - start, 1e-6)
                self.ledger.append(dict(
                    type="CHAT_REVIEW", review="Verified code", category="coding",
                    category_family="code", attempts=code_attempts, source_id=None, sources=[],
                ))
                stats.update(
                    category="coding", category_family="code",
                    category_confidence=1.0, response_strategy="sandbox_code_repair",
                    search_count=0, web_lookup=False,
                    review="Verified code (sandbox passed)" if cmeta.get("passed") else "Code drafted",
                    attempts=code_attempts, sources=[], tokens_generated=code_tokens,
                    ttft_ms=round(elapsed * 1000, 2), elapsed_s=elapsed,
                    tok_per_sec=round(code_tokens / elapsed, 2), stopped_by="code_verify",
                )
                yield fixed
                return

            # 4. Sandboxed multi-step tool-calling agent loop (/agent <goal>, /task <goal>, or agent mode)
            agent_cmd = re.match(r"^/(?:agent|task)\s+(.+)$", stripped_in, re.I | re.S)
            agent_goal = agent_cmd.group(1).strip() if agent_cmd else (
                stripped_in if getattr(self, "epistemic_mode", "balanced") == "agent" and not stripped_in.startswith("/") else None
            )
            if agent_goal and draft is not None:
                from .agent_loop import AgentRunner
                agent_tokens = 0
                agent_attempts = 0
                def _agent_gen(prompt_text: str) -> str | None:
                    nonlocal agent_tokens, agent_attempts
                    if cancelled():
                        return None
                    agent_attempts += 1
                    out = draft(prompt_text)
                    if out is None:
                        return None
                    ans, metrics = out
                    agent_tokens += metrics.get("tokens_generated", 0)
                    return ans
                def _emit_agent_event(ev):
                    sink = getattr(self, "_worker_event_sink", None)
                    if sink is not None:
                        try:
                            sink(ev)
                        except Exception:
                            pass
                mem_ctx = mem_store.format_prompt_context(agent_goal) if mem_store is not None else ""
                runner = AgentRunner(self.toolbox(), max_steps=4, on_event=_emit_agent_event)
                report = runner.run(agent_goal, _agent_gen, cancelled=cancelled, memory_context=mem_ctx)
                if cancelled():
                    return
                answer = report.answer or "I could not finish the task within the step budget."
                if mem_store is not None:
                    mem_store.record_task(agent_goal, "completed" if report.answer else "incomplete", answer)
                    mem_store.record_episode(agent_goal, answer, mode="agent")
                elapsed = max(time.perf_counter() - start, 1e-6)
                self.ledger.append(dict(
                    type="CHAT_REVIEW", review="Agent loop", category="agent_task",
                    category_family="agent", attempts=agent_attempts, source_id=None, sources=[],
                ))
                stats.update(
                    category="agent_task", category_family="agent",
                    category_confidence=1.0, response_strategy="agent_loop",
                    search_count=0, web_lookup=False, review="Agent loop",
                    attempts=agent_attempts, sources=[], tokens_generated=agent_tokens,
                    tool_steps=len(report.steps), worker_events=report.events,
                    ttft_ms=round(elapsed * 1000, 2), elapsed_s=elapsed,
                    tok_per_sec=round(agent_tokens / elapsed, 2), stopped_by="controller",
                )
                yield answer
                return

            cat = categorize(raw, turns)
            direct = turn_plan.direct_request(cat.payload)
            request = question
            if direct != cat.payload:
                request = ("/offline " if offline or routing.PRIVATE.search(raw) else "") + direct
                cat = categorize(direct, turns)
            from .discourse import resolve
            from .formal import argument
            proof = argument(cat.payload if cat.preface_text and cat.payload else raw, cancelled)
            reasoning = proof or resolve(raw, turns, cancelled)
            if cancelled():
                return
            similarity = getattr(self, "word_similarity", None)
            if reasoning:
                recall, focus = (reasoning.render(), "premise_graph"), None
            else:
                recall, focus = turn_plan.focus_request(cat.payload, turns, similarity)
            if not recall and not focus and cat.category.startswith("followup_"):
                selected = turn_plan.resumed_history(turns, similarity)
                if selected:
                    focus = (cat.payload, selected)
            completed = None if recall or focus else turn_plan.complete_request(cat, turns)
            if completed or focus:
                # Selecting a prior topic does not authorize a fresh network query.
                task, history = focus or (completed, turns)
                stream, info = self._review_one("/offline " + task, draft, cancelled, history)
                for answer in stream:
                    stats.update(info, resolved_clarification=bool(completed), resumed_topic=bool(focus))
                    yield answer
                return
            worker_goal = None
            stripped_raw = raw.strip()
            worker_cmd = re.match(r"^/(?:split|workers|decompose)\s+(.+)$", stripped_raw, re.I | re.S)
            if worker_cmd:
                worker_goal = worker_cmd.group(1).strip()
            elif not recall and not reasoning and re.search(
                r"\b\d{1,2}\s+(?:chapters?|sections?|parts?|steps?|modules?)\b",
                stripped_raw,
                re.I,
            ):
                worker_goal = stripped_raw
            if worker_goal and draft is not None:
                from .worker_pool import (
                    EventLog,
                    SharedBrief,
                    WorkerBudget,
                    WorkerPool,
                    format_event,
                )
                prefix = "/offline " if offline or routing.PRIVATE.search(raw) else ""
                brief = SharedBrief(goal=worker_goal)
                sub_reports = []
                def _pool_run(sub_prompt, **kwargs):
                    if cancelled():
                        raise RuntimeError("cancelled")
                    stream, info = self._review_one(
                        prefix + sub_prompt, draft, cancelled, turns, record=False
                    )
                    out = "".join(stream)
                    sub_reports.append(info)
                    return out
                def _emit_worker_event(ev):
                    print(format_event(ev), flush=True)
                    sink = getattr(self, "_worker_event_sink", None)
                    if sink is not None:
                        try:
                            sink(ev)
                        except Exception:
                            pass
                event_log = EventLog(on_event=_emit_worker_event)
                pool = WorkerPool(
                    run_fn=_pool_run,
                    budget=WorkerBudget(max_depth=1, max_workers=1, max_subtasks=12, per_worker_passes=2),
                    event_log=event_log,
                )
                report = pool.run_goal(worker_goal, brief=brief)
                if cancelled():
                    return
                result = report.assembled
                if report.missing_task_ids:
                    note = "\n\n[Incomplete subtasks: " + ", ".join(report.missing_task_ids) + "]"
                    result = (result + note).strip()
                elapsed = max(time.perf_counter() - start, 1e-6)
                totals = {
                    key: sum(r.get(key, 0) for r in sub_reports)
                    for key in ("attempts", "search_count", "tokens_generated")
                }
                sources = [key for r in sub_reports for key in r.get("sources", [])]
                categories = [r.get("category", "general") for r in sub_reports]
                self.ledger.append(dict(
                    type="CHAT_REVIEW",
                    review="Worker pool",
                    category="worker_pool",
                    category_family="compound",
                    attempts=totals["attempts"],
                    source_id=None,
                    sources=sources,
                    tasks=categories,
                ))
                stats.update(
                    category="worker_pool",
                    category_family="compound",
                    tasks=categories,
                    category_confidence=cat.confidence,
                    response_strategy="worker_pool",
                    web_lookup=any(r.get("web_lookup", False) for r in sub_reports),
                    review="Worker pool",
                    sources=sources,
                    missing_task_ids=report.missing_task_ids,
                    worker_events=report.events,
                    ttft_ms=round(elapsed * 1000, 2),
                    elapsed_s=elapsed,
                    stopped_by="controller",
                    tok_per_sec=round(totals["tokens_generated"] / elapsed, 2),
                    **totals,
                )
                yield result
                return
            tasks = () if recall else turn_plan.independent(cat.payload, turns)
            if not tasks:
                recall = recall or turn_plan.recall(cat.payload, turns, calculation, re.compile(EXPR, re.I))
                if recall is None:
                    stream, info = self._review_one(request, draft, cancelled, turns)
                    for result in stream:
                        stats.update(info, indirect_request=request != question)
                        yield result
                    return
                result, strategy = recall
                category = {"math_engine": "calculation", "clarify": "clarification",
                            "recall": "followup_recall", "premise_graph": "session_reasoning"}[strategy]
                mode = "Arithmetic" if strategy == "math_engine" else "Conversation"
                reports = []
                family = "analytical" if strategy == "math_engine" else "followup"
                if reasoning:
                    mode, family = reasoning.mode, "analytical"
                    if proof:
                        category, strategy = "logic_verification", "formal_verification"
            else:
                replies, reports = [], []
                for part in tasks:
                    if cancelled():
                        return
                    # A private or offline turn must stay local after splitting.
                    prefix = "/offline " if offline or routing.PRIVATE.search(raw) else ""
                    stream, info = self._review_one(prefix + part, draft, cancelled, turns, record=False)
                    answer = "".join(stream)
                    if not answer or cancelled():
                        return
                    replies.append(f"{len(replies)+1}. {answer}")
                    reports.append(info)
                result = "\n".join(replies)
                mode, category, family, strategy = "Multiple answers", "compound", "compound", "independent_tasks"
                if all(r["review"] == "Arithmetic" for r in reports):
                    mode, category, family, strategy = "Arithmetic", "calculation", "analytical", "math_engine"
            if cancelled():
                return
            elapsed = max(time.perf_counter() - start, 1e-6)
            totals = {key: sum(r[key] for r in reports) for key in ("attempts", "search_count", "tokens_generated")}
            sources = [key for r in reports for key in r["sources"]]
            if reasoning:
                sources = [r.key for r in reasoning.rows]
            categories = [r["category"] for r in reports]
            self.ledger.append(dict(type="CHAT_REVIEW", review=mode, category=category,
                                    category_family=family, attempts=totals["attempts"], source_id=None,
                                    sources=sources, tasks=categories))
            stats.update(category=category, category_family=family, tasks=categories,
                         category_confidence=cat.confidence, response_strategy=strategy,
                         web_lookup=any(r["web_lookup"] for r in reports), review=mode, sources=sources,
                         ttft_ms=round(elapsed*1000, 2), elapsed_s=elapsed, stopped_by="controller",
                         tok_per_sec=round(totals["tokens_generated"]/elapsed, 2), **totals)
            yield result
        return run(), stats

    def _review_one(self, question, draft, cancelled, turns, record=True):
        stats = {}

        original = question

        def run():
            start = time.perf_counter()
            if self.constitution.digest() != self.digest:
                raise ValueError("Controller governance changed. Reload IKE.")
            if cancelled():
                return
            from . import routing
            offline=bool(routing.OFFLINE.match(original))
            raw=routing.OFFLINE.sub("",original,count=1)
            cat = categorize(raw, turns)
            reply = generate_social_response(cat, turns)
            question = "" if reply is not None else cat.payload
            from . import inquiry
            memory = inquiry.Memory.read(turns) if not reply and (
                cat.category.startswith("followup_") or inquiry.MORE.match(question)
                or inquiry.OBJECT.match(question) or inquiry.CITE.match(question)
            ) else inquiry.Memory()
            revisit=bool(memory.topic and (
                cat.category in {"followup_elaborate", "followup_challenge", "followup_citation"}
                or inquiry.MORE.match(question) or inquiry.OBJECT.match(question) or inquiry.CITE.match(question)
            ))
            offline = offline or (revisit and memory.offline)
            from .dialogue import followup
            follow = None if reply or revisit else followup(question, turns)
            if follow:
                if follow[1] and ("[WORK-" in follow[2] or "[LOCAL-" in follow[2] or "[REF-" in follow[2] or "[ED-" in follow[2] or " · paragraph " in follow[2]) and not follow[1].startswith("/"):
                    offline = offline or bool(routing.OFFLINE.match(follow[1]))
                    _, question = conversation(routing.OFFLINE.sub("",follow[1]))
                elif follow[1] and follow[0] == "more" and not follow[1].startswith("/"):
                    question = "Explain further in a complete paragraph. " + follow[1]
                elif follow[0] == "challenge":
                    reply = "I can’t establish a connection between that answer and your question."
                else:
                    reply = "Which point would you like me to expand on?"
            result = reply or deduction(question)
            number = calculation_list(question) if cat.category == "calculation" else calculation(question)
            mode = "Conversation" if reply else "Rule check" if result else "Arithmetic" if number else "Unverified draft"
            if number is not None:
                result = number
            evidence = None
            attempts = tokens = 0
            path = ()
            def generate(prompt):
                nonlocal tokens, attempts
                attempts += 1
                from .source_adapter import ACTIVE
                is_reading = prompt.startswith("Reading passage:")
                sym_b = getattr(self, "symbolic_brain", None)
                if sym_b is not None and "Verified symbolic knowledge" not in prompt:
                    sym_c = sym_b.format_prompt_grounding(question)
                    if sym_c:
                        prompt = f"{sym_c}\n\n{prompt}"
                vault_b = getattr(self, "canon_vault", None)
                if vault_b is not None and "IKE 500-Work Canon Vault" not in prompt:
                    vault_c = vault_b.format_prompt_grounding(question, max_excerpts=2)
                    if vault_c:
                        prompt = f"{vault_c}\n\n{prompt}"
                token=ACTIVE.set(is_reading)
                try:
                    output = draft(prompt)
                finally:
                    ACTIVE.reset(token)
                if output is None:
                    return None
                answer, metrics = output
                tokens += metrics["tokens_generated"]
                return foundations.review_prose(question, answer, metrics)

            from . import research, foundations
            from .reading import authors, support, lookup
            request = research.COMMAND.fullmatch(question)
            from .study_index import verses
            if not (request or result or audit.supplied(question) or number is not None) and ":" in question:
                refs=verses(question)
                if refs and not re.match(r"(?i)^(?:write|debug|implement|generate|create)\b",question):
                    path=tuple(refs+[r for r in lookup(question) if not r.key.startswith("ED-ARCHIVE:")]) if authors(question) else tuple(refs)
                    result="\n\n".join(r.render() for r in path)
                    mode="Exact local excerpt"
                    if draft and re.search(r"(?i)\b(explain|compare|interpret|why|how|mean|meaning|discuss|analyze)\b",question):
                        from .synthesis import explain
                        answer=explain(question,path,generate,cancelled,follow)
                        if answer:
                            result=answer+"\n\n"+result
                            mode="Source-based draft"
            online = not offline and getattr(self,"online",False)
            topic = routing.topic(question) if online and cat.response_plan.allow_web and not (request or result or number or audit.supplied(question) or authors(question)) else ""
            web,web_mode=(),""
            queries=[]
            study=memory.topic if revisit else ""
            if request and not offline and request[1].lower() in ("/research","research:","search the web for") and not request[2].startswith("https://") and draft is not None:
                study=request[2]
                request=None
                online=True
            elif online and topic and not routing.subject(question):
                study=topic
            if study and not result:
                result,mode,path,queries=inquiry.answer(study,question,turns,generate if draft else None,cancelled,online)
                result=inquiry.render(result,mode,path)
                web_mode="Web study"
                topic=study if queries else ""
            elif topic:
                web_mode,web=routing.collect(topic,cancelled)
                if cancelled():
                    return
            doctrine = None if request or result or web or not cat.response_plan.allow_library or audit.supplied(question) or authors(question) else foundations.position(self, question, follow)
            if doctrine:
                result, path = doctrine
                mode = "Governing premises"
                if path:
                    result += "\n\n" + support(path,question+" "+result)
            if request and offline and request[1].lower()!="/archive":
                result,mode="That request needs the web. Remove /offline to run it.","Offline"
            elif request:
                result, mode, path = research.run(request, cancelled)
                if mode=="Web evidence" and path and draft is not None:
                    answer=routing.stance(request[2],path) or routing.web_answer(request[2],path,generate,cancelled,follow)
                    if answer:
                        result,mode=answer,"Web analysis"
                if path:
                    result += "\n\n" + "\n\n".join(row.render() for row in path)
            elif web and web_mode=="Conflicting sources":
                result,mode,path="These sources disagree. I’d check that discrepancy first.",web_mode,web
                result+="\n\n"+"\n\n".join(r.render() for r in web)
                web=()
            elif web and (topic!="socialism" or routing.LOOKUP.match(question)):
                path=web
                result=None if follow else routing.stance(question,web)
                mode="Web interpretation"
                if not result and draft is not None:
                    result=routing.web_answer(question,web,generate,cancelled,follow)
                    mode="Web analysis"
                if not result:
                    mode,result="Web evidence","Here’s what I found."
                result+="\n\n"+"\n\n".join(r.render() for r in path)
                web=()
            elif not result and topic and not web and (routing.CURRENT.search(question) or routing.LOOKUP.match(question)):
                result,mode="I couldn’t verify that online. Try a more specific search or send a public link.","Web unavailable"
            elif not result and number is None and (cat.response_plan.allow_library or audit.supplied(question) or authors(question)) and audit.requires_review(question):
                result, mode, path = audit.review(question, self, generate, cancelled, follow)
                if mode == "Source context":
                    from .synthesis import explain, causal_answer
                    direct = causal_answer(question, path) if len(path)==1 else None
                    from .arguments import interpret
                    reading = interpret(question,path) if draft is not None and not follow else None
                    # Use checked comparisons where both source premises have been located.
                    if reading and len(path)>1:
                        answer=reading
                    else:
                        answer = direct or (explain(question, path, generate, cancelled, follow) if draft is not None else None)
                    if answer and answer!=reading:
                        reading = None
                    elif reading:
                        answer = reading
                    if answer:
                        mode = "Causal explanation" if direct else "Interpretation" if reading else "Source-based draft"
                        result = answer
                        result += "\n\n" + support(path,question+" "+answer)
                    else:
                        result += "\n\n" + "\n\n".join(r.render() for r in path)
                elif mode == "Withheld" and draft is not None and not (SOURCE.search(question) or audit.supplied(question)):
                    # A library miss still allows an ordinary answer without invented citations.
                    result, mode = None, "Unverified draft"
                elif path:
                    result += "\n\n" + "\n\n".join(row.render() for row in path)
            if not result and online and cat.response_plan.allow_web and not topic and not number and not audit.supplied(question) and not authors(question):
                extra=inquiry.public_question(question)
                if extra and mode=="Unverified draft":
                    topic=extra
                    result,mode,path,queries=inquiry.answer(extra,question,turns,generate if draft else None,cancelled)
                    result=inquiry.render(result,mode,path)
                    web_mode="Web study"
            if web:
                if not result or mode in ("Withheld","Source context"):
                    result=None if follow else routing.stance(question,web) or (routing.web_answer(question,web,generate,cancelled,follow) if draft else None)
                    path=()
                    mode="Web analysis" if result else "Web evidence"
                    result=result or "Here’s what I found."
                result+="\n\n"+"\n\n".join(r.render() for r in web)
                path=(*path,*web)
            if not result and number is None and audit.excerpt_request(question):
                references = lookup(question) if authors(question) else []
                if references:
                    result, mode, path = support(references,question), "Exact local excerpt", tuple(references)
                evidence = None if references else self.search(question)
                if evidence is None and not result:
                    result = "I couldn't locate a matching passage in the local library. Please supply a source or more specific terms."
                    mode = "No local match"
            prompt = question
            epistemic = getattr(self, "epistemic_mode", "balanced")
            if evidence:
                key, title, sentence = evidence
                prompt = f"Copy this exact passage without commentary.\n{sentence}\nQuestion: {question}"
                mode = "Exact local excerpt"
            else:
                if number is None and cat.response_plan.prompt_directive:
                    prompt = f"{question}\n{cat.response_plan.prompt_directive}"
                mem_store = getattr(self, "memory", None)
                if mem_store is not None and number is None:
                    mem_ctx = mem_store.format_prompt_context(question)
                    if mem_ctx:
                        prompt = f"{mem_ctx}\n\n{prompt}"
                sym_brain_q = getattr(self, "symbolic_brain", None)
                if sym_brain_q is not None and number is None:
                    sym_ctx = sym_brain_q.format_prompt_grounding(question)
                    if sym_ctx:
                        prompt = f"{sym_ctx}\n\n{prompt}"
                vault_q = getattr(self, "canon_vault", None)
                if vault_q is not None and number is None:
                    vault_ctx = vault_q.format_prompt_grounding(question, max_excerpts=3)
                    if vault_ctx:
                        prompt = f"{vault_ctx}\n\n{prompt}"
            while not result and draft is not None and attempts < 2:
                if cancelled():
                    return
                attempts += 1
                output = draft(prompt)
                if output is None:
                    break
                answer, metrics = output
                tokens += metrics["tokens_generated"]
                if cancelled():
                    return
                if not evidence and number is None and cat.category != "coding_technical" and not re.search(r"\b(code|python|javascript|json|sql)\b", question, re.I):
                    reviewed_answer = foundations.review_prose(question, answer, metrics)
                    if not reviewed_answer:
                        if epistemic == "chat" and answer.strip() and not foundations.THEOLOGY.search(question):
                            answer = answer.strip()
                        else:
                            prompt = question + "\nAnswer directly from the governing premises. Give one complete sentence."
                            continue
                    else:
                        answer = reviewed_answer
                if evidence:
                    if answer.strip('“”"') == sentence:
                        result = f'“{sentence}”\n{title} [{key}]'
                    else:
                        prompt = f"Your quotation differed from the source. Return only this exact text.\n{sentence}"
                elif CITATION.search(answer) and cat.category != "coding_technical" and not re.search(r"\b(python|code|javascript)\b", question, re.I):
                    # A model-generated reference alone cannot substantiate an assertion.
                    prompt = question + "\nRemove unsupported citations. If evidence is required, say you cannot verify it."
                elif any(OPS[op.lower()](int(a), int(b)) != int(c)
                         for a, op, b, c in EQUATION.findall(answer)):
                    prompt = question + "\nYour arithmetic failed verification. Recompute each equation."
                elif answer:
                    from .python_contract import repair
                    result, changes = repair(question, answer)
                    if changes:
                        stats["python_corrections"] = changes
                        mode = "Revised Python draft"
                else:
                    prompt = question + "\nGive a complete response."
            if not result:
                if evidence:
                    result = f'“{sentence}”\n{title} [{key}]'
                    mode = "Local excerpt fallback"
                else:
                    result, mode = "I couldn't verify my answer. Please provide a source or narrower question.", "Withheld"
            if cancelled():
                return
            if topic and not web_mode.startswith("Web") and web_mode!="Conflicting sources" and mode!="Web unavailable":
                result+="\n\nI couldn’t reach a matching web source. This answer uses local material."
            if record:
                self.ledger.append(dict(type="CHAT_REVIEW", review=mode, category=cat.category,
                                        category_family=cat.family, attempts=attempts,
                                        source_id=evidence[0] if evidence else None,
                                        sources=[row.key for row in path]))
                mem_store = getattr(self, "memory", None)
                if mem_store is not None and result:
                    mem_store.record_episode(question, result, mode=mode)
            elapsed = max(time.perf_counter() - start, 1e-6)
            stats.update(category=cat.category, category_family=cat.family,
                         category_confidence=cat.confidence, response_strategy=cat.response_plan.strategy,
                         search_count=len(queries),web_lookup=bool(topic), review=mode, attempts=attempts, sources=[row.key for row in path], tokens_generated=tokens,
                         ttft_ms=round(elapsed * 1000, 2), elapsed_s=elapsed,
                         tok_per_sec=round(tokens / elapsed, 2), stopped_by="controller")
            yield result

        return run(), stats
