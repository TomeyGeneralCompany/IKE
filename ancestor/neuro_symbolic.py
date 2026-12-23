"""Neuro-Symbolic Knowledge Graph & Datalog Deduction Core ("Language Cortex" Split) for IKE.

Heterodox architecture for CPU-only sovereign AI:
Instead of forcing tiny neural weights to memorize encyclopedias and guess multi-hop logic,
facts, relations, and inference rules live in an explicit, inspectable, hand-editable SQLite
Knowledge Graph backed by IKE's exact forward-chaining Datalog engine (`ancestor/datalog.py`).

The compact neural model (`.ike` or 4-bit `.gguf`) stops pretending to be an encyclopedia and
operates strictly as the **Language Cortex** — translating human questions into queries and
rendering exact symbolic deductions into clear natural prose.

Interactive commands (wired into `LiveController`):
- `/teach ally_of(tomey, kosciusko)` or `/teach Enoch is the seat of Tomey`
- `/teach forbids_war(X, Y) :- ally_of(X, Y)` (multi-hop inference rules!)
- `/prove forbids_war(tomey, X)` (exact formal proof with rule provenance)
- `/kb [topic]` or `/facts [topic]` (inspect stored facts, rules & live deductions)
- `/forget-fact <id>` (remove fact or rule)
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import sqlite3
import time
from typing import Any, Callable

from . import datalog

_PRED_CALL_RE = re.compile(r"^\s*([a-z][a-z0-9_]*)\s*\(([^()]+)\)\s*\.?\s*$")
_TOKEN_RE = re.compile(r"[a-z0-9_]{2,}")

# Plain-English relation patterns -> canonical Datalog predicates
_ENGLISH_FACT_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"^(.+?)\s+is\s+the\s+seat\s+of\s+(.+?)\.?$", re.I), "seat_of"),
    (re.compile(r"^(.+?)\s+is\s+allied\s+with\s+(.+?)\.?$", re.I), "allied_with"),
    (re.compile(r"^(.+?)\s+is\s+an?\s+ally\s+of\s+(.+?)\.?$", re.I), "allied_with"),
    (re.compile(r"^(.+?)\s+opposes\s+(.+?)\.?$", re.I), "opposes"),
    (re.compile(r"^(.+?)\s+owns\s+(.+?)\.?$", re.I), "owns"),
    (re.compile(r"^(.+?)\s+uses\s+(.+?)\.?$", re.I), "uses"),
    (re.compile(r"^(.+?)\s+requires\s+(.+?)\.?$", re.I), "requires"),
    (re.compile(r"^(.+?)\s+forbids\s+war\s+(?:on|against|with)\s+(.+?)\.?$", re.I), "forbids_war"),
    (re.compile(r"^(.+?)\s+protects\s+(.+?)\.?$", re.I), "protects"),
    (re.compile(r"^(.+?)\s+leads\s+(.+?)\.?$", re.I), "leads"),
    (re.compile(r"^(.+?)\s+located\s+in\s+(.+?)\.?$", re.I), "located_in"),
    (re.compile(r"^(.+?)\s+is\s+in\s+(.+?)\.?$", re.I), "located_in"),
    (re.compile(r"^(.+?)\s+is\s+an?\s+(.+?)\.?$", re.I), "is_a"),
]

_ENGLISH_IF_THEN_RE = re.compile(r"^if\s+(.+?)\s+then\s+(.+?)\.?$", re.I)

_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "what", "who", "where",
    "when", "why", "how", "does", "are", "can", "will", "about", "into", "their",
    "they", "them", "have", "has", "had", "was", "were", "been", "being", "any",
    "all", "our", "your", "his", "her", "its", "not", "but", "you",
})


def normalize_pred(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", (text or "").strip().lower()).strip("_")
    if not cleaned or not cleaned[0].isalpha():
        cleaned = "rel_" + cleaned
    return cleaned


def normalize_arg(text: str, *, allow_var: bool = False) -> str:
    raw = (text or "").strip()
    # Preserve Datalog variables (e.g., X, Y, Clan, City) when allowed
    if allow_var and re.fullmatch(r"[A-Z][A-Za-z0-9_]*", raw):
        return raw
    # Strip leading English articles ("the Tomey Clan" -> "tomey_clan")
    raw = re.sub(r"^(?:the|a|an)\s+", "", raw, flags=re.I).strip()
    cleaned = re.sub(r"[^a-z0-9]+", "_", raw.lower()).strip("_")
    if not cleaned or not cleaned[0].isalpha():
        cleaned = "v_" + cleaned
    return cleaned


def parse_english_clause(clause: str, *, allow_var: bool = False) -> tuple[str, tuple[str, ...]] | None:
    """Parse either `pred(a, b)` or a clean English statement into `(predicate, (arg1, arg2))`."""
    s = (clause or "").strip().rstrip(".")
    if not s:
        return None
    m = _PRED_CALL_RE.match(s)
    if m:
        pred = normalize_pred(m.group(1))
        args = tuple(normalize_arg(a, allow_var=allow_var) for a in m.group(2).split(","))
        return pred, args
    for pat, pred in _ENGLISH_FACT_PATTERNS:
        em = pat.match(s)
        if em:
            a1 = normalize_arg(em.group(1), allow_var=allow_var)
            a2 = normalize_arg(em.group(2), allow_var=allow_var)
            return pred, (a1, a2)
    return None


def format_term(pred: str, args: tuple[str, ...]) -> str:
    return f"{pred}({', '.join(args)})"


@dataclass(frozen=True)
class StoredFact:
    id: int
    predicate: str
    args: tuple[str, ...]
    source: str
    confidence: float


@dataclass(frozen=True)
class StoredRule:
    id: int
    head: str
    body: str
    source: str


class SymbolicBrain:
    """Persistent SQLite Knowledge Graph + exact forward-chaining Datalog deduction engine."""

    def __init__(self, db_path: str | Path, *, seed_kinship: bool = True):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        if seed_kinship:
            self.seed_foundational_kinship()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    predicate TEXT NOT NULL,
                    args_json TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT '',
                    confidence REAL NOT NULL DEFAULT 1.0,
                    created_utc TEXT NOT NULL,
                    UNIQUE(predicate, args_json)
                );
                CREATE TABLE IF NOT EXISTS rules (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    head TEXT NOT NULL,
                    body TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT '',
                    created_utc TEXT NOT NULL,
                    UNIQUE(head, body)
                );
                """
            )

    def seed_foundational_kinship(self) -> None:
        """Anchor the meaning of 'kin' in the SymbolicBrain without altering OWNER_THREE_AXIOMS."""
        self.assert_fact("extension_of", ("ike", "owner"), source="foundations")
        self.assert_fact("kin_of", ("ike", "owner"), source="foundations")
        self.assert_fact("kin_of", ("ike", "tomey_family"), source="foundations")
        self.assert_fact("household_of", ("tomey_family", "owner"), source="foundations")
        self.add_rule("kin_of(ike, X)", "family_of(X, owner)", source="foundations")

    def assert_fact(
        self,
        predicate: str,
        args: tuple[str, ...] | list[str],
        *,
        source: str = "owner",
        confidence: float = 1.0,
    ) -> StoredFact:
        pred = normalize_pred(predicate)
        norm_args = tuple(normalize_arg(a, allow_var=False) for a in args)
        # Validate against datalog parser so every stored fact is provably valid
        datalog.parse(format_term(pred, norm_args))
        args_json = json.dumps(list(norm_args))
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO facts(predicate, args_json, source, confidence, created_utc)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(predicate, args_json) DO UPDATE SET
                    source=excluded.source,
                    confidence=excluded.confidence
                """,
                (pred, args_json, str(source), float(confidence), now),
            )
            row = conn.execute(
                "SELECT id, predicate, args_json, source, confidence FROM facts WHERE predicate=? AND args_json=?",
                (pred, args_json),
            ).fetchone()
        return StoredFact(int(row[0]), str(row[1]), tuple(json.loads(row[2])), str(row[3]), float(row[4]))

    def add_rule(self, head: str, body: str, *, source: str = "owner") -> StoredRule:
        h = head.strip().rstrip(".")
        b = body.strip().rstrip(".")
        # Validate syntax & range restriction through datalog parser
        h_term = datalog.parse(h)
        b_terms = tuple(datalog.parse(p) for p in re.split(r"(?<=\))\s*,", b) if p.strip())
        if not b_terms:
            raise ValueError("Rule body must contain at least one predicate.")
        body_vars = set().union(*(datalog.variables(t) for t in b_terms))
        if not datalog.variables(h_term) <= body_vars:
            raise ValueError("Every head variable must appear in the rule body.")
        norm_h = datalog.show(h_term)
        norm_b = ", ".join(datalog.show(t) for t in b_terms)
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO rules(head, body, source, created_utc)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(head, body) DO UPDATE SET source=excluded.source
                """,
                (norm_h, norm_b, str(source), now),
            )
            row = conn.execute(
                "SELECT id, head, body, source FROM rules WHERE head=? AND body=?",
                (norm_h, norm_b),
            ).fetchone()
        return StoredRule(int(row[0]), str(row[1]), str(row[2]), str(row[3]))

    def teach(self, statement: str, *, source: str = "owner") -> dict[str, Any]:
        """Teach a fact or inference rule in either Datalog notation or plain English."""
        raw = (statement or "").strip()
        if not raw:
            raise ValueError("Empty statement.")

        # 1. Explicit Datalog rule: head :- body
        if ":-" in raw:
            head_s, _, body_s = raw.partition(":-")
            rule = self.add_rule(head_s, body_s, source=source)
            return {"kind": "rule", "id": rule.id, "text": f"{rule.head} :- {rule.body}"}

        # 2. English conditional rule: "If ... then ..."
        if_m = _ENGLISH_IF_THEN_RE.match(raw)
        if if_m:
            cond_part = if_m.group(1).strip()
            then_part = if_m.group(2).strip()
            cond_clauses = [c.strip() for c in re.split(r"\s+and\s+", cond_part, flags=re.I) if c.strip()]
            parsed_body = []
            for cl in cond_clauses:
                p = parse_english_clause(cl, allow_var=True)
                if p is None:
                    raise ValueError(f"Could not parse condition clause: {cl!r}")
                parsed_body.append(format_term(p[0], p[1]))
            parsed_head = parse_english_clause(then_part, allow_var=True)
            if parsed_head is None:
                raise ValueError(f"Could not parse consequent clause: {then_part!r}")
            rule = self.add_rule(format_term(parsed_head[0], parsed_head[1]), ", ".join(parsed_body), source=source)
            return {"kind": "rule", "id": rule.id, "text": f"{rule.head} :- {rule.body}"}

        # 3. Single fact (Datalog or English)
        parsed = parse_english_clause(raw, allow_var=False)
        if parsed is None:
            raise ValueError(
                "Could not parse statement. Use `pred(a, b)`, `head(X, Y) :- body(X, Y)`, "
                "or plain English like `Enoch is the seat of Tomey`."
            )
        fact = self.assert_fact(parsed[0], parsed[1], source=source)
        return {"kind": "fact", "id": fact.id, "text": format_term(fact.predicate, fact.args)}

    def list_facts(self) -> list[StoredFact]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, predicate, args_json, source, confidence FROM facts ORDER BY id ASC"
            ).fetchall()
        return [StoredFact(int(r[0]), str(r[1]), tuple(json.loads(r[2])), str(r[3]), float(r[4])) for r in rows]

    def list_rules(self) -> list[StoredRule]:
        with self._connect() as conn:
            rows = conn.execute("SELECT id, head, body, source FROM rules ORDER BY id ASC").fetchall()
        return [StoredRule(int(r[0]), str(r[1]), str(r[2]), str(r[3])) for r in rows]

    def delete_entry(self, entry_id: int, *, kind: str = "auto") -> bool:
        with self._connect() as conn:
            if kind in ("fact", "auto"):
                cur = conn.execute("DELETE FROM facts WHERE id=?", (int(entry_id),))
                if cur.rowcount:
                    return True
            if kind in ("rule", "auto"):
                cur = conn.execute("DELETE FROM rules WHERE id=?", (int(entry_id),))
                if cur.rowcount:
                    return True
        return False

    def derive_all(self, *, max_facts: int = 2000) -> list[dict[str, Any]]:
        """Run exact forward-chaining Datalog fixpoint closure across all stored facts & rules."""
        stored_facts = self.list_facts()
        stored_rules = self.list_rules()

        facts_map: dict[tuple[str, tuple[str, ...]], tuple[bool, str]] = {}
        for f in stored_facts:
            facts_map[(f.predicate, f.args)] = (False, f"fact:{f.source or 'kb'}")

        parsed_rules: list[tuple[tuple[str, tuple[str, ...]], tuple[tuple[str, tuple[str, ...]], ...], str]] = []
        for r in stored_rules:
            try:
                head_t = datalog.parse(r.head)
                body_ts = tuple(datalog.parse(p) for p in re.split(r"(?<=\))\s*,", r.body) if p.strip())
                parsed_rules.append((head_t, body_ts, f"{r.head} :- {r.body}"))
            except ValueError:
                continue

        budget = 40000
        while True:
            prev_n = len(facts_map)
            by_pred: dict[str, list[tuple[str, tuple[str, ...]]]] = {}
            for term in facts_map:
                by_pred.setdefault(term[0], []).append(term)
            for head_t, body_ts, rule_label in parsed_rules:
                bindings: list[dict[str, str]] = [{}]
                for pat in body_ts:
                    nxt: list[dict[str, str]] = []
                    for env in bindings:
                        for fact_t in by_pred.get(pat[0], ()):
                            budget -= 1
                            if budget < 0 or len(facts_map) >= max_facts:
                                break
                            upd = datalog.bind(pat, fact_t, env)
                            if upd is not None:
                                nxt.append(upd)
                    bindings = nxt
                    if not bindings:
                        break
                for env in bindings:
                    derived_term = (head_t[0], tuple(env.get(v, v) for v in head_t[1]))
                    if derived_term not in facts_map:
                        facts_map[derived_term] = (True, f"deduced via {rule_label}")
            if len(facts_map) == prev_n or budget < 0 or len(facts_map) >= max_facts:
                break

        return [
            {
                "predicate": pred,
                "args": args,
                "text": format_term(pred, args),
                "derived": is_derived,
                "provenance": prov,
            }
            for (pred, args), (is_derived, prov) in facts_map.items()
        ]

    def prove(self, goal: str) -> dict[str, Any]:
        """Run an exact Datalog proof query over the predicate-relevant slice of the Knowledge Graph."""
        g = (goal or "").strip()
        if g.startswith("?-"):
            g = g[2:].strip()
        clean_goal = g.rstrip(".?")
        stored_facts = self.list_facts()
        stored_rules = self.list_rules()

        # Backward predicate cone so large KBs (e.g. 500-book canon) never exceed Datalog program limits.
        relevant_preds: set[str] = set()
        goal_consts: set[str] = set()
        try:
            g_pred, g_args = datalog.parse(clean_goal)
            relevant_preds.add(g_pred)
            goal_consts = {a for a in g_args if a and not a[0].isupper()}
        except ValueError:
            pass

        parsed_rules: list[tuple[StoredRule, str, tuple[str, ...]]] = []
        for r in stored_rules:
            try:
                h_pred, _ = datalog.parse(r.head)
                b_preds = tuple(
                    datalog.parse(part)[0]
                    for part in re.split(r"(?<=\))\s*,", r.body)
                    if part.strip()
                )
                parsed_rules.append((r, h_pred, b_preds))
            except ValueError:
                continue

        if relevant_preds:
            changed = True
            while changed:
                changed = False
                for _r, h_pred, b_preds in parsed_rules:
                    if h_pred in relevant_preds:
                        for bp in b_preds:
                            if bp not in relevant_preds:
                                relevant_preds.add(bp)
                                changed = True
            filtered_facts = [f for f in stored_facts if f.predicate in relevant_preds]
            filtered_rules = [r for r, h_pred, _ in parsed_rules if h_pred in relevant_preds]
            if len(filtered_facts) > 120 and goal_consts:
                exact_hits = [f for f in filtered_facts if any(c in f.args for c in goal_consts)]
                if exact_hits:
                    other_hits = [f for f in filtered_facts if f not in exact_hits]
                    filtered_facts = (exact_hits + other_hits)[:120]
        else:
            filtered_facts = stored_facts
            filtered_rules = stored_rules

        lines = [format_term(f.predicate, f.args) + "." for f in filtered_facts]
        lines.extend(f"{r.head} :- {r.body}." for r in filtered_rules)
        program = "\n".join(lines) + f"\n?- {clean_goal}"
        res = datalog.query(program)
        return {
            "goal": g,
            "supported": res.mode == "Supported by premises",
            "review": res.mode,
            "text": res.text,
            "sources": [s.text for s in (res.rows or ())],
        }

    def retrieve_verified_context(self, question: str, *, max_facts: int = 12) -> list[dict[str, Any]]:
        """Retrieve relevant asserted + multi-hop deduced facts matching a natural-language question."""
        q_tokens = {
            t for t in _TOKEN_RE.findall((question or "").lower())
            if t not in _STOPWORDS
        }
        if not q_tokens:
            return []

        all_facts = self.derive_all()
        scored: list[tuple[float, dict[str, Any]]] = []
        for item in all_facts:
            pred_tokens = set(_TOKEN_RE.findall(item["predicate"].replace("_", " ")))
            arg_tokens: set[str] = set()
            for a in item["args"]:
                arg_tokens.add(a)
                arg_tokens.update(_TOKEN_RE.findall(a.replace("_", " ")))
            entity_hits = len(q_tokens & arg_tokens)
            pred_hits = len(q_tokens & pred_tokens)
            if entity_hits == 0 and pred_hits == 0:
                continue
            # Strongly reward entity hits + bonus for newly derived multi-hop deductions!
            score = (entity_hits * 3.0) + (pred_hits * 1.5) + (0.75 if item["derived"] else 0.0)
            scored.append((score, item))

        scored.sort(key=lambda x: (-x[0], not x[1]["derived"], x[1]["text"]))
        return [item for _, item in scored[:max_facts]]

    def format_prompt_grounding(self, question: str, *, max_facts: int = 12) -> str:
        """Render authoritative symbolic facts & deductions for injection into the neural Language Cortex."""
        hits = self.retrieve_verified_context(question, max_facts=max_facts)
        if not hits:
            return ""
        lines = ["Verified symbolic knowledge & logical deductions (authoritative — do not contradict):"]
        for h in hits:
            tag = h["provenance"]
            lines.append(f"- {h['text']} [{tag}]")
        return "\n".join(lines)


def handle_symbolic_command(brain: SymbolicBrain, text: str) -> str | None:
    """Handle `/teach`, `/prove`, `/kb`, `/facts`, and `/forget-fact` commands."""
    s = (text or "").strip()
    if not s:
        return None

    m_teach = re.match(r"^/teach\s+(.+)$", s, re.I | re.S)
    if m_teach:
        try:
            res = brain.teach(m_teach.group(1).strip())
            return f"Stored symbolic {res['kind']} #{res['id']}: {res['text']}"
        except ValueError as exc:
            return f"Could not store symbolic entry: {exc}"

    m_prove = re.match(r"^/(?:prove|deduce)\s+(.+)$", s, re.I | re.S)
    if m_prove:
        res = brain.prove(m_prove.group(1).strip())
        return res["text"]

    m_kb = re.match(r"^/(?:kb|facts)(?:\s+(.*))?$", s, re.I)
    if m_kb:
        filt = (m_kb.group(1) or "").strip()
        if filt:
            hits = brain.retrieve_verified_context(filt, max_facts=20)
            if not hits:
                return f"No symbolic facts or deductions matched {filt!r}."
            lines = [f"Symbolic Knowledge Graph matches for {filt!r}:"]
            for h in hits:
                lines.append(f"- {h['text']} [{h['provenance']}]")
            return "\n".join(lines)
        facts = brain.list_facts()
        rules = brain.list_rules()
        if not facts and not rules:
            return "Symbolic Knowledge Graph is empty. Use `/teach ally_of(tomey, kosciusko)` or `/teach Enoch is the seat of Tomey`."
        lines = [f"Symbolic Knowledge Graph ({len(facts)} facts, {len(rules)} rules):"]
        for f in facts[:20]:
            lines.append(f"  [F{f.id}] {format_term(f.predicate, f.args)}")
        for r in rules[:15]:
            lines.append(f"  [R{r.id}] {r.head} :- {r.body}")
        return "\n".join(lines)

    m_del = re.match(r"^/forget-fact\s+(\d+)$", s, re.I)
    if m_del:
        ok = brain.delete_entry(int(m_del.group(1)))
        return f"Removed symbolic entry #{m_del.group(1)}." if ok else f"No symbolic entry #{m_del.group(1)} found."

    return None


def answer_with_language_cortex(
    brain: SymbolicBrain,
    question: str,
    generate_fn: Callable[[str], str | None],
) -> tuple[str, dict[str, Any]]:
    """Neuro-Symbolic Language Cortex: exact symbolic deduction first, neural prose synthesis second."""
    q = (question or "").strip()
    if q.startswith("?-"):
        proof = brain.prove(q)
        return proof["text"], {"mode": "exact_symbolic_proof", "supported": proof["supported"], "hits": 1 if proof["supported"] else 0}

    hits = brain.retrieve_verified_context(q, max_facts=12)
    grounding = brain.format_prompt_grounding(q, max_facts=12)
    if grounding:
        cortex_prompt = (
            f"{grounding}\n\n"
            "You are acting as a clear, concise Language Cortex over the verified symbolic facts above. "
            "Answer the question directly using those verified facts and deductions without inventing contradictions.\n\n"
            f"Question: {q}\nAnswer:"
        )
    else:
        cortex_prompt = q

    reply = (generate_fn(cortex_prompt) or "").strip()
    return reply, {
        "mode": "neuro_symbolic_cortex",
        "symbolic_hits": len(hits),
        "derived_hits": sum(1 for h in hits if h["derived"]),
    }
