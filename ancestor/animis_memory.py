"""Persistent cross-session episodic & standing-fact memory for IKE.

Pure Python stdlib (sqlite3) so it runs offline on any CPU machine with zero
external dependencies. Strictly isolated from immutable constitutional axioms:
memory records owner facts, ongoing project context, and compressed session
episodes, and can be inspected, edited, or pruned by the owner at any time.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import re
import sqlite3
import threading
import time
from typing import Any


_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "can", "could", "did", "do", "does", "for", "from", "had", "has", "have",
    "he", "her", "here", "him", "his", "how", "i", "if", "in", "into", "is",
    "it", "its", "just", "me", "might", "my", "no", "not", "now", "of", "on",
    "or", "our", "out", "please", "said", "say", "she", "should", "so", "some",
    "than", "that", "the", "their", "them", "then", "there", "these", "they",
    "this", "to", "too", "up", "us", "very", "was", "we", "were", "what",
    "when", "where", "which", "who", "why", "will", "with", "would", "you",
    "your", "about", "remember", "recall", "know", "tell", "ike",
})

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_'-]{1,}")

REMEMBER_CMD_RE = re.compile(
    r"^(?:/remember|remember(?:\s+that|\s+this)?(?:\s*[:,-])?)\s+(.+)$",
    re.I | re.S,
)
FORGET_CMD_RE = re.compile(
    r"^(?:/forget|forget(?:\s+about|\s+that)?(?:\s*[:,-])?)\s+(.+)$",
    re.I | re.S,
)
MEMORY_CMD_RE = re.compile(
    r"^(?:/memory(?:\s+(.+))?|what\s+do\s+you\s+remember(?:\s+about\s+(.+?))?[?.!]*)$",
    re.I,
)


def _tokenize(text: str) -> list[str]:
    return [
        tok for tok in _TOKEN_RE.findall((text or "").lower())
        if tok not in _STOPWORDS and len(tok) >= 2
    ]


def _compact(text: str, limit: int = 240) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 1].rstrip() + "..."


def _classify_fact(text: str) -> str:
    low = text.lower()
    if re.search(r"\b(project|repo|game|book|app|code|build\w*|working on|enoch|ike|zaya)\b", low):
        return "project"
    if re.search(r"\b(prefer|style|always|never|hate|like|tone|format|avoid)\b", low):
        return "preference"
    if re.search(r"\b(hardware|gpu|cpu|laptop|linux|windows|ram|offline)\b", low):
        return "environment"
    return "general"


@dataclass(frozen=True)
class MemoryFact:
    id: int
    category: str
    content: str
    created_at: float
    updated_at: float
    source: str = "owner"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MemoryEpisode:
    id: int
    topic: str
    user_summary: str
    reply_summary: str
    mode: str
    created_at: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AnimisMemory:
    """Thread-safe local SQLite memory store for standing facts and episodic recall."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    category TEXT NOT NULL,
                    content TEXT NOT NULL UNIQUE,
                    tokens TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'owner',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS episodes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    topic TEXT NOT NULL,
                    user_summary TEXT NOT NULL,
                    reply_summary TEXT NOT NULL,
                    tokens TEXT NOT NULL,
                    mode TEXT NOT NULL DEFAULT 'chat',
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS task_notes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    goal TEXT NOT NULL,
                    status TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                """
            )

    def remember(
        self,
        content: str,
        *,
        category: str | None = None,
        source: str = "owner",
    ) -> MemoryFact:
        cleaned = re.sub(r"\s+", " ", (content or "").strip())
        if not cleaned:
            raise ValueError("Cannot remember an empty fact.")
        cat = (category or _classify_fact(cleaned)).strip().lower() or "general"
        tokens = " ".join(sorted(set(_tokenize(cleaned))))
        now = time.time()
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM facts WHERE lower(content) = lower(?)", (cleaned,)
            ).fetchone()
            if existing:
                conn.execute(
                    "UPDATE facts SET category=?, tokens=?, source=?, updated_at=? WHERE id=?",
                    (cat, tokens, source, now, existing["id"]),
                )
                return MemoryFact(
                    id=int(existing["id"]),
                    category=cat,
                    content=str(existing["content"]),
                    created_at=float(existing["created_at"]),
                    updated_at=now,
                    source=source,
                )
            cur = conn.execute(
                "INSERT INTO facts(category, content, tokens, source, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (cat, cleaned, tokens, source, now, now),
            )
            return MemoryFact(
                id=int(cur.lastrowid),
                category=cat,
                content=cleaned,
                created_at=now,
                updated_at=now,
                source=source,
            )

    def forget(self, query: str) -> int:
        q = (query or "").strip()
        if not q:
            return 0
        with self._lock, self._connect() as conn:
            if q.isdigit():
                cur = conn.execute("DELETE FROM facts WHERE id = ?", (int(q),))
                return cur.rowcount
            q_tokens = set(_tokenize(q))
            rows = conn.execute("SELECT id, content, tokens FROM facts").fetchall()
            to_delete: list[int] = []
            low_q = q.lower()
            for r in rows:
                content_low = str(r["content"]).lower()
                row_tokens = set(str(r["tokens"]).split())
                if low_q in content_low or (q_tokens and q_tokens.issubset(row_tokens)):
                    to_delete.append(int(r["id"]))
            if not to_delete:
                return 0
            conn.executemany("DELETE FROM facts WHERE id = ?", [(i,) for i in to_delete])
            return len(to_delete)

    def list_facts(self, *, limit: int = 50) -> list[MemoryFact]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM facts ORDER BY updated_at DESC LIMIT ?", (int(limit),)
            ).fetchall()
        return [
            MemoryFact(
                id=int(r["id"]),
                category=str(r["category"]),
                content=str(r["content"]),
                created_at=float(r["created_at"]),
                updated_at=float(r["updated_at"]),
                source=str(r["source"]),
            )
            for r in rows
        ]

    def record_episode(
        self,
        user_text: str,
        reply_text: str,
        *,
        mode: str = "chat",
        max_episodes: int = 400,
    ) -> MemoryEpisode | None:
        u_clean = _compact(user_text, 220)
        r_clean = _compact(reply_text, 280)
        if len(u_clean) < 8 or len(r_clean) < 16:
            return None
        if r_clean.startswith(("I couldn't verify", "I couldn't locate")):
            return None
        toks = _tokenize(u_clean + " " + r_clean)
        if len(toks) < 3:
            return None
        topic = " ".join(toks[:5])
        token_str = " ".join(sorted(set(toks)))
        now = time.time()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO episodes(topic, user_summary, reply_summary, tokens, mode, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (topic, u_clean, r_clean, token_str, mode, now),
            )
            conn.execute(
                "DELETE FROM episodes WHERE id NOT IN "
                "(SELECT id FROM episodes ORDER BY created_at DESC LIMIT ?)",
                (int(max_episodes),),
            )
            return MemoryEpisode(
                id=int(cur.lastrowid),
                topic=topic,
                user_summary=u_clean,
                reply_summary=r_clean,
                mode=mode,
                created_at=now,
            )

    def list_episodes(self, *, limit: int = 20) -> list[MemoryEpisode]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM episodes ORDER BY created_at DESC LIMIT ?", (int(limit),)
            ).fetchall()
        return [
            MemoryEpisode(
                id=int(r["id"]),
                topic=str(r["topic"]),
                user_summary=str(r["user_summary"]),
                reply_summary=str(r["reply_summary"]),
                mode=str(r["mode"]),
                created_at=float(r["created_at"]),
            )
            for r in rows
        ]

    def record_task(self, goal: str, status: str, summary: str) -> None:
        now = time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO task_notes(goal, status, summary, created_at) VALUES (?, ?, ?, ?)",
                (_compact(goal, 200), status, _compact(summary, 320), now),
            )

    def search(
        self,
        query: str,
        *,
        fact_limit: int = 4,
        episode_limit: int = 3,
        min_score: float = 0.25,
    ) -> dict[str, list[Any]]:
        """Hybrid lexical + recency retrieval across standing facts and past episodes."""
        q_tokens = set(_tokenize(query))
        now = time.time()
        matched_facts: list[tuple[float, MemoryFact]] = []
        matched_episodes: list[tuple[float, MemoryEpisode]] = []

        with self._lock, self._connect() as conn:
            fact_rows = conn.execute("SELECT * FROM facts ORDER BY updated_at DESC LIMIT 250").fetchall()
            ep_rows = conn.execute("SELECT * FROM episodes ORDER BY created_at DESC LIMIT 250").fetchall()

        if q_tokens:
            for r in fact_rows:
                row_tokens = set(str(r["tokens"]).split())
                if not row_tokens:
                    continue
                overlap: float = float(len(q_tokens & row_tokens))
                if overlap == 0:
                    overlap = sum(
                        1 for qt in q_tokens
                        if len(qt) >= 5 and any(rt.startswith(qt[:5]) for rt in row_tokens)
                    ) * 0.65
                if overlap <= 0:
                    continue
                score = overlap / math.sqrt(len(q_tokens) * max(1, len(row_tokens)))
                age_days = max(0.0, (now - float(r["updated_at"])) / 86400.0)
                score += 0.08 / (1.0 + age_days * 0.1)
                if score >= min_score:
                    matched_facts.append((
                        score,
                        MemoryFact(
                            id=int(r["id"]),
                            category=str(r["category"]),
                            content=str(r["content"]),
                            created_at=float(r["created_at"]),
                            updated_at=float(r["updated_at"]),
                            source=str(r["source"]),
                        ),
                    ))

            for r in ep_rows:
                row_tokens = set(str(r["tokens"]).split())
                if not row_tokens:
                    continue
                overlap = float(len(q_tokens & row_tokens))
                if overlap < 2 and len(q_tokens) > 1:
                    continue
                if overlap == 0:
                    continue
                score = overlap / math.sqrt(len(q_tokens) * max(1, len(row_tokens)))
                age_days = max(0.0, (now - float(r["created_at"])) / 86400.0)
                score += 0.06 / (1.0 + age_days * 0.15)
                if score >= min_score + 0.05:
                    matched_episodes.append((
                        score,
                        MemoryEpisode(
                            id=int(r["id"]),
                            topic=str(r["topic"]),
                            user_summary=str(r["user_summary"]),
                            reply_summary=str(r["reply_summary"]),
                            mode=str(r["mode"]),
                            created_at=float(r["created_at"]),
                        ),
                    ))

        matched_facts.sort(key=lambda pair: pair[0], reverse=True)
        matched_episodes.sort(key=lambda pair: pair[0], reverse=True)
        return {
            "facts": [f for _, f in matched_facts[:fact_limit]],
            "episodes": [e for _, e in matched_episodes[:episode_limit]],
        }

    def format_prompt_context(self, query: str, *, max_chars: int = 750) -> str:
        """Return a compact, non-intrusive memory block for relevant standing facts & episodes."""
        hits = self.search(query, fact_limit=3, episode_limit=2)
        lines: list[str] = []
        if hits["facts"]:
            lines.append("Standing owner notes:")
            for f in hits["facts"]:
                lines.append(f"- [{f.category}] {f.content}")
        if hits["episodes"]:
            lines.append("Relevant prior session notes:")
            for e in hits["episodes"]:
                lines.append(f"- Earlier Q: {e.user_summary} -> A: {_compact(e.reply_summary, 150)}")
        if not lines:
            return ""
        block = "\n".join(lines)
        if len(block) > max_chars:
            block = block[: max_chars - 1].rstrip() + "..."
        return block

    def summary_payload(self) -> dict[str, Any]:
        facts = self.list_facts(limit=100)
        episodes = self.list_episodes(limit=25)
        return {
            "fact_count": len(facts),
            "episode_count": len(episodes),
            "facts": [f.to_dict() for f in facts],
            "episodes": [e.to_dict() for e in episodes],
        }


def handle_memory_command(text: str, memory: AnimisMemory) -> tuple[str, str] | None:
    """Handle explicit /remember, /forget, and /memory chat commands deterministically."""
    stripped = (text or "").strip()
    m_rem = REMEMBER_CMD_RE.match(stripped)
    if m_rem:
        payload = m_rem.group(1).strip()
        if len(payload) < 3:
            return ("Tell me what fact or preference you want me to remember.", "Memory")
        fact = memory.remember(payload)
        return (
            f"Saved to persistent memory (#{fact.id}, {fact.category}): {fact.content}",
            "Memory saved",
        )

    m_for = FORGET_CMD_RE.match(stripped)
    if m_for:
        target = m_for.group(1).strip()
        removed = memory.forget(target)
        if removed:
            noun = "note" if removed == 1 else "notes"
            return (f"Removed {removed} matching memory {noun} for '{target}'.", "Memory updated")
        return (f"I did not find any saved memory matching '{target}'.", "Memory")

    m_mem = MEMORY_CMD_RE.match(stripped)
    if m_mem:
        topic = (m_mem.group(1) or m_mem.group(2) or "").strip()
        if topic:
            hits = memory.search(topic, fact_limit=6, episode_limit=4, min_score=0.18)
            lines: list[str] = []
            if hits["facts"]:
                lines.append("Saved notes:")
                for f in hits["facts"]:
                    lines.append(f"- #{f.id} [{f.category}] {f.content}")
            if hits["episodes"]:
                lines.append("Related past exchanges:")
                for e in hits["episodes"]:
                    lines.append(f"- {e.user_summary} -> {_compact(e.reply_summary, 140)}")
            if not lines:
                return (f"I have no saved notes or past exchanges matching '{topic}'.", "Memory")
            return ("\n".join(lines), "Memory recall")
        facts = memory.list_facts(limit=15)
        episodes = memory.list_episodes(limit=5)
        if not facts and not episodes:
            return (
                "Persistent memory is currently empty. Use '/remember <fact>' or say 'remember that ...' to save standing context.",
                "Memory",
            )
        lines = []
        if facts:
            lines.append("Standing owner memory:")
            for f in facts:
                lines.append(f"- #{f.id} [{f.category}] {f.content}")
        if episodes:
            lines.append(f"Recent session episodes stored: {len(episodes)} (showing latest):")
            for e in episodes[:3]:
                lines.append(f"- {e.user_summary}")
        return ("\n".join(lines), "Memory")

    return None
