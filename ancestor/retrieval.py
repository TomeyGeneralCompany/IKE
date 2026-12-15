"""SHA-256 verified sovereign corpus retrieval over owner manuscripts & lexicon.

Proprietary implementation for Tomey General Company, LLC.
Builds a read-through SQLite FTS5 index over verified Corpus records without
ever mutating canonical source tables. Every returned record passes live
SHA-256 integrity verification, and all queries are thread-safe for concurrent
Hub HTTP requests.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re
import sqlite3
import threading

from .corpus import Corpus, SourceRecord
from .governance import Constitution
from .public_library import import_published_library
from .public_training_setup import OWNER_THREE_AXIOMS

TOKEN_RE = re.compile(r"[A-Za-z0-9_']+")
STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "can", "could",
    "did", "do", "does", "for", "from", "had", "has", "have", "he", "her",
    "here", "him", "his", "how", "i", "if", "in", "into", "is", "it", "its",
    "me", "my", "no", "not", "of", "on", "or", "our", "out", "she", "should",
    "so", "some", "that", "the", "their", "them", "then", "there", "these",
    "they", "this", "to", "us", "was", "we", "were", "what", "when", "where",
    "which", "who", "why", "will", "with", "would", "you", "your", "explain",
    "tell", "describe", "about", "define", "please", "give", "show", "make",
})


@dataclass(frozen=True)
class EvidenceItem:
    record_id: str
    document_id: str
    document_title: str
    paragraph_number: int
    kind: str
    exact_text: str
    text_sha: str
    score: float
    is_prerequisite: bool = False

    def to_dict(self) -> dict:
        return {
            "record_id": self.record_id,
            "document_id": self.document_id,
            "document_title": self.document_title,
            "paragraph_number": self.paragraph_number,
            "kind": self.kind,
            "exact_text": self.exact_text,
            "text_sha": self.text_sha,
            "score": round(float(self.score), 6),
            "is_prerequisite": self.is_prerequisite,
        }


def extract_query_terms(query: str, *, max_terms: int = 12) -> list[str]:
    """Extract normalized alphanumeric search tokens without FTS syntax injection."""
    seen: set[str] = set()
    terms: list[str] = []
    for raw in TOKEN_RE.findall(query or ""):
        clean = raw.strip("'").lower()
        if len(clean) < 2 or clean in STOPWORDS or clean in seen:
            continue
        seen.add(clean)
        terms.append(clean)
        if len(terms) >= max_terms:
            break
    if not terms:
        for raw in TOKEN_RE.findall(query or ""):
            clean = raw.strip("'").lower()
            if clean and clean not in seen:
                seen.add(clean)
                terms.append(clean)
                if len(terms) >= max_terms:
                    break
    return terms


class CorpusRetriever:
    """Thread-safe deterministic BM25/FTS5 retriever backed by SHA-256 verified Corpus records."""

    def __init__(self, corpus: Corpus):
        self.corpus = corpus
        self.db_path = Path(corpus.root) / "index.sqlite3"
        self._fts_available = False
        self._lock = threading.RLock()
        self._init_index()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, timeout=30.0)

    def _init_index(self) -> None:
        with self._lock, self._connect() as con:
            con.execute(
                "CREATE TABLE IF NOT EXISTS retrieval_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            try:
                con.execute(
                    """CREATE VIRTUAL TABLE IF NOT EXISTS corpus_fts USING fts5(
                        record_id UNINDEXED,
                        document_id UNINDEXED,
                        kind UNINDEXED,
                        exact_text,
                        tokenize='porter unicode61'
                    )"""
                )
                self._fts_available = True
            except sqlite3.OperationalError:
                self._fts_available = False
        self.sync_index()

    @staticmethod
    def _corpus_fingerprint(con: sqlite3.Connection) -> str:
        row = con.execute(
            "SELECT COUNT(*), COALESCE(GROUP_CONCAT(text_sha, ''), '') FROM "
            "(SELECT text_sha FROM records ORDER BY id)"
        ).fetchone()
        count = row[0] if row else 0
        blob = f"{count}:{row[1] if row else ''}".encode("utf-8")
        return sha256(blob).hexdigest()

    def sync_index(self) -> int:
        """Rebuild the read-through FTS5 index whenever canonical corpus records change."""
        with self._lock, self._connect() as con:
            total = int(con.execute("SELECT COUNT(*) FROM records").fetchone()[0])
            if not self._fts_available:
                return total
            fp = self._corpus_fingerprint(con)
            cur = con.execute(
                "SELECT value FROM retrieval_meta WHERE key='corpus_fingerprint'"
            ).fetchone()
            if cur and cur[0] == fp:
                return total
            con.execute("DELETE FROM corpus_fts")
            con.execute(
                "INSERT INTO corpus_fts (record_id, document_id, kind, exact_text) "
                "SELECT id, document_id, kind, exact_text FROM records"
            )
            con.execute(
                "INSERT OR REPLACE INTO retrieval_meta VALUES('corpus_fingerprint', ?)",
                (fp,),
            )
            return total

    @staticmethod
    def _get_verified(con: sqlite3.Connection, record_id: str) -> SourceRecord:
        row = con.execute(
            "SELECT id,document_id,paragraph_number,exact_text,kind,coalesce(parent_id,''),text_sha "
            "FROM records WHERE id=?",
            (record_id,),
        ).fetchone()
        if row is None:
            raise KeyError(record_id)
        if sha256(row[3].encode("utf-8")).hexdigest() != row[6]:
            raise ValueError("Source record integrity failure")
        return SourceRecord(*row)

    @classmethod
    def _prerequisites(cls, con: sqlite3.Connection, record_id: str) -> list[SourceRecord]:
        ids = con.execute(
            "SELECT dst FROM dependencies WHERE src=? ORDER BY dst", (record_id,)
        ).fetchall()
        return [cls._get_verified(con, row[0]) for row in ids]

    def document_summary(self) -> list[dict]:
        with self._connect() as con:
            rows = con.execute(
                """SELECT d.id, d.title, COUNT(r.id)
                   FROM documents d
                   LEFT JOIN records r ON r.document_id = d.id
                   GROUP BY d.id, d.title
                   ORDER BY d.id"""
            ).fetchall()
        return [{"id": r[0], "title": r[1], "records": int(r[2])} for r in rows]

    def search(
        self,
        query: str,
        *,
        limit: int = 6,
        document_id: str | None = None,
        include_prerequisites: bool = True,
        kinds: tuple[str, ...] = ("paragraph", "pdf_page", "dictionary"),
    ) -> list[EvidenceItem]:
        """Retrieve ranked, SHA-256 verified records matching query."""
        self.sync_index()
        terms = extract_query_terms(query)
        if not terms or limit <= 0:
            return []

        with self._connect() as con:
            titles = {
                row[0]: row[1]
                for row in con.execute("SELECT id, title FROM documents").fetchall()
            }
            ranked_ids: list[tuple[str, float]] = []
            if self._fts_available:
                ranked_ids = self._fts_search(con, terms, limit=limit * 2, document_id=document_id, kinds=kinds)
            if not ranked_ids:
                ranked_ids = self._fallback_scan(con, terms, limit=limit * 2, document_id=document_id, kinds=kinds)

            results: list[EvidenceItem] = []
            seen: set[str] = set()
            for record_id, score in ranked_ids:
                if record_id in seen:
                    continue
                rec = self._get_verified(con, record_id)  # enforces SHA-256 check!
                seen.add(rec.id)
                results.append(
                    EvidenceItem(
                        record_id=rec.id,
                        document_id=rec.document_id,
                        document_title=titles.get(rec.document_id, rec.document_id),
                        paragraph_number=rec.paragraph_number,
                        kind=rec.kind,
                        exact_text=rec.exact_text,
                        text_sha=rec.source_hash,
                        score=score,
                        is_prerequisite=False,
                    )
                )
                if include_prerequisites:
                    for prereq in self._prerequisites(con, rec.id):
                        if prereq.id in seen:
                            continue
                        seen.add(prereq.id)
                        results.append(
                            EvidenceItem(
                                record_id=prereq.id,
                                document_id=prereq.document_id,
                                document_title=titles.get(prereq.document_id, prereq.document_id),
                                paragraph_number=prereq.paragraph_number,
                                kind=prereq.kind,
                                exact_text=prereq.exact_text,
                                text_sha=prereq.source_hash,
                                score=score * 0.9,
                                is_prerequisite=True,
                            )
                        )
                if len(results) >= limit:
                    break
            return results[:limit]

    @staticmethod
    def _fts_search(
        con: sqlite3.Connection,
        terms: list[str],
        *,
        limit: int,
        document_id: str | None,
        kinds: tuple[str, ...],
    ) -> list[tuple[str, float]]:
        placeholders = ",".join("?" for _ in kinds)
        base_filter = f"kind IN ({placeholders})"
        params_tail: list = list(kinds)
        if document_id:
            base_filter += " AND document_id = ?"
            params_tail.append(document_id)

        quoted = [f'"{t}"' for t in terms]
        queries = []
        if len(quoted) >= 2:
            queries.append(" AND ".join(quoted[:5]))
        queries.append(" OR ".join(quoted))

        collected: list[tuple[str, float]] = []
        seen: set[str] = set()
        for fts_q in queries:
            sql = (
                f"SELECT record_id, -bm25(corpus_fts) AS rank_score "
                f"FROM corpus_fts WHERE corpus_fts MATCH ? AND {base_filter} "
                f"ORDER BY bm25(corpus_fts) ASC LIMIT ?"
            )
            rows = con.execute(sql, [fts_q, *params_tail, limit]).fetchall()
            for rid, score in rows:
                if rid not in seen:
                    seen.add(rid)
                    collected.append((rid, max(0.01, float(score or 0.0))))
            if len(collected) >= limit:
                break
        return collected[:limit]

    @staticmethod
    def _fallback_scan(
        con: sqlite3.Connection,
        terms: list[str],
        *,
        limit: int,
        document_id: str | None,
        kinds: tuple[str, ...],
    ) -> list[tuple[str, float]]:
        placeholders = ",".join("?" for _ in kinds)
        sql = f"SELECT id, exact_text FROM records WHERE kind IN ({placeholders})"
        params: list = list(kinds)
        if document_id:
            sql += " AND document_id = ?"
            params.append(document_id)
        scored: list[tuple[str, float]] = []
        for rid, text in con.execute(sql, params):
            low = text.lower()
            hits = sum(1 for t in terms if t in low)
            if hits > 0:
                density = sum(low.count(t) for t in terms) / max(100, len(low))
                scored.append((rid, float(hits) + density * 10.0))
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[:limit]


def format_evidence_packet(items: list[EvidenceItem], *, max_chars: int = 5500) -> str:
    """Render verified retrieved corpus passages with exact citation IDs."""
    if not items:
        return "(No direct manuscript passages retrieved for this query.)"
    lines: list[str] = []
    used = 0
    for item in items:
        role = " [PREREQUISITE]" if item.is_prerequisite else ""
        header = f"[{item.record_id}] ({item.document_title}){role}\n"
        body = item.exact_text.strip()
        if len(body) > 1100:
            body = body[:1097].rstrip() + "..."
        chunk = header + body + "\n\n"
        if used + len(chunk) > max_chars and lines:
            break
        lines.append(chunk)
        used += len(chunk)
    return "".join(lines).strip()


def bootstrap_sovereign_library(
    repo_root: str | Path,
    data_root: str | Path,
    governance_path: str | Path,
) -> dict:
    """Verify & import all 11 owner works, lock Constitution, and build FTS5 index."""
    repo_root = Path(repo_root)
    data_root = Path(data_root)
    governance_path = Path(governance_path)
    pub_root = repo_root / "published_library"
    if not pub_root.is_dir():
        raise FileNotFoundError(f"Published library directory not found: {pub_root}")

    imported = import_published_library(pub_root, data_root)
    if governance_path.exists():
        constitution = Constitution.load(governance_path)
        if constitution.axioms != OWNER_THREE_AXIOMS:
            raise ValueError("Existing governance manifest axioms differ from canonical owner axioms")
    else:
        constitution = Constitution(OWNER_THREE_AXIOMS)
        constitution.save_initial(governance_path)

    corpus = Corpus(data_root)
    retriever = CorpusRetriever(corpus)
    indexed_records = retriever.sync_index()
    return {
        "documents": imported["owner_published_sources"],
        "indexed_records": indexed_records,
        "governance_sha256": constitution.digest(),
        "data_root": str(data_root),
        "governance_path": str(governance_path),
    }
