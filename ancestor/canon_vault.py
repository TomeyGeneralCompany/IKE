"""500-Work Categorized Canon Vault, Resumable Legal Fetcher & FTS5 Engine for IKE.

Pure Python stdlib (zero torch or GPU required). Manages the 500 curated free /
public-domain works across five foundational disciplines:
  - Economics (100 works)
  - Theology (100 works)
  - Philosophy (100 works)
  - Mathematics (100 works)
  - Physics (100 works)

Capabilities:
  1. Offline 500-work catalog bundled at `ancestor/canon_corpus_500.json` and synced
     automatically into `~/.ike/canon_vault.db`.
  2. Polite, resumable multi-source legal text fetcher supporting Project
     Gutenberg, MIT Classics (`.mb.txt` + HTML), Archive.org metadata API,
     arXiv (HTML5 + abstract + PDF), Mises.org (EPUB / PDF / HTML), CCEL
     (TXT / HTML / PDF), OLL, Econlib, OpenStax, MIT OCW, and direct university
     texts. EPUBs parse with pure stdlib `zipfile`; PDFs use `pdftotext` or
     optional `pypdf`/`pdfminer`.
  3. SQLite FTS5 BM25 passage index for sub-millisecond retrieval grounding in
     `LiveController` and `zaya_bridge`, plus local file import (`ingest_local_file`).
  4. Direct bridges into IKE's heterodox engines:
     - `seed_symbolic_brain(...)` -> populates `SymbolicBrain` catalog facts.
     - `build_knn_datastore(...)` -> forward-pass indexes downloaded vault books
       into a `.iknn` Hopfield/kNN-LM token datastore (zero training, CPU-only).

CLI usage:
    python -m ancestor.canon_vault stats
    python -m ancestor.canon_vault fetch --category Theology --limit 25
    python -m ancestor.canon_vault fetch --category all --workers 4
    python -m ancestor.canon_vault search "subjective theory of value" --category Economics
    python -m ancestor.canon_vault import --id CANON-ECON-001 --file book.epub
    python -m ancestor.canon_vault build-knn --ike ike.ike --out ~/.ike/knn_memory.iknn
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import gzip
import hashlib
from html.parser import HTMLParser
import io
import json
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urljoin, urlparse
from urllib.request import Request, urlopen
import zipfile

ROOT = Path(__file__).resolve().parent.parent
CANON_CATALOG_PATH = Path(__file__).resolve().parent / "canon_corpus_500.json"
CANON_PACKS_DIR = Path(__file__).resolve().parent / "canon_packs"
CANON_CATEGORIES: tuple[str, ...] = (
    "Economics",
    "Theology",
    "Philosophy",
    "Mathematics",
    "Physics",
)

_GS_SEMAPHORE = threading.Semaphore(2)
USER_AGENT = "IKE-CanonVault/1.0 (+https://github.com/TomeyGeneralCompany/IKE)"
DEFAULT_TIMEOUT_S = 25.0
MAX_DOWNLOAD_BYTES = 45 * 1024 * 1024  # 45 MB safety cap per work

_WORD_RE = re.compile(r"[a-zA-Z0-9]{2,}")
_STOPWORDS = frozenset({
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "you", "your", "our", "they", "their",
    "into", "about", "which", "when", "where", "what", "who", "how", "why",
    "can", "will", "would", "should", "could", "all", "any", "does", "did",
    "been", "being", "than", "then", "there", "these", "those", "also", "just",
    "some", "more", "most", "very", "such", "only", "over", "under", "between",
    "tell", "explain", "describe", "discuss", "give", "show", "find", "please",
    "book", "books", "work", "works", "vault", "canon",
})

_GUTENBERG_START_RE = re.compile(
    r"\*{3}\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\*{3}",
    re.I,
)
_GUTENBERG_END_RE = re.compile(
    r"\*{3}\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\*{3}",
    re.I,
)


@dataclass(frozen=True)
class VaultHit:
    work_id: str
    category: str
    title: str
    author: str
    chunk_index: int
    text: str
    score: float


def load_canon_catalog(path: str | Path | None = None) -> list[dict[str, Any]]:
    """Load the bundled 500-work canonical corpus catalog JSON."""
    p = Path(path) if path is not None else CANON_CATALOG_PATH
    if not p.is_file():
        return []
    raw = json.loads(p.read_text(encoding="utf-8"))
    works = raw.get("works", []) if isinstance(raw, dict) else raw
    out: list[dict[str, Any]] = []
    for item in works:
        if not isinstance(item, dict):
            continue
        wid = str(item.get("id", "")).strip()
        if not wid:
            continue
        out.append({
            "id": wid,
            "category": str(item.get("category", "General")).strip(),
            "index": int(item.get("index", 0) or 0),
            "title": str(item.get("title", "")).strip(),
            "author": str(item.get("author", "")).strip(),
            "format": str(item.get("format", "")).strip(),
            "url": str(item.get("url", "")).strip(),
        })
    return out


class _HTMLTextExtractor(HTMLParser):
    """Lightweight stdlib HTML-to-prose extractor that ignores chrome/scripts."""

    _SKIP_TAGS = frozenset({
        "script", "style", "noscript", "svg", "nav", "footer", "aside", "iframe", "form",
    })
    _BLOCK_TAGS = frozenset({
        "p", "div", "br", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote",
        "tr", "section", "article", "hr", "dt", "dd", "pre",
    })

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._parts: list[str] = []
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if t == "a":
            for k, v in attrs:
                if k.lower() == "href" and v:
                    self.links.append(v.strip())
        if self._skip_depth == 0 and t in self._BLOCK_TAGS:
            self._parts.append("\n\n" if t != "br" else "\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if self._skip_depth == 0 and t in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and data:
            self._parts.append(data)

    def get_text(self) -> str:
        return normalize_prose("".join(self._parts))


def extract_html_text_and_links(html: str) -> tuple[str, list[str]]:
    """Extract clean readable text and href links from an HTML document."""
    parser = _HTMLTextExtractor()
    try:
        parser.feed(html)
        parser.close()
    except Exception:
        pass
    return parser.get_text(), parser.links


def normalize_prose(text: str) -> str:
    """Normalize line endings, whitespace, and control artifacts in extracted prose."""
    if not text:
        return ""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    # Collapse spaces/tabs within lines while preserving paragraph breaks
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in cleaned.split("\n")]
    out_paragraphs: list[str] = []
    buf: list[str] = []
    for ln in lines:
        if not ln:
            if buf:
                out_paragraphs.append(" ".join(buf))
                buf.clear()
        else:
            buf.append(ln)
    if buf:
        out_paragraphs.append(" ".join(buf))
    return "\n\n".join(p for p in out_paragraphs if p)


def is_clean_prose(text: str) -> bool:
    """Reject binary/encrypted garbage decoded with replacement characters."""
    sample = (text or "")[:8000]
    if len(sample) < 80:
        return False
    bad_repl = sample.count("\ufffd")
    if bad_repl / len(sample) > 0.015:
        return False
    non_ws = [ch for ch in sample if not ch.isspace()]
    if not non_ws:
        return False
    readable = sum(1 for ch in non_ws if ch.isalnum() or ch in ".,;:!?'\"()-—–[]/%$#&+*=<>‘’“”")
    return (readable / len(non_ws)) >= 0.72


def strip_gutenberg_boilerplate(text: str) -> str:
    """Strip standard Project Gutenberg header and footer legal boilerplate."""
    if not text:
        return ""
    start_m = _GUTENBERG_START_RE.search(text)
    if start_m:
        text = text[start_m.end():]
    end_m = _GUTENBERG_END_RE.search(text)
    if end_m:
        text = text[:end_m.start()]
    return normalize_prose(text)


def extract_text_from_epub_bytes(raw: bytes) -> str:
    """Extract clean full text from an EPUB archive using pure stdlib zipfile."""
    parts: list[str] = []
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        names = [
            n for n in zf.namelist()
            if n.lower().endswith((".xhtml", ".html", ".htm"))
            and not n.lower().startswith("__macosx/")
        ]
        names.sort()
        for name in names:
            try:
                content = zf.read(name).decode("utf-8", errors="replace")
            except Exception:
                continue
            txt, _ = extract_html_text_and_links(content)
            if len(txt) >= 40:
                parts.append(txt)
    return normalize_prose("\n\n".join(parts))


def extract_text_from_pdf_bytes(raw: bytes) -> str:
    """Extract text from PDF bytes via `pdftotext`, `pypdf`, or `pdfminer`."""
    pdftotext = shutil.which("pdftotext")
    if pdftotext:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tf:
            tf.write(raw)
            tmp_path = Path(tf.name)
        try:
            proc = subprocess.run(
                [pdftotext, "-enc", "UTF-8", str(tmp_path), "-"],
                capture_output=True,
                timeout=90,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                return normalize_prose(proc.stdout.decode("utf-8", errors="replace"))
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

    gs_bin = shutil.which("gs") or shutil.which("gswin64c") or shutil.which("gswin32c")
    if gs_bin:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tf:
            tf.write(raw)
            tmp_path = Path(tf.name)
        try:
            with _GS_SEMAPHORE:
                proc = subprocess.run(
                    [gs_bin, "-q", "-dNOPAUSE", "-dBATCH", "-dLastPage=250", "-sDEVICE=txtwrite", "-sOutputFile=-", str(tmp_path)],
                    capture_output=True,
                    timeout=25,
                    check=False,
                )
            if proc.returncode == 0 and proc.stdout:
                text = normalize_prose(proc.stdout.decode("utf-8", errors="replace"))
                if text:
                    return text
        except subprocess.TimeoutExpired:
            pass
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

    # Optional Python PDF libraries
    for mod_name in ("pypdf", "PyPDF2"):
        try:
            mod = __import__(mod_name)
            reader = mod.PdfReader(io.BytesIO(raw))
            pages = [(p.extract_text() or "") for p in reader.pages]
            text = normalize_prose("\n\n".join(pages))
            if text:
                return text
        except Exception:
            continue

    try:
        from pdfminer.high_level import extract_text as pdfminer_extract  # type: ignore
        text = normalize_prose(pdfminer_extract(io.BytesIO(raw)) or "")
        if text:
            return text
    except Exception:
        pass

    raise RuntimeError(
        "PDF text extraction requires `pdftotext` (poppler-utils) or `pip install pypdf`."
    )


def chunk_text(
    text: str,
    *,
    chunk_chars: int = 1100,
    overlap_chars: int = 180,
    max_chunks: int = 4000,
) -> list[str]:
    """Split normalized prose into clean overlapping passages for FTS5 indexing."""
    clean = normalize_prose(text)
    if not clean:
        return []
    paragraphs = [p.strip() for p in clean.split("\n\n") if len(p.strip()) >= 20]
    if not paragraphs:
        return [clean[:chunk_chars]]

    chunks: list[str] = []
    buf: list[str] = []
    buf_len = 0

    def flush() -> None:
        nonlocal buf, buf_len
        if not buf:
            return
        combined = "\n\n".join(buf).strip()
        if combined:
            chunks.append(combined)
        if overlap_chars > 0 and combined:
            tail = combined[-overlap_chars:].strip()
            # Snap tail to word boundary
            sp = tail.find(" ")
            if sp > 0 and len(tail) - sp >= 30:
                tail = tail[sp + 1:].strip()
            buf = [tail] if tail else []
            buf_len = len(tail)
        else:
            buf = []
            buf_len = 0

    for para in paragraphs:
        if len(chunks) >= max_chunks:
            break
        if len(para) > chunk_chars * 1.4:
            # Break long paragraph on sentence boundaries or fixed windows
            sentences = re.split(r"(?<=[.!?])\s+", para)
            for sent in sentences:
                sent = sent.strip()
                if not sent:
                    continue
                if len(sent) > chunk_chars:
                    # Hard wrap overly long unpunctuated span
                    for start in range(0, len(sent), max(200, chunk_chars - overlap_chars)):
                        part = sent[start : start + chunk_chars].strip()
                        if part and len(chunks) < max_chunks:
                            chunks.append(part)
                    continue
                if buf_len + len(sent) + 2 > chunk_chars and buf:
                    flush()
                    if len(chunks) >= max_chunks:
                        break
                buf.append(sent)
                buf_len += len(sent) + 2
        else:
            if buf_len + len(para) + 2 > chunk_chars and buf:
                flush()
                if len(chunks) >= max_chunks:
                    break
            buf.append(para)
            buf_len += len(para) + 2

    if buf and len(chunks) < max_chunks:
        combined = "\n\n".join(buf).strip()
        if combined and (not chunks or combined != chunks[-1]):
            chunks.append(combined)

    return chunks[:max_chunks]


def _validate_http_url(url: str) -> str:
    parsed = urlparse((url or "").strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Unsupported or invalid URL: {url!r}")
    return url.strip()


def resolve_source_candidates(url: str) -> list[tuple[str, str]]:
    """Expand a canonical work URL into ordered `(kind, fetch_url)` candidates.

    `kind` is one of: `'gutenberg_txt'`, `'archive_meta'`, `'arxiv_html'`,
    `'arxiv_pdf'`, `'arxiv_abs'`, `'direct_txt'`, `'direct_epub'`, `'direct_pdf'`,
    `'html_discover'`, `'html_direct'`.
    """
    clean = _validate_http_url(url)
    parsed = urlparse(clean)
    host = parsed.netloc.lower()
    path = parsed.path

    # 1. Project Gutenberg
    if "gutenberg.org" in host:
        m = re.search(r"/ebooks/(\d+)", path) or re.search(r"/files/(\d+)", path)
        if m:
            gid = m.group(1)
            return [
                ("gutenberg_txt", f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt"),
                ("gutenberg_txt", f"https://www.gutenberg.org/files/{gid}/{gid}-0.txt"),
                ("gutenberg_txt", f"https://www.gutenberg.org/files/{gid}/{gid}.txt"),
                ("gutenberg_txt", f"https://www.gutenberg.org/ebooks/{gid}.txt.utf-8"),
                ("direct_epub", f"https://www.gutenberg.org/ebooks/{gid}.epub3.images"),
            ]

    # 2. Archive.org details page -> JSON metadata API for clean _djvu.txt / .txt / .epub
    if host in ("archive.org", "www.archive.org") and path.startswith("/details/"):
        ident = path.removeprefix("/details/").strip("/").split("/")[0]
        if ident:
            return [
                ("archive_meta", f"https://archive.org/metadata/{ident}"),
                ("html_discover", clean),
            ]

    # 3. arXiv -> prefer native HTML5 full paper (stdlib), then PDF, then abstract
    if "arxiv.org" in host:
        m = re.search(r"/(?:abs|pdf|html)/([^?#]+?)(?:\.pdf)?/?$", path)
        if m:
            aid = m.group(1)
            return [
                ("arxiv_html", f"https://arxiv.org/html/{aid}"),
                ("arxiv_pdf", f"https://arxiv.org/pdf/{aid}.pdf"),
                ("arxiv_abs", f"https://arxiv.org/abs/{aid}"),
            ]

    # 4. Direct file extensions
    low_path = path.lower()
    if low_path.endswith(".txt"):
        return [("direct_txt", clean)]
    if low_path.endswith(".epub"):
        return [("direct_epub", clean)]
    if low_path.endswith(".pdf"):
        if "ccel.org" in host:
            return [
                ("direct_txt", re.sub(r"\.pdf$", ".txt", clean, flags=re.I)),
                ("html_direct", re.sub(r"\.pdf$", ".html", clean, flags=re.I)),
                ("direct_pdf", clean),
            ]
        return [("direct_pdf", clean)]

    # 5. Mises, MIT Classics, CCEL, OLL, OpenStax, OCW, university landing pages
    if any(
        d in host
        for d in (
            "mises.org",
            "classics.mit.edu",
            "ccel.org",
            "oll.libertyfund.org",
            "open.umn.edu",
            "ocw.mit.edu",
            "openstax.org",
        )
    ):
        return [("html_discover", clean)]

    return [("html_direct", clean)]


def _http_get(url: str, *, timeout: float = DEFAULT_TIMEOUT_S) -> tuple[bytes, str, str]:
    """Fetch bytes over HTTP(S) safely, returning `(data, content_type, final_url)`."""
    valid_url = _validate_http_url(url)
    req = Request(valid_url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
    with urlopen(req, timeout=timeout) as resp:
        ctype = str(resp.headers.get("Content-Type", "")).lower()
        final_url = str(resp.geturl() or valid_url)
        chunks: list[bytes] = []
        total = 0
        while True:
            block = resp.read(65536)
            if not block:
                break
            total += len(block)
            if total > MAX_DOWNLOAD_BYTES:
                raise RuntimeError(f"Response exceeded {MAX_DOWNLOAD_BYTES // (1024*1024)} MB safety limit")
            chunks.append(block)
        return b"".join(chunks), ctype, final_url


def _pick_archive_files(meta: dict[str, Any], ident: str) -> list[tuple[str, str]]:
    """Choose best text-bearing download URLs from an Archive.org metadata payload."""
    files = meta.get("files") if isinstance(meta, dict) else None
    if not isinstance(files, list):
        return []
    ranked: list[tuple[int, str, str]] = []
    for f in files:
        if not isinstance(f, dict):
            continue
        name = str(f.get("name", "")).strip()
        if not name or name.startswith("__"):
            continue
        if str(f.get("private", "")).lower() in ("true", "1", "yes"):
            continue
        if any(bad in name.lower() for bad in ("_encrypted", "_lcp", "_hocr", "_scandata", "_meta.")):
            continue
        low = name.lower()
        dl = f"https://archive.org/download/{ident}/{name}"
        if low.endswith("_djvu.txt"):
            ranked.append((1, "direct_txt", dl))
        elif low.endswith(".txt") and "meta" not in low and "files" not in low:
            ranked.append((2, "direct_txt", dl))
        elif low.endswith(".epub"):
            ranked.append((3, "direct_epub", dl))
        elif low.endswith(".pdf") and not low.endswith("_text.pdf"):
            ranked.append((4, "direct_pdf", dl))
    ranked.sort(key=lambda t: t[0])
    return [(kind, url) for _, kind, url in ranked[:5]]


def _discover_fulltext_links(base_url: str, links: list[str]) -> list[tuple[str, str]]:
    """Find direct `.mb.txt`, `.txt`, `.epub`, or `.pdf` full-text links on a book page."""
    scored: list[tuple[int, str, str]] = []
    seen: set[str] = set()
    for href in links:
        if not href or href.startswith(("#", "mailto:", "javascript:")):
            continue
        full = urljoin(base_url, href)
        if full in seen:
            continue
        parsed = urlparse(full)
        if parsed.scheme not in ("http", "https"):
            continue
        seen.add(full)
        low = parsed.path.lower()
        if low.endswith(".mb.txt"):
            scored.append((0, "direct_txt", full))
        elif low.endswith(".txt") and not any(k in low for k in ("robots.txt", "license", "readme")):
            scored.append((1, "direct_txt", full))
        elif low.endswith(".epub"):
            scored.append((2, "direct_epub", full))
        elif low.endswith(".pdf"):
            scored.append((3, "direct_pdf", full))
    scored.sort(key=lambda t: t[0])
    return [(kind, url) for _, kind, url in scored[:6]]


def _archive_search_fallback(
    title: str,
    author: str,
    *,
    timeout: float,
    getter: Callable[[str, float], tuple[bytes, str, str]],
) -> list[str]:
    """Query Archive.org open-text catalog by title + author surname when a primary host blocks/404s."""
    raw_title = (title or "").strip()
    base_title = re.split(r"[:(\[]", raw_title, maxsplit=1)[0].strip()
    title_variants: list[str] = []
    for cand in (base_title, raw_title):
        clean = " ".join(re.sub(r"[^a-zA-Z0-9\s]", " ", cand).split()[:7])
        if clean and clean not in title_variants:
            title_variants.append(clean)
    if not title_variants:
        return []
    author_tokens = [
        t for t in re.findall(r"[a-zA-Z]{3,}", author or "")
        if t.lower() not in ("the", "von", "van", "and", "eds", "ed", "saint", "sir", "rev")
    ]
    surname = author_tokens[-1] if author_tokens else ""

    seen: list[str] = []
    queries: list[str] = []
    for tv in title_variants:
        if surname:
            queries.append(f'title:("{tv}") AND creator:("{surname}") AND mediatype:texts AND -collection:inlibrary AND -collection:printdisabled')
            queries.append(f'title:("{tv}") AND creator:("{surname}") AND mediatype:texts AND -collection:inlibrary')
        queries.append(f'title:("{tv}") AND mediatype:texts AND -collection:inlibrary AND -collection:printdisabled')

    for q in queries[:3]:
        search_url = "https://archive.org/advancedsearch.php?" + urlencode({
            "q": q,
            "fl[]": "identifier",
            "rows": "8",
            "output": "json",
        })
        try:
            raw, _, _ = getter(search_url, timeout)
            data = json.loads(raw.decode("utf-8", errors="replace"))
            docs = (data.get("response") or {}).get("docs") or []
            for d in docs:
                if isinstance(d, dict) and d.get("identifier"):
                    ident = str(d["identifier"]).strip()
                    if ident and ident not in seen:
                        seen.append(ident)
            if len(seen) >= 3:
                break
        except Exception:
            continue
    return seen[:6]


def fetch_work_text(
    work: dict[str, Any],
    *,
    timeout: float = DEFAULT_TIMEOUT_S,
    http_get: Callable[[str, float], tuple[bytes, str, str]] | None = None,
    allow_archive_fallback: bool = True,
) -> tuple[str, str]:
    """Fetch and extract clean text for a single canonical work.

    Returns `(extracted_text, resolved_url)`.
    Raises `RuntimeError` if all legal resolution strategies fail.
    """
    getter = http_get or (lambda u, t: _http_get(u, timeout=t))
    url = str(work.get("url", "")).strip()
    candidates = resolve_source_candidates(url)
    errors: list[str] = []

    def decode_payload(kind: str, raw: bytes, ctype: str, final_url: str) -> str:
        if raw[:2] == b"\x1f\x8b":
            try:
                raw = gzip.decompress(raw)
            except OSError:
                pass
        low_url = final_url.lower()
        if raw[:4] == b"%PDF" or kind in ("direct_pdf", "arxiv_pdf") or "application/pdf" in ctype or low_url.endswith(".pdf"):
            text = extract_text_from_pdf_bytes(raw)
        elif raw[:2] == b"PK" or kind == "direct_epub" or "epub" in ctype or low_url.endswith(".epub"):
            text = extract_text_from_epub_bytes(raw)
        else:
            decoded = raw.decode("utf-8", errors="replace")
            if kind == "gutenberg_txt":
                text = strip_gutenberg_boilerplate(decoded)
            elif kind == "direct_txt" or ("text/plain" in ctype and "<html" not in decoded[:400].lower()):
                text = normalize_prose(decoded)
            else:
                text, _ = extract_html_text_and_links(decoded)
        if not is_clean_prose(text):
            raise RuntimeError(f"Rejected unreadable/binary payload from {final_url}")
        return text

    for kind, cand_url in candidates:
        try:
            raw, ctype, final_url = getter(cand_url, timeout)
            if kind == "archive_meta":
                meta = json.loads(raw.decode("utf-8", errors="replace"))
                ident = cand_url.rstrip("/").split("/")[-1]
                for sub_kind, sub_url in _pick_archive_files(meta, ident):
                    try:
                        s_raw, s_ctype, s_final = getter(sub_url, timeout)
                        text = decode_payload(sub_kind, s_raw, s_ctype, s_final)
                        if len(text) >= 400:
                            return text, s_final
                    except Exception as exc:
                        errors.append(f"{sub_url}: {exc}")
                continue

            if kind == "html_discover" and "html" in ctype or (kind == "html_discover" and b"<html" in raw[:1000].lower()):
                html_str = raw.decode("utf-8", errors="replace")
                page_text, links = extract_html_text_and_links(html_str)
                # Try discovered full-text downloads (.mb.txt / .txt / .epub / .pdf) first
                for sub_kind, sub_url in _discover_fulltext_links(final_url, links):
                    try:
                        s_raw, s_ctype, s_final = getter(sub_url, timeout)
                        text = decode_payload(sub_kind, s_raw, s_ctype, s_final)
                        if len(text) >= max(400, len(page_text)):
                            return text, s_final
                    except Exception as exc:
                        errors.append(f"{sub_url}: {exc}")
                if len(page_text) >= 250:
                    return page_text, final_url
                errors.append(f"{cand_url}: landing page had too little prose ({len(page_text)} chars)")
                continue

            text = decode_payload(kind, raw, ctype, final_url)
            min_len = 160 if kind == "arxiv_abs" else 250
            if len(text) >= min_len:
                return text, final_url
            errors.append(f"{cand_url}: extracted text too short ({len(text)} chars)")
        except (HTTPError, URLError, TimeoutError, ValueError, RuntimeError, OSError, zipfile.BadZipFile) as exc:
            errors.append(f"{cand_url}: {exc}")

    # Automatic open-text fallback via Archive.org (rescues Cloudflare-403 or moved public-domain pages)
    if allow_archive_fallback and work.get("title"):
        for ident in _archive_search_fallback(
            str(work.get("title", "")),
            str(work.get("author", "")),
            timeout=timeout,
            getter=getter,
        ):
            try:
                m_raw, _, _ = getter(f"https://archive.org/metadata/{ident}", timeout)
                meta = json.loads(m_raw.decode("utf-8", errors="replace"))
                for sub_kind, sub_url in _pick_archive_files(meta, ident):
                    try:
                        s_raw, s_ctype, s_final = getter(sub_url, timeout)
                        text = decode_payload(sub_kind, s_raw, s_ctype, s_final)
                        if len(text) >= 400:
                            return text, s_final
                    except Exception as exc:
                        errors.append(f"{sub_url}: {exc}")
            except Exception as exc:
                errors.append(f"archive-fallback({ident}): {exc}")

    summary = "; ".join(errors[:4]) or "no working source candidates"
    raise RuntimeError(f"Could not fetch {work.get('id', url)}: {summary}")


def _build_fts_query(query: str) -> tuple[str, list[str]]:
    """Build a safe SQLite FTS5 query and content terms from arbitrary user text."""
    raw_tokens = [t.lower() for t in _WORD_RE.findall(query or "")]
    terms: list[str] = []
    seen: set[str] = set()
    for tok in raw_tokens:
        if len(tok) < 3 or tok in _STOPWORDS or tok in seen:
            continue
        seen.add(tok)
        terms.append(tok)
    if not terms:
        for tok in raw_tokens:
            if tok not in seen:
                seen.add(tok)
                terms.append(tok)
    if not terms:
        return "", []
    # Quote every token so FTS5 operators (AND/OR/NOT/NEAR/-/:) never cause syntax errors
    fts = " OR ".join(f'"{t}"' for t in terms[:14])
    return fts, terms


class CanonVault:
    """Persistent SQLite FTS5 store for IKE's 500-Work Categorized Canon."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        catalog_path: str | Path | None = None,
        texts_dir: str | Path | None = None,
        packs_dir: str | Path | None = None,
        auto_hydrate: bool = False,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.texts_dir = Path(texts_dir) if texts_dir is not None else (self.db_path.parent / "vault_texts")
        self.catalog_path = Path(catalog_path) if catalog_path is not None else CANON_CATALOG_PATH
        self.packs_dir = Path(packs_dir) if packs_dir is not None else CANON_PACKS_DIR
        self._lock = threading.Lock()
        self._init_db()
        self.sync_catalog()
        if auto_hydrate and self.stats()["downloaded_works"] == 0 and self.packs_dir.is_dir():
            self.hydrate_from_packs(self.packs_dir)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS works (
                    work_id TEXT PRIMARY KEY,
                    category TEXT NOT NULL,
                    idx INTEGER NOT NULL,
                    title TEXT NOT NULL,
                    author TEXT NOT NULL,
                    format TEXT NOT NULL,
                    url TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    fetched_url TEXT NOT NULL DEFAULT '',
                    char_count INTEGER NOT NULL DEFAULT 0,
                    passage_count INTEGER NOT NULL DEFAULT 0,
                    sha256 TEXT NOT NULL DEFAULT '',
                    error TEXT NOT NULL DEFAULT '',
                    updated_at REAL NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS passages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    work_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    UNIQUE(work_id, chunk_index),
                    FOREIGN KEY(work_id) REFERENCES works(work_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_works_category ON works(category);
                CREATE INDEX IF NOT EXISTS idx_works_status ON works(status);
                CREATE INDEX IF NOT EXISTS idx_passages_work ON passages(work_id);

                CREATE VIRTUAL TABLE IF NOT EXISTS passages_fts USING fts5(
                    passage_id UNINDEXED,
                    work_id UNINDEXED,
                    category,
                    title,
                    author,
                    text,
                    tokenize='porter unicode61'
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS works_fts USING fts5(
                    work_id UNINDEXED,
                    category,
                    title,
                    author,
                    tokenize='porter unicode61'
                );
                """
            )

    def sync_catalog(self, works: list[dict[str, Any]] | None = None) -> int:
        """Ensure all canonical catalog works exist in `works` and `works_fts`."""
        entries = works if works is not None else load_canon_catalog(self.catalog_path)
        if not entries:
            return 0
        inserted = 0
        with self._lock, self._connect() as conn:
            existing = {
                row["work_id"]
                for row in conn.execute("SELECT work_id FROM works").fetchall()
            }
            for w in entries:
                wid = w["id"]
                if wid in existing:
                    continue
                conn.execute(
                    """
                    INSERT OR IGNORE INTO works
                        (work_id, category, idx, title, author, format, url, status)
                    VALUES (?, ?, ?, ?, ?, ?, ?, 'pending')
                    """,
                    (wid, w["category"], w["index"], w["title"], w["author"], w["format"], w["url"]),
                )
                conn.execute(
                    "INSERT INTO works_fts (work_id, category, title, author) VALUES (?, ?, ?, ?)",
                    (wid, w["category"], w["title"], w["author"]),
                )
                inserted += 1
        return inserted

    def get_work(self, work_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM works WHERE work_id = ?", (work_id.strip(),)).fetchone()
            return dict(row) if row else None

    def list_works(
        self,
        *,
        category: str | None = None,
        status: str | None = None,
        limit: int = 500,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if category and category.lower() != "all":
            clauses.append("LOWER(category) = LOWER(?)")
            params.append(category.strip())
        if status and status.lower() != "all":
            clauses.append("LOWER(status) = LOWER(?)")
            params.append(status.strip())
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM works {where} ORDER BY category, idx LIMIT ? OFFSET ?"
        params.extend([max(1, int(limit)), max(0, int(offset))])
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    def stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            totals = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN status = 'downloaded' THEN 1 ELSE 0 END) AS downloaded,
                    SUM(CASE WHEN status = 'pending' THEN 1 ELSE 0 END) AS pending,
                    SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) AS failed,
                    COALESCE(SUM(passage_count), 0) AS passages,
                    COALESCE(SUM(char_count), 0) AS chars
                FROM works
                """
            ).fetchone()
            cat_rows = conn.execute(
                """
                SELECT
                    category,
                    COUNT(*) AS total,
                    SUM(CASE WHEN status = 'downloaded' THEN 1 ELSE 0 END) AS downloaded,
                    SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) AS failed,
                    COALESCE(SUM(passage_count), 0) AS passages
                FROM works
                GROUP BY category
                ORDER BY category
                """
            ).fetchall()
        by_category = {
            r["category"]: {
                "total": int(r["total"] or 0),
                "downloaded": int(r["downloaded"] or 0),
                "failed": int(r["failed"] or 0),
                "passages": int(r["passages"] or 0),
            }
            for r in cat_rows
        }
        return {
            "db_path": str(self.db_path),
            "total_works": int(totals["total"] or 0),
            "downloaded_works": int(totals["downloaded"] or 0),
            "pending_works": int(totals["pending"] or 0),
            "failed_works": int(totals["failed"] or 0),
            "total_passages": int(totals["passages"] or 0),
            "total_chars": int(totals["chars"] or 0),
            "by_category": by_category,
        }

    def ingest_text(
        self,
        work_id: str,
        text: str,
        *,
        fetched_url: str = "",
        save_copy: bool = True,
        chunk_chars: int = 1100,
    ) -> dict[str, Any]:
        """Chunk and index full text for `work_id` into SQLite FTS5."""
        work = self.get_work(work_id)
        if work is None:
            raise KeyError(f"Unknown canonical work_id: {work_id}")
        clean = normalize_prose(text)
        if not clean:
            raise ValueError(f"Empty text for {work_id}")
        chunks = chunk_text(clean, chunk_chars=chunk_chars)
        digest = hashlib.sha256(clean.encode("utf-8")).hexdigest()
        now = time.time()

        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM passages WHERE work_id = ?", (work_id,))
            conn.execute("DELETE FROM passages_fts WHERE work_id = ?", (work_id,))
            for idx, chunk in enumerate(chunks):
                cur = conn.execute(
                    "INSERT INTO passages (work_id, chunk_index, text) VALUES (?, ?, ?)",
                    (work_id, idx, chunk),
                )
                pid = int(cur.lastrowid)
                conn.execute(
                    """
                    INSERT INTO passages_fts (passage_id, work_id, category, title, author, text)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (pid, work_id, work["category"], work["title"], work["author"], chunk),
                )
            conn.execute(
                """
                UPDATE works
                SET status = 'downloaded',
                    fetched_url = ?,
                    char_count = ?,
                    passage_count = ?,
                    sha256 = ?,
                    error = '',
                    updated_at = ?
                WHERE work_id = ?
                """,
                (fetched_url or work["url"], len(clean), len(chunks), digest, now, work_id),
            )

        if save_copy:
            cat_dir = self.texts_dir / work["category"].lower()
            cat_dir.mkdir(parents=True, exist_ok=True)
            (cat_dir / f"{work_id}.txt").write_text(clean, encoding="utf-8")

        return {
            "work_id": work_id,
            "title": work["title"],
            "author": work["author"],
            "category": work["category"],
            "chars": len(clean),
            "passages": len(chunks),
            "sha256": digest,
        }

    def ingest_local_file(self, work_id: str, file_path: str | Path, *, save_copy: bool = True) -> dict[str, Any]:
        """Import a local `.txt`, `.md`, `.html`, `.epub`, or `.pdf` file into a work slot."""
        p = Path(file_path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Local file not found: {p}")
        suffix = p.suffix.lower()
        raw = p.read_bytes()
        if suffix == ".epub":
            text = extract_text_from_epub_bytes(raw)
        elif suffix == ".pdf":
            text = extract_text_from_pdf_bytes(raw)
        elif suffix in (".html", ".htm", ".xhtml"):
            text, _ = extract_html_text_and_links(raw.decode("utf-8", errors="replace"))
        else:
            text = strip_gutenberg_boilerplate(raw.decode("utf-8", errors="replace"))
        return self.ingest_text(work_id, text, fetched_url=f"file://{p.name}", save_copy=save_copy)

    def _record_error(self, work_id: str, error: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE works SET status = 'failed', error = ?, updated_at = ? WHERE work_id = ?",
                (str(error)[:500], time.time(), work_id),
            )

    def fetch_work(
        self,
        work_id: str,
        *,
        timeout: float = DEFAULT_TIMEOUT_S,
        force: bool = False,
        save_copy: bool = True,
        http_get: Callable[[str, float], tuple[bytes, str, str]] | None = None,
    ) -> dict[str, Any]:
        """Download and index a single canonical work (skips if already downloaded unless `force=True`)."""
        work = self.get_work(work_id)
        if work is None:
            raise KeyError(f"Unknown canonical work_id: {work_id}")
        if not force and work["status"] == "downloaded" and int(work["passage_count"]) > 0:
            return {
                "work_id": work_id,
                "status": "skipped",
                "passages": int(work["passage_count"]),
                "title": work["title"],
            }
        try:
            text, final_url = fetch_work_text(work, timeout=timeout, http_get=http_get)
            info = self.ingest_text(work_id, text, fetched_url=final_url, save_copy=save_copy)
            info["status"] = "downloaded"
            return info
        except Exception as exc:
            self._record_error(work_id, str(exc))
            return {
                "work_id": work_id,
                "status": "failed",
                "title": work["title"],
                "error": str(exc),
            }

    def fetch_batch(
        self,
        *,
        category: str | None = None,
        work_ids: list[str] | None = None,
        limit: int | None = None,
        workers: int = 4,
        delay_s: float = 0.15,
        timeout: float = DEFAULT_TIMEOUT_S,
        force: bool = False,
        retry_failed: bool = True,
        save_copy: bool = True,
        progress_cb: Callable[[dict[str, Any]], None] | None = None,
        http_get: Callable[[str, float], tuple[bytes, str, str]] | None = None,
    ) -> dict[str, Any]:
        """Politely and resumably fetch a category, explicit IDs, or the full 500-work vault."""
        if work_ids:
            targets = [w for wid in work_ids if (w := self.get_work(wid)) is not None]
        else:
            candidates = self.list_works(category=category, limit=1000)
            if force:
                targets = candidates
            else:
                allowed = ("pending", "failed") if retry_failed else ("pending",)
                targets = [w for w in candidates if w["status"] in allowed]
        if limit is not None and limit > 0:
            targets = targets[: int(limit)]

        downloaded = 0
        failed = 0
        skipped = 0
        results: list[dict[str, Any]] = []

        def _worker(w: dict[str, Any]) -> dict[str, Any]:
            if delay_s > 0:
                time.sleep(delay_s)
            return self.fetch_work(
                w["work_id"],
                timeout=timeout,
                force=force,
                save_copy=save_copy,
                http_get=http_get,
            )

        max_workers = max(1, min(int(workers), 8))
        if max_workers == 1 or len(targets) <= 1:
            for w in targets:
                res = _worker(w)
                results.append(res)
                if res["status"] == "downloaded":
                    downloaded += 1
                elif res["status"] == "skipped":
                    skipped += 1
                else:
                    failed += 1
                if progress_cb:
                    progress_cb(res)
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = [pool.submit(_worker, w) for w in targets]
                for fut in as_completed(futs):
                    res = fut.result()
                    results.append(res)
                    if res["status"] == "downloaded":
                        downloaded += 1
                    elif res["status"] == "skipped":
                        skipped += 1
                    else:
                        failed += 1
                    if progress_cb:
                        progress_cb(res)

        return {
            "attempted": len(targets),
            "downloaded": downloaded,
            "skipped": skipped,
            "failed": failed,
            "results": results,
        }

    def search(
        self,
        query: str,
        *,
        category: str | None = None,
        limit: int = 6,
    ) -> list[VaultHit]:
        """Run BM25-ranked SQLite FTS5 search over all downloaded vault passages."""
        fts_q, terms = _build_fts_query(query)
        if not fts_q:
            return []
        params: list[Any] = [fts_q]
        cat_clause = ""
        if category and category.lower() != "all":
            cat_clause = "AND LOWER(f.category) = LOWER(?)"
            params.append(category.strip())
        params.append(max(1, min(int(limit) * 3, 60)))

        sql = f"""
            SELECT
                f.work_id,
                f.category,
                f.title,
                f.author,
                p.chunk_index,
                f.text,
                bm25(passages_fts, 1.0, 2.5, 2.0, 1.0) AS rank_score
            FROM passages_fts AS f
            JOIN passages AS p ON p.id = f.passage_id
            WHERE passages_fts MATCH ?
            {cat_clause}
            ORDER BY rank_score ASC
            LIMIT ?
        """
        with self._connect() as conn:
            try:
                rows = conn.execute(sql, params).fetchall()
            except sqlite3.OperationalError:
                return []

        # Deduplicate to at most 2 passages per work so results cover multiple authors
        hits: list[VaultHit] = []
        per_work: dict[str, int] = {}
        term_set = set(terms)
        for r in rows:
            wid = str(r["work_id"])
            if per_work.get(wid, 0) >= 2:
                continue
            txt_low = str(r["text"]).lower()
            meta_low = f"{r['title']} {r['author']} {r['category']}".lower()
            overlap = sum(1 for t in term_set if t in txt_low or t in meta_low)
            if len(term_set) >= 2 and overlap == 0:
                continue
            per_work[wid] = per_work.get(wid, 0) + 1
            # Convert negative BM25 score into positive relevance score boosted by term overlap
            score = max(0.01, -float(r["rank_score"])) + 0.5 * overlap
            hits.append(
                VaultHit(
                    work_id=wid,
                    category=str(r["category"]),
                    title=str(r["title"]),
                    author=str(r["author"]),
                    chunk_index=int(r["chunk_index"]),
                    text=str(r["text"]),
                    score=round(score, 4),
                )
            )
            if len(hits) >= int(limit):
                break
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits

    def search_catalog(
        self,
        query: str,
        *,
        category: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Search title/author metadata across all 500 works (works 100% offline)."""
        fts_q, _ = _build_fts_query(query)
        if not fts_q:
            return self.list_works(category=category, limit=limit)
        params: list[Any] = [fts_q]
        cat_clause = ""
        if category and category.lower() != "all":
            cat_clause = "AND LOWER(w.category) = LOWER(?)"
            params.append(category.strip())
        params.append(max(1, min(int(limit), 50)))
        sql = f"""
            SELECT w.*
            FROM works_fts AS f
            JOIN works AS w ON w.work_id = f.work_id
            WHERE works_fts MATCH ?
            {cat_clause}
            ORDER BY bm25(works_fts) ASC
            LIMIT ?
        """
        with self._connect() as conn:
            try:
                return [dict(r) for r in conn.execute(sql, params).fetchall()]
            except sqlite3.OperationalError:
                return []

    def format_prompt_grounding(
        self,
        question: str,
        *,
        category: str | None = None,
        max_excerpts: int = 3,
        max_chars_per_excerpt: int = 360,
    ) -> str:
        """Build a concise retrieval grounding block from downloaded vault passages."""
        _, terms = _build_fts_query(question)
        if not terms:
            return ""
        hits = self.search(question, category=category, limit=max_excerpts)
        if not hits:
            return ""
        # Require meaningful lexical grounding so conversational noise never pollutes prompts
        min_overlap = 2 if len(terms) >= 3 else 1
        filtered: list[VaultHit] = []
        for h in hits:
            hay = f"{h.title} {h.author} {h.text}".lower()
            if sum(1 for t in terms if t in hay) >= min_overlap:
                filtered.append(h)
        if not filtered:
            return ""
        lines = ["Relevant excerpts from IKE 500-Work Canon Vault:"]
        for h in filtered[:max_excerpts]:
            snippet = re.sub(r"\s+", " ", h.text).strip()
            if len(snippet) > max_chars_per_excerpt:
                snippet = snippet[: max_chars_per_excerpt - 3].rsplit(" ", 1)[0] + "..."
            lines.append(f'- [{h.work_id} | {h.category}] {h.author} — {h.title}: "{snippet}"')
        return "\n".join(lines)

    def read_work_passages(self, work_id: str, *, offset: int = 0, limit: int = 40) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT text FROM passages WHERE work_id = ? ORDER BY chunk_index LIMIT ? OFFSET ?",
                (work_id.strip(), max(1, int(limit)), max(0, int(offset))),
            ).fetchall()
            return [str(r["text"]) for r in rows]

    def export_packs(
        self,
        out_dir: str | Path | None = None,
        *,
        max_pack_bytes: int = 18 * 1024 * 1024,
        max_chars_per_work: int = 220000,
    ) -> dict[str, Any]:
        """Export downloaded works into per-category gzipped JSONL packs sized safely for Git."""
        target_dir = Path(out_dir) if out_dir is not None else self.packs_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        for old_pack in target_dir.glob("*.jsonl.gz"):
            old_pack.unlink(missing_ok=True)

        written_files: list[dict[str, Any]] = []
        total_works = 0
        total_bytes = 0

        for cat in CANON_CATEGORIES:
            works = self.list_works(category=cat, status="downloaded", limit=1000)
            if not works:
                continue
            slug = cat.lower()
            part = 1
            buf_lines: list[bytes] = []
            approx_gz_bytes = 0

            def flush_part() -> None:
                nonlocal part, buf_lines, approx_gz_bytes, total_bytes
                if not buf_lines:
                    return
                fname = f"{slug}.jsonl.gz" if part == 1 else f"{slug}_part{part}.jsonl.gz"
                fpath = target_dir / fname
                with gzip.open(fpath, "wb", compresslevel=9) as gz:
                    for line in buf_lines:
                        gz.write(line)
                sz = fpath.stat().st_size
                total_bytes += sz
                written_files.append({"file": fname, "category": cat, "works": len(buf_lines), "bytes": sz})
                buf_lines = []
                approx_gz_bytes = 0
                part += 1

            for w in works:
                passages = self.read_work_passages(w["work_id"], offset=0, limit=5000)
                if not passages:
                    continue
                full_text = "\n\n".join(passages)
                if max_chars_per_work > 0 and len(full_text) > max_chars_per_work:
                    full_text = full_text[:max_chars_per_work].rsplit(" ", 1)[0].strip()
                rec = {
                    "id": w["work_id"],
                    "fetched_url": w["fetched_url"] or w["url"],
                    "text": full_text,
                }
                encoded = (json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8")
                # Conservative 0.36 compression estimate to split before crossing max_pack_bytes
                est_add = int(len(encoded) * 0.36)
                if buf_lines and approx_gz_bytes + est_add > max_pack_bytes:
                    flush_part()
                buf_lines.append(encoded)
                approx_gz_bytes += est_add
                total_works += 1

            flush_part()

        return {
            "packs_dir": str(target_dir),
            "works_exported": total_works,
            "total_bytes": total_bytes,
            "files": written_files,
        }

    def hydrate_from_packs(
        self,
        packs_dir: str | Path | None = None,
        *,
        force: bool = False,
        chunk_chars: int = 1100,
    ) -> dict[str, Any]:
        """Bulk-load bundled `*.jsonl.gz` book packs into local SQLite FTS5 offline."""
        src_dir = Path(packs_dir) if packs_dir is not None else self.packs_dir
        if not src_dir.is_dir():
            return {"hydrated": 0, "skipped": 0, "packs_read": 0}
        pack_files = sorted(src_dir.glob("*.jsonl.gz"))
        if not pack_files:
            return {"hydrated": 0, "skipped": 0, "packs_read": 0}

        hydrated = 0
        skipped = 0
        now = time.time()

        with self._lock, self._connect() as conn:
            conn.execute("PRAGMA synchronous=OFF")
            conn.execute("PRAGMA temp_store=MEMORY")
            try:
                work_rows = {
                    r["work_id"]: dict(r)
                    for r in conn.execute("SELECT work_id, category, title, author, url, status, passage_count FROM works").fetchall()
                }
                next_pid = int(conn.execute("SELECT COALESCE(MAX(id), 0) FROM passages").fetchone()[0]) + 1
                for pf in pack_files:
                    with gzip.open(pf, "rt", encoding="utf-8", errors="replace") as gz:
                        for raw_line in gz:
                            raw_line = raw_line.strip()
                            if not raw_line:
                                continue
                            try:
                                rec = json.loads(raw_line)
                            except ValueError:
                                continue
                            wid = str(rec.get("id", "")).strip()
                            text = normalize_prose(str(rec.get("text", "")))
                            w = work_rows.get(wid)
                            if w is None or not text:
                                continue
                            if not force and w["status"] == "downloaded" and int(w["passage_count"]) > 0:
                                skipped += 1
                                continue
                            chunks = chunk_text(text, chunk_chars=chunk_chars)
                            if not chunks:
                                continue
                            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
                            if force or int(w["passage_count"]) > 0:
                                conn.execute("DELETE FROM passages WHERE work_id = ?", (wid,))
                                conn.execute("DELETE FROM passages_fts WHERE work_id = ?", (wid,))
                            p_rows = []
                            f_rows = []
                            cat, title, author = w["category"], w["title"], w["author"]
                            for idx, ch in enumerate(chunks):
                                pid = next_pid
                                next_pid += 1
                                p_rows.append((pid, wid, idx, ch))
                                f_rows.append((pid, wid, cat, title, author, ch))
                            conn.executemany(
                                "INSERT INTO passages (id, work_id, chunk_index, text) VALUES (?, ?, ?, ?)",
                                p_rows,
                            )
                            conn.executemany(
                                "INSERT INTO passages_fts (passage_id, work_id, category, title, author, text) VALUES (?, ?, ?, ?, ?, ?)",
                                f_rows,
                            )
                            conn.execute(
                                """
                                UPDATE works
                                SET status = 'downloaded',
                                    fetched_url = ?,
                                    char_count = ?,
                                    passage_count = ?,
                                    sha256 = ?,
                                    error = '',
                                    updated_at = ?
                                WHERE work_id = ?
                                """,
                                (str(rec.get("fetched_url") or w["url"]), len(text), len(chunks), digest, now, wid),
                            )
                            w["status"] = "downloaded"
                            w["passage_count"] = len(chunks)
                            hydrated += 1
            finally:
                conn.commit()
                conn.execute("PRAGMA synchronous=NORMAL")

        return {"hydrated": hydrated, "skipped": skipped, "packs_read": len(pack_files)}

    def seed_symbolic_brain(self, brain: Any, *, category: str | None = None) -> dict[str, int]:
        """Register canonical work-author and work-category triples in `SymbolicBrain`."""
        works = self.list_works(category=category, limit=1000)
        seeded = 0
        for w in works:
            wid = w["work_id"]
            brain.assert_fact("canon_author", (wid, w["author"]), source="canon_vault")
            brain.assert_fact("canon_category", (wid, w["category"]), source="canon_vault")
            brain.assert_fact("canon_title", (wid, w["title"]), source="canon_vault")
            seeded += 1
        return {"works_seeded": seeded, "facts_added": seeded * 3}

    def export_documents_for_knn(
        self,
        *,
        category: str | None = None,
        max_works: int = 50,
        max_chars_per_work: int = 24000,
    ) -> list[tuple[str, str]]:
        """Collect `(label, text)` tuples from downloaded works for `.iknn` indexing."""
        works = self.list_works(category=category, status="downloaded", limit=max_works)
        docs: list[tuple[str, str]] = []
        for w in works:
            passages = self.read_work_passages(w["work_id"], offset=0, limit=500)
            if not passages:
                continue
            combined = "\n\n".join(passages)[:max_chars_per_work]
            label = f"{w['work_id']} ({w['category']}): {w['author']} - {w['title']}"
            docs.append((label, combined))
        return docs

    def build_knn_datastore(
        self,
        ike_path: str | Path,
        out_store: str | Path,
        *,
        category: str | None = None,
        max_works: int = 50,
        max_entries: int = 50000,
        max_chars_per_work: int = 24000,
        append_existing: bool = True,
    ) -> dict[str, Any]:
        """Forward-pass index downloaded vault texts into a CPU Hopfield/kNN `.iknn` store."""
        docs = self.export_documents_for_knn(
            category=category,
            max_works=max_works,
            max_chars_per_work=max_chars_per_work,
        )
        if not docs:
            raise RuntimeError(
                "No downloaded vault works available to index. Run `python -m ancestor.canon_vault fetch` first."
            )
        from .knn_memory import index_texts_with_ike
        info = index_texts_with_ike(
            ike_path,
            docs,
            out_store,
            max_entries=max_entries,
            append_existing=append_existing,
        )
        info["works_indexed"] = len(docs)
        return info


def handle_vault_command(vault: CanonVault, text: str) -> str | None:
    """Handle interactive `/vault*` commands inside `LiveController`."""
    stripped = (text or "").strip()
    if not stripped.startswith("/vault"):
        return None
    parts = stripped.split()
    cmd = parts[0].lower()

    if cmd == "/vault-stats" or (cmd == "/vault" and len(parts) == 1):
        st = vault.stats()
        lines = [
            f"IKE 500-Work Canon Vault ({st['downloaded_works']}/{st['total_works']} downloaded, "
            f"{st['total_passages']:,} indexed passages, {st['total_chars']:,} chars):",
        ]
        for cat, info in st["by_category"].items():
            lines.append(
                f"  - {cat}: {info['downloaded']}/{info['total']} downloaded "
                f"({info['passages']:,} passages, {info['failed']} failed)"
            )
        lines.append(
            "Commands: /vault <query> | /vault-catalog [category|query] | /vault-fetch <category|work_id|all> [limit]"
        )
        return "\n".join(lines)

    if cmd == "/vault-catalog":
        arg = " ".join(parts[1:]).strip()
        cat_match = next((c for c in CANON_CATEGORIES if c.lower() == arg.lower()), None)
        if cat_match:
            works = vault.list_works(category=cat_match, limit=25)
            header = f"Canon Vault — {cat_match} (showing first {len(works)} of 100):"
        elif arg:
            works = vault.search_catalog(arg, limit=15)
            header = f"Canon Vault catalog matches for '{arg}' ({len(works)}):"
        else:
            works = vault.list_works(limit=20)
            header = f"Canon Vault catalog (showing first {len(works)} of 500):"
        if not works:
            return f"No Canon Vault catalog entries matched '{arg}'."
        lines = [header]
        for w in works:
            badge = "INDEXED" if w["status"] == "downloaded" else w["status"].upper()
            lines.append(f"  [{w['work_id']} | {w['category']} | {badge}] {w['author']} — {w['title']}")
        return "\n".join(lines)

    if cmd == "/vault-fetch":
        if len(parts) < 2:
            return "Usage: /vault-fetch <Economics|Theology|Philosophy|Mathematics|Physics|all|CANON-ID> [limit]"
        target = parts[1].strip()
        limit = int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else 5
        if target.upper().startswith("CANON-"):
            res = vault.fetch_work(target.upper(), force=True)
            if res["status"] == "downloaded":
                return f"Downloaded & indexed {res['work_id']} ({res['title']}): {res['passages']} passages."
            return f"Failed to fetch {res['work_id']}: {res.get('error', 'unknown error')}"
        summary = vault.fetch_batch(category=target, limit=limit, workers=2)
        return (
            f"Vault fetch ({target}, limit={limit}): "
            f"{summary['downloaded']} downloaded, {summary['skipped']} skipped, {summary['failed']} failed."
        )

    if cmd == "/vault-hydrate":
        res = vault.hydrate_from_packs()
        return (
            f"Hydrated Canon Vault from bundled repository packs: "
            f"{res['hydrated']} works indexed, {res['skipped']} already present ({res['packs_read']} pack files)."
        )

    if cmd == "/vault":
        rest = parts[1:]
        category: str | None = None
        if len(rest) >= 2 and rest[0].lower() in ("-c", "--category"):
            category = rest[1]
            rest = rest[2:]
        query = " ".join(rest).strip()
        hits = vault.search(query, category=category, limit=5)
        if hits:
            lines = [f"Canon Vault passage matches for '{query}':"]
            for h in hits:
                snippet = re.sub(r"\s+", " ", h.text).strip()[:320]
                lines.append(f"- [{h.work_id} | {h.category}] {h.author} — {h.title}: \"{snippet}...\"")
            return "\n".join(lines)
        cat_hits = vault.search_catalog(query, category=category, limit=8)
        if cat_hits:
            lines = [
                f"No downloaded full-text passages matched '{query}' yet, but these works are in your 500-Work Catalog "
                "(run `/vault-fetch <ID>` or `python -m ancestor.canon_vault fetch` to download them):"
            ]
            for w in cat_hits:
                lines.append(f"  [{w['work_id']} | {w['category']}] {w['author']} — {w['title']} ({w['url']})")
            return "\n".join(lines)
        return f"No Canon Vault matches found for '{query}'."

    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="IKE 500-Work Categorized Canon Vault CLI")
    parser.add_argument(
        "--db",
        default=str(Path.home() / ".ike" / "canon_vault.db"),
        help="Path to SQLite Canon Vault database (default ~/.ike/canon_vault.db)",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("stats", help="Show vault download & passage statistics by category")

    p_list = sub.add_parser("list", help="List works in the 500-book catalog")
    p_list.add_argument("--category", default="all", help="Filter by category")
    p_list.add_argument("--status", default="all", help="pending|downloaded|failed|all")
    p_list.add_argument("--limit", type=int, default=30)

    p_search = sub.add_parser("search", help="Search indexed passages (or catalog metadata)")
    p_search.add_argument("query", nargs="+", help="Search query")
    p_search.add_argument("--category", default=None)
    p_search.add_argument("--limit", type=int, default=6)

    p_fetch = sub.add_parser("fetch", help="Politely download & index legal free texts into the vault")
    p_fetch.add_argument("--category", default="all", help="all|Economics|Theology|Philosophy|Mathematics|Physics")
    p_fetch.add_argument("--id", dest="work_ids", action="append", default=None, help="Specific CANON-... work ID(s)")
    p_fetch.add_argument("--limit", type=int, default=None, help="Max works to fetch this run")
    p_fetch.add_argument("--workers", type=int, default=4, help="Concurrent polite fetch workers (1-8)")
    p_fetch.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)
    p_fetch.add_argument("--force", action="store_true", help="Re-download works already indexed")

    p_imp = sub.add_parser("import", help="Import a local TXT/MD/HTML/EPUB/PDF file into a work slot")
    p_imp.add_argument("--id", required=True, help="Canonical work ID (e.g. CANON-ECON-001)")
    p_imp.add_argument("--file", required=True, help="Path to local file")

    p_pack = sub.add_parser("pack", help="Export downloaded works into bundled gzipped JSONL packs")
    p_pack.add_argument("--out-dir", default=str(CANON_PACKS_DIR))
    p_pack.add_argument("--max-chars", type=int, default=220000)

    p_hyd = sub.add_parser("hydrate", help="Load bundled repository book packs into local SQLite FTS5 offline")
    p_hyd.add_argument("--packs-dir", default=str(CANON_PACKS_DIR))
    p_hyd.add_argument("--force", action="store_true")

    p_kb = sub.add_parser("seed-kb", help="Seed canonical work/author/category triples into SymbolicBrain")
    p_kb.add_argument("--knowledge-db", default=str(Path.home() / ".ike" / "knowledge_graph.db"))
    p_kb.add_argument("--category", default="all")

    p_knn = sub.add_parser("build-knn", help="Index downloaded vault texts into a .iknn Hopfield/kNN datastore")
    p_knn.add_argument("--ike", required=True, help="Path to sovereign .ike model file")
    p_knn.add_argument("--out", default=str(Path.home() / ".ike" / "knn_memory.iknn"))
    p_knn.add_argument("--category", default="all")
    p_knn.add_argument("--max-works", type=int, default=50)
    p_knn.add_argument("--max-entries", type=int, default=50000)

    args = parser.parse_args(argv)
    vault = CanonVault(args.db, auto_hydrate=(args.cmd in ("stats", "search", "list")))

    if args.cmd == "stats":
        print(json.dumps(vault.stats(), indent=2))
        return 0

    if args.cmd == "list":
        rows = vault.list_works(category=args.category, status=args.status, limit=args.limit)
        for r in rows:
            print(f"[{r['work_id']} | {r['category']:11s} | {r['status']:10s}] {r['author']} — {r['title']}")
        return 0

    if args.cmd == "search":
        q = " ".join(args.query).strip()
        hits = vault.search(q, category=args.category, limit=args.limit)
        if hits:
            for h in hits:
                snippet = re.sub(r"\s+", " ", h.text).strip()[:280]
                print(f"[{h.work_id} | {h.category} | score={h.score}] {h.author} — {h.title}\n  {snippet}\n")
        else:
            print(f"No downloaded passages matched '{q}'. Catalog matches:")
            for w in vault.search_catalog(q, category=args.category, limit=args.limit):
                print(f"  [{w['work_id']} | {w['category']}] {w['author']} — {w['title']} -> {w['url']}")
        return 0

    if args.cmd == "fetch":
        def _cb(r: dict[str, Any]) -> None:
            st = r["status"]
            extra = f"{r.get('passages', 0)} passages" if st == "downloaded" else r.get("error", st)
            print(f"[{st.upper():10s}] {r['work_id']} — {r.get('title', '')}: {extra}", flush=True)

        summary = vault.fetch_batch(
            category=args.category,
            work_ids=args.work_ids,
            limit=args.limit,
            workers=args.workers,
            timeout=args.timeout,
            force=args.force,
            progress_cb=_cb,
        )
        print(
            f"\nDone: {summary['downloaded']} downloaded, "
            f"{summary['skipped']} skipped, {summary['failed']} failed "
            f"(out of {summary['attempted']} attempted)."
        )
        return 0

    if args.cmd == "import":
        info = vault.ingest_local_file(args.id, args.file)
        print(json.dumps(info, indent=2))
        return 0

    if args.cmd == "pack":
        info = vault.export_packs(args.out_dir, max_chars_per_work=args.max_chars)
        print(json.dumps(info, indent=2))
        return 0

    if args.cmd == "hydrate":
        info = vault.hydrate_from_packs(args.packs_dir, force=args.force)
        print(json.dumps(info, indent=2))
        return 0

    if args.cmd == "seed-kb":
        from .neuro_symbolic import SymbolicBrain
        brain = SymbolicBrain(args.knowledge_db)
        info = vault.seed_symbolic_brain(brain, category=args.category)
        print(json.dumps(info, indent=2))
        return 0

    if args.cmd == "build-knn":
        info = vault.build_knn_datastore(
            args.ike,
            args.out,
            category=args.category,
            max_works=args.max_works,
            max_entries=args.max_entries,
        )
        print(json.dumps(info, indent=2))
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
