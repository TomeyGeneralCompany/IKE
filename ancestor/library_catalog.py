"""Categorized read-only library catalog and full-text reader for IKE.

Pure Python stdlib (no torch dependency). Exposes owner-authorized primary
works (always ranked first as the primary citation tier) and secondary
reference shelf sources organized by Non-Fiction classification so users can
inspect and verify cited text directly without exposing internal axioms or
constitution rules.
"""
from __future__ import annotations

from pathlib import Path
import sqlite3
from typing import Any

from .public_library import PUBLISHED_SOURCES
from .shelf import BOOKS, KIRBY, PACK

ROOT = Path(__file__).resolve().parent.parent
PUBLISHED_DIR = ROOT / "published_library"

# Hierarchical classification for the 11 bundled owner primary works.
PRIMARY_TAXONOMY: dict[str, tuple[str, str]] = {
    "WORK-001": ("Non-Fiction", "Theology"),
    "WORK-002": ("Non-Fiction", "Theology"),
    "WORK-003": ("Non-Fiction", "Philosophy & Metaphysics"),
    "WORK-004": ("Non-Fiction", "Theology"),
    "WORK-005": ("Non-Fiction", "Cybernetics & Engineering"),
    "WORK-006": ("Non-Fiction", "Cybernetics & Engineering"),
    "WORK-007": ("Non-Fiction", "Philosophy & Metaphysics"),
    "WORK-008": ("Non-Fiction", "Theology"),
    "WORK-009": ("Non-Fiction", "Cybernetics & Engineering"),
    "WORK-010": ("Non-Fiction", "Physics"),
    "WORK-011": ("Non-Fiction", "Theology"),
}


def _classify_secondary(title: str) -> tuple[str, str]:
    low = title.casefold()
    if any(k in low for k in ("economics", "economic", "capital", "profit", "interest", "value", "bimetallism")):
        return ("Non-Fiction", "Economics")
    if any(k in low for k in ("hooker", "natural law", "neoplatonic", "creation and government", "ecclesiastical polity")):
        return ("Non-Fiction", "Philosophy & Law")
    return ("Non-Fiction", "Theology & History")


def canon_vault_summary() -> dict[str, Any]:
    """Summarize the bundled 500-work categorized Canon Vault catalog."""
    from .canon_vault import CANON_CATEGORIES, load_canon_catalog
    works = load_canon_catalog()
    counts = {cat: 0 for cat in CANON_CATEGORIES}
    for w in works:
        cat = w.get("category", "General")
        counts[cat] = counts.get(cat, 0) + 1
    return {
        "total_works": len(works),
        "categories": list(CANON_CATEGORIES),
        "counts": counts,
    }


def list_catalog(*, include_canon: bool = False) -> dict[str, Any]:
    """Return categorized primary works (inalienable first tier), secondary shelf, and optional 500-work canon."""
    items: list[dict[str, Any]] = []
    for work_id, title, filenames, _shas in PUBLISHED_SOURCES:
        files = list(filenames) if isinstance(filenames, (tuple, list)) else [str(filenames)]
        available = all((PUBLISHED_DIR / name).is_file() for name in files)
        broad, category = PRIMARY_TAXONOMY.get(work_id, ("Non-Fiction", "General"))
        items.append({
            "id": work_id,
            "title": title,
            "tier": "primary",
            "priority": 1,
            "broad_class": broad,
            "category": category,
            "filename": ", ".join(files),
            "available": available,
        })

    pack_exists = PACK.is_file()
    for key, title in BOOKS.items():
        broad, category = _classify_secondary(title)
        items.append({
            "id": f"SHELF-{key}",
            "title": title,
            "tier": "secondary",
            "priority": 2,
            "broad_class": broad,
            "category": category,
            "filename": f"sources.db ({key})",
            "available": pack_exists,
        })
    for key, title in KIRBY.items():
        broad, category = _classify_secondary(title)
        items.append({
            "id": f"KIRBY-{key}",
            "title": f"W. J. Torrance Kirby - {title}",
            "tier": "secondary",
            "priority": 2,
            "broad_class": broad,
            "category": category,
            "filename": f"sources.db ({key})",
            "available": pack_exists,
        })

    canon_summary = canon_vault_summary()
    if include_canon:
        from .canon_vault import load_canon_catalog
        for w in load_canon_catalog():
            items.append({
                "id": w["id"],
                "title": f"{w['author']} — {w['title']}",
                "tier": "canon_vault",
                "priority": 3,
                "broad_class": "Non-Fiction",
                "category": w["category"],
                "filename": w["url"],
                "available": True,
            })
    categories = sorted({item["category"] for item in items})
    return {
        "primary_count": sum(1 for i in items if i["tier"] == "primary"),
        "secondary_count": sum(1 for i in items if i["tier"] == "secondary"),
        "canon_vault_count": canon_summary["total_works"],
        "canon_vault_categories": canon_summary["counts"],
        "categories": categories,
        "items": items,
    }


def _read_primary_blocks(work_id: str) -> tuple[str, list[str]]:
    for entry in PUBLISHED_SOURCES:
        if entry[0] == work_id:
            title = entry[1]
            files = entry[2] if isinstance(entry[2], (tuple, list)) else (str(entry[2]),)
            parts: list[str] = []
            for fname in files:
                p = PUBLISHED_DIR / fname
                if p.is_file():
                    parts.append(p.read_text(encoding="utf-8", errors="replace"))
            raw = "\n\n".join(parts)
            blocks = [b.strip() for b in raw.split("\n\n") if b.strip()]
            return title, blocks
    return "", []


def _read_secondary_blocks(raw_id: str) -> tuple[str, list[str]]:
    if not PACK.is_file():
        return "", []
    title = ""
    key = raw_id.removeprefix("SHELF-").removeprefix("KIRBY-")
    if key in KIRBY:
        title = f"W. J. Torrance Kirby - {KIRBY[key]}"
    elif key.isdigit() and int(key) in BOOKS:
        title = BOOKS[int(key)]
    elif key in BOOKS:
        title = BOOKS[key]
    if not title:
        return "", []
    try:
        conn = sqlite3.connect(f"file:{PACK}?mode=ro", uri=True)
        try:
            cur = conn.execute(
                "SELECT text FROM passages WHERE title LIKE ? ORDER BY rowid",
                (f"%{title.split(' - ')[-1].split(' — ')[-1][:40]}%",),
            )
            blocks = [row[0].strip() for row in cur.fetchall() if row and row[0] and row[0].strip()]
        finally:
            conn.close()
    except sqlite3.Error:
        return title, []
    return title, blocks


def read_work(work_id: str, query: str = "", offset: int = 0, limit: int = 80) -> dict[str, Any] | None:
    """Read paginated paragraphs from a primary or secondary library work."""
    clean_id = work_id.strip()
    offset = max(0, int(offset))
    limit = max(1, min(200, int(limit)))

    if clean_id.startswith("WORK-"):
        title, blocks = _read_primary_blocks(clean_id)
        if not title:
            return None
        broad, category = PRIMARY_TAXONOMY.get(clean_id, ("Non-Fiction", "General"))
        tier = "primary"
    elif clean_id.startswith(("SHELF-", "KIRBY-")):
        title, blocks = _read_secondary_blocks(clean_id)
        if not title:
            return None
        broad, category = _classify_secondary(title)
        tier = "secondary"
    elif clean_id.startswith("CANON-"):
        from .canon_vault import CanonVault, load_canon_catalog
        entry = next((w for w in load_canon_catalog() if w["id"] == clean_id), None)
        if entry is None:
            return None
        title = f"{entry['author']} — {entry['title']}"
        broad, category = "Non-Fiction", entry["category"]
        tier = "canon_vault"
        vault_db = Path.home() / ".ike" / "canon_vault.db"
        blocks = CanonVault(vault_db).read_work_passages(clean_id, offset=0, limit=500) if vault_db.is_file() else []
        if not blocks:
            blocks = [
                f"{title} ({category}) is cataloged in the 500-Work Canon Vault at {entry['url']}. "
                f"Run `python -m ancestor.canon_vault fetch --id {clean_id}` to download and index full text."
            ]
    else:
        return None

    q = query.strip().casefold()
    if q:
        blocks = [b for b in blocks if q in b.casefold()]

    total = len(blocks)
    page = blocks[offset : offset + limit]
    return {
        "id": clean_id,
        "title": title,
        "tier": tier,
        "broad_class": broad,
        "category": category,
        "query": query.strip(),
        "offset": offset,
        "limit": limit,
        "total_blocks": total,
        "blocks": page,
    }
