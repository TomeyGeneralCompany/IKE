"""Approved study library shared by the structural rewrite and cited chat."""
from pathlib import Path
from hashlib import sha256
import json
import re

LIBRARY = Path(__file__).with_name("books")
LENSES = {
    "reformed": "Explain the argument from a Reformed reading of Scripture.",
    "patristics": "Distinguish the father's own statement from a Reformed interpretation of it.",
    "austrian": "Trace the role of exchange, opportunity cost and economic calculation.",
    "chicago": "Identify the incentives, testable prediction and empirical assumptions.",
    "cybernetics": "Identify the feedback signal, delay and possible sources of error.",
    "commerce": "Trace the author's argument about voluntary exchange and coordination.",
    "owner": "Follow the author's argument.",
}
OWNER_FIELDS = {"WORK-001":"reformed", "WORK-002":"reformed", "WORK-004":"reformed",
                "WORK-005":"cybernetics", "WORK-007":"cybernetics", "WORK-008":"patristics",
                "WORK-011":"patristics", "WORK-012":"commerce"}


def studies(folder=None):
    """A manifest entry names a single, digest-pinned English text or translation."""
    folder = Path(folder or LIBRARY)
    manifest = folder / "studies.json"
    if not manifest.exists():
        return
    seen = set()
    for entry in json.loads(manifest.read_text(encoding="utf-8")):
        key = entry["id"]
        field = entry["field"]
        if (not re.fullmatch(r"REF-[A-Z0-9-]+", key) or key in seen or field not in LENSES
                or not entry["author"].strip() or not entry["title"].strip()):
            raise ValueError(f"Invalid study identity or field: {key}")
        seen.add(key)
        body = (folder / (key+".txt")).read_text(encoding="utf-8-sig")
        if not body.strip() or sha256(body.encode()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Invalid study text or SHA-256: {key}")
        title = f"{entry['author']} — {entry['title']}"
        yield key, title, field, body


def paragraphs(body):
    number = 0
    for block in re.split(r"\n\s*\n", body):
        for offset in range(0, len(block), 1200):
            text = block[offset:offset+1200].strip()
            if text:
                number += 1
                yield number, text


def study_rows(folder=None):
    from .evidence import Record
    for key, title, field, body in studies(folder):
        for n,text in paragraphs(body):
            yield Record(f"{key}:P{n}", title, text)


def training_rows(folder=None):
    for key, title, field, body in studies(folder):
        for n,text in paragraphs(body):
            yield dict(kind="continuation", source_id=f"{key}:P{n}", field=field,
                       text=f"{title}\n{text}")
            yield dict(kind="qa", source_id=f"{key}:READ-{n}", field=field,
                       instruction=f"Quote passage {n} from {title} before analysis. {LENSES[field]}",
                       response=text)


def lessons():
    """Original worked exercises kept separate from historical quotations and owner axioms."""
    pairs = {
        "reformed": ("Does faithful stewardship make a man the absolute owner of creation?",
                     "No. A steward exercises real authority over what God entrusted to him. His obligation to answer to God limits how he may exercise it."),
        "patristics": ("How should I test a patristic argument for a doctrine?",
                       "Read the whole passage in context. Identify what the father affirms, then test the inference against Scripture. Agreement on a phrase alone cannot establish agreement on the doctrine."),
        "austrian": ("How can two firms compare competing uses for a ton of steel?",
                     "Each can bid for it. The price gives each firm a money cost to compare with expected receipts. A planner who knows the tonnage still needs a way to compare the value of the uses forgone."),
        "chicago": ("Why might a firm produce a part internally even when a supplier quotes less?",
                    "Add the cost of finding a supplier, negotiating terms and checking performance. Compare that total with the cost of internal production and supervision. The quoted price covers only one side of the decision."),
        "cybernetics": ("What happens if a manager corrects inventory using delayed reports?",
                        "He can order a second shipment while the first is in transit. Count outstanding orders in the feedback signal and check whether the overshoot shrinks."),
        "commerce": ("Does a profitable transaction by itself prove honest dealing?",
                     "No. Profit measures the difference between receipts and costs. To establish honest dealing, examine what each party promised, disclosed and delivered."),
    }
    for field, (question, answer) in pairs.items():
        yield dict(kind="qa", source_id=f"LESSON-{field.upper()}:01", field=field,
                   instruction=question, response=answer)


def shelf_rows(path):
    """Use the same checked reference editions as chat. Exclude duplicate owner works."""
    import sqlite3
    from contextlib import closing
    with closing(sqlite3.connect(Path(path).resolve().as_uri()+"?mode=ro&immutable=1", uri=True)) as db:
        for key,title,digest in db.execute("SELECT id,title,digest FROM books ORDER BY id"):
            if not key.startswith("REF-"):
                continue
            field = ("chicago" if title.startswith(("Frank Knight", "J. Laurence Laughlin"))
                     else "austrian" if title.startswith(("Frank Fetter", "Friedrich von Wieser", "Eugen von"))
                     else "reformed")
            check = sha256()
            rows = []
            for ref,body in db.execute("SELECT ref,body FROM passages WHERE doc=? ORDER BY rowid", (key,)):
                if not ref.startswith(key+":") or not body.strip():
                    raise ValueError(f"Invalid passage in {key}")
                check.update((body+"\n").encode())
                rows.append(dict(kind="continuation", source_id=ref, field=field,
                                 text=title+"\n"+body))
            if not rows or check.hexdigest() != digest:
                raise ValueError(f"Reference digest mismatch for {key}")
            yield from rows
