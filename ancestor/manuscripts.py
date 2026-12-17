"""User-selected local sources, kept separate from the public model and training data."""
from hashlib import sha256
import json
from pathlib import Path
import re
from xml.etree import ElementTree
from zipfile import ZipFile

from .evidence import Record, words


def extract(path):
    if path.stat().st_size > 32_000_000:
        raise ValueError("Choose a manuscript under 32 MB.")
    if path.suffix.lower() == ".docx":
        with ZipFile(path) as doc:
            if doc.getinfo("word/document.xml").file_size > 64000000:
                raise ValueError("Document text too large")
            tree = ElementTree.fromstring(doc.read("word/document.xml"))
        blocks = ["".join(t.text or "" for t in p.iterfind(".//{*}t"))
                  for p in tree.iterfind(".//{*}p")]
    elif path.suffix.lower() in (".txt", ".md"):
        blocks = path.read_text(encoding="utf-8-sig").splitlines()
    else:
        raise ValueError("Select a DOCX, TXT or Markdown manuscript.")
    blocks = [" ".join(b.split()) for b in blocks if b.strip()]
    if not blocks:
        raise ValueError("No paragraphs found.")
    return {"title": path.stem, "blocks": blocks}


def install(home, path):
    doc = extract(path)
    folder = home / "manuscripts"
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / (sha256(path.name.encode()).hexdigest()[:16] + ".json")
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    tmp.replace(dest)
    return len(doc["blocks"])


def commerce_rows():
    book = Path(__file__).parent / "books" / "commerce.txt"
    if book.exists():
        text = book.read_text(encoding="utf-8")
        if sha256(text.encode()).hexdigest() != "868bf14875cbb2f61ba823da9906bbaed1ca736134caff0e3aa636b5eae9c066":
            raise ValueError("Commerce source checksum mismatch")
        for i, block in enumerate(text.split("\n\n"), 1):
            m = re.match(r"^\[(\d+)\]\s*", block)
            if block.strip():
                key = "¶" + m[1] if m else "block-" + str(i)
                yield Record("WORK-012:" + key, "On the Communal Nature of Commerce", block[m.end():] if m else block)



def rows(home):
    from .reformed_economics import study_rows
    yield from commerce_rows()
    yield from study_rows()
    for path in sorted((home / "manuscripts").glob("*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        for i, block in enumerate(doc["blocks"], 1):
            m = re.match(r"^\[(\d+)\]\s*", block)
            number = m[1] if m else str(i)
            body = block[m.end():] if m else block
            for j in range(0, len(body), 2400):
                yield Record(f"LOCAL-{path.stem[:8]}:¶{number}.{i}.{j//2400}", doc["title"], body[j:j+2400])


FIELDS = [
    ("economics economic commerce markets trade monetary", "socialism capitalism mercantilism prices price exchange market production scarcity calculation goods productive capital entrepreneur ownership labour profit"),
    ("theology theological doctrine commentary", "scripture grace salvation prayer god church gospel faith biblical"),
    ("engineering mechanical electromagnetic transmission", "circuit voltage current magnetic frequency signal acoustic antenna"),
    ("management leadership governance", "corporation board manager executive governance administration company"),
]


def roots(text):
    return {re.sub("ists?$", "ism", w) for w in words(text)}


def rank(index, part, candidates):
    """Score subject coverage across the whole paragraph, including inline references."""
    from .dialogue import topic, usable
    focus = roots(part) - set("stupid bad good wrong right important interesting dumb terrible better worse think really just question document related relevant problem problems with explain".split())
    fields = [(set(a.split()), set(b.split())) for a,b in FIELDS if focus & set((a+" "+b).split())]
    question_why = part.lower().startswith(("why", "how"))
    def score(row):
        title, body = roots(row.title), roots(row.text)
        hit = len(focus & body)
        domain = max((min(6, len(body & b)) + 3*bool(title & a) for a,b in fields), default=0)
        causal = bool(re.search(r"\b(?:therefore|because|consequently|hence|thus)\b", row.text, re.I))
        return 5*hit + domain + bool(len(row.text)>110) + (2 if causal and question_why else 0)
    eligible = []
    for r in candidates:
        local = r.key.startswith(("LOCAL-", "WORK-012:"))
        if not usable(r.text) or (local and (len(r.text)<40 or re.search(r"^[^.,]{2,30}, [^.]{1,45}\..{1,180}\b(?:18|19|20)\d\d",r.text))):
            continue
        terms = roots(r.text) if local else topic(r.text)
        if not focus or len(terms & focus)*2 >= len(focus):
            eligible.append(r)
    return sorted(eligible, key=score, reverse=True)
