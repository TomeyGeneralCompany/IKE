"""Passage lookup and deterministic, source-separated training reads."""
from contextlib import closing
from functools import lru_cache
from pathlib import Path
import re
import hashlib
import sqlite3

from .editions import PACK
from .evidence import Record

PATRISTIC = {
    "augustine": ("NPNF10[1-8]",), "chrysostom": ("NPNF109","NPNF11[0-4]"),
    "athanasius": ("NPNF204",), "basil": ("NPNF208",), "ambrose": ("NPNF210",),
    "jerome": ("NPNF206",), "eusebius": ("NPNF201",),
    "irenaeus": ("ANF01",), "ignatius": ("ANF01",),"polycarp": ("ANF01",),
    "justin martyr": ("ANF01",), "tertullian": ("ANF03","ANF04"),
    "origen": ("ANF04","ANF09"), "cyprian": ("ANF05",),
    "gregory of nyssa": ("NPNF205",),"gregory nazianzen": ("NPNF207",),
}
SCHOOLS={"Austrian School":"austrian","Chicago School":"chicago"}
ECONOMISTS={
    "Ludwig von Mises":"austrian","Friedrich Hayek":"austrian","Carl Menger":"austrian",
    "Murray Rothbard":"austrian","Frank Fetter":"austrian","Friedrich von Wieser":"austrian",
    "Eugen von Böhm-Bawerk":"austrian","Milton Friedman":"chicago","George Stigler":"chicago",
    "Frank Knight":"chicago","J. Laurence Laughlin":"chicago","Jacob Viner":"chicago",
    "Gary Becker":"chicago","Eugene Fama":"chicago","Lars Peter Hansen":"chicago",
    "Robert Fogel":"chicago","James Heckman":"chicago","Robert Lucas":"chicago",
    "Thomas Sowell":"chicago","Merton Miller":"chicago",
}
# Avoid treating common first names or places as an economist.
ALIASES={n.split()[-1].lower():n for n in ECONOMISTS}
for key in ("miller","lucas","hansen","becker"):
    full=ALIASES.pop(key)
    ALIASES[full.lower()]=full
NAMES = {**ALIASES,"plato":"Plato","aristotle":"Aristotle","church fathers":"Church Fathers",
         "patristic":"Church Fathers","thirdmill":"Third Millennium Ministries",
         "third millennium":"Third Millennium Ministries","pratt":"Third Millennium Ministries",
         "kjv":"King James Bible","king james bible":"King James Bible",
         **{k:k.title() for k in PATRISTIC}}


def connect(path):
    return sqlite3.connect(Path(path).resolve().as_uri()+"?mode=ro&immutable=1",uri=True)


@lru_cache(maxsize=4)
def canon(path):
    with closing(connect(path)) as db:
        names={r[0].rsplit(" ",1)[0] for r in db.execute("select location from verses where part!='front'")}
    names.add("Psalm")
    return re.compile(r"(?i)\b("+ "|".join(map(re.escape,sorted(names,key=len,reverse=True)))+
                      r")\s+(\d{1,3}):(\d{1,3})(?:\s*[-–]\s*(\d{1,3}))?\b")


def verses(question,pack=PACK):
    if not pack.is_file() or ":" not in question: return []
    rows=[]
    with closing(connect(pack)) as db:
        for match in canon(pack).finditer(question):
            book,ch,a,b=match.groups()
            if book.casefold()=="psalm": book="Psalms"
            a,b=int(a),int(b or a)
            if b<a or b-a>199: return []
            for n in range(a,b+1):
                row=db.execute("SELECT location,part,body FROM verses WHERE location=?",
                               (f"{book} {int(ch)}:{n}",)).fetchone()
                if not row: return []
                location,part,text=row
                rows.append(Record("ED-ARCHIVE:"+location,f"King James Bible (1611), {part} — {location}",text))
    return rows


def schools(query):
    q=query.lower()
    if re.search(r"\b(?:today|current|latest|recent|now|news|yesterday|research|search|look up|web|write|implement|debug|school district|public schools|high schools?)\b",q):
        return []
    if re.search(r"\b(?:austrian|chicago)\b",q) and re.search(
            r"\b(?:econom\w+|schools?|prices?|inflation|capital|money|interest|monetary|markets?|banking|incentives?|value|trade|rent|competition|profit|unemployment|business cycles?)\b",q):
        return [name for name in SCHOOLS if re.search(r"\b"+name.split()[0].lower()+r"\b",q)]
    if re.search(r"\b(?:economic calculation|capital theory|time preference|marginal utility|business cycles?|prices? (?:inform|guide|coordinate|convey|transmit)|price signals?|monetary theory|price ceilings?|rent control|price controls?|monetary policy|quantity theory of money|price theory|inflation and unemployment)\b",q):
        return list(SCHOOLS)
    return []


def selected_books(books,query):
    q=query.casefold()
    def matches(title):
        title=re.sub(r" \(\d{4}\)$","",title.casefold()).split(" (with ")[0]
        return len(title)>=8 and re.search(r"\b"+re.escape(title)+r"\b",q)
    exact=[r for r in books if matches(r[2])]
    if exact:
        return exact
    if "goodman" in q:
        goodman=[r for r in books if r[0].startswith("ED-KNOX-GOODMAN-")]
        if goodman:
            dates=re.findall(r"\b15[0-9]{2}\b",q)
            return [r for r in goodman if any(y in r[2] for y in dates)] or goodman
    if re.search(r"\b(?:letters?|correspondence)\b",q):
        letters=[r for r in books if r[2].startswith("Letters of John Calvin")]
        if letters:return letters
    if re.search(r"\bsermons?\b",q):
        sermons=[r for r in books if "sermon" in r[2].casefold()]
        specific=[r for r in sermons if set(re.findall(r"[a-z]{4,}",r[2].lower())) &
                  (set(re.findall(r"[a-z]{4,}",q))-{"sermon","sermons","john","calvin","knox","upon","from","that","with","about"})]
        if sermons:return specific or sermons
    return []


# Ranges in the pinned OCR editions. Keep editorial introductions, external
# postfaces and alphabetical indexes in the archive, outside author attribution.
AUTHOR_RANGES={
    "ED-MISESECONOMICCALCULATIONINTHESOCIALISTCOMMONWEALTH": (27,125),
    "ED-PRINCIPLESOFECONOMICSCARLMENGER": (135,955),
    "ED-DLI.ERNET.242937": (35,3339),
    "ED-A17698": (45,8069),
}


def prose_score(line,terms):
    hits=len(set(terms)&set(re.findall("[a-z]+",line.lower())))
    if not hits or len(line)<35:return -1
    if re.search(r"\b(?:table of contents|bibliography|table of all|general index|subject index|all rights reserved)\b",line,re.I):return -1
    if re.search(r"^(?:[A-Z]{3,}[, .]|\d+ [A-Z]{3,})",line):return -1
    digits=sum(c.isdigit() for c in line)
    if digits>len(line)*.06 or len(re.findall(r"\b\d+\b",line))>6:return -1
    definition=any(re.search(r"\b"+re.escape(t)+r" (?:is|are|means|depends|requires|consists)\b",line,re.I) for t in terms)
    return hits+.45*definition+.25*(80<=len(line)<=420)+.2*line[0].isupper()-.15*bool(digits)


def search(name,query,tokens,seen="",paths=None):
    """Restrict retrieval to the requested author or collection before ranking."""
    scopes=PATRISTIC.get(name.casefold())
    best=None
    for path in paths or (PACK,):
        if not path.is_file(): continue
        with closing(connect(path)) as db:
            if name in SCHOOLS:
                books=db.execute("SELECT id,author,title,field FROM books WHERE field=?",(SCHOOLS[name],)).fetchall()
            else:
                author="Church Fathers" if scopes else name
                books=db.execute("SELECT id,author,title,field FROM books WHERE author=? OR author LIKE ?",
                                 (author,"% "+author)).fetchall()
                if name=="John Knox":
                    books.extend(db.execute("SELECT id,author,title,field FROM books WHERE author LIKE '%John Knox and %'"))
            if scopes:
                books=[row for row in books if any(re.fullmatch("ED-SCHAFF-"+s,row[0]) for s in scopes)]
            if not books: continue
            quoted=selected_books(books,query)
            if name=="John Calvin" and not quoted:
                for row in books:
                    book=row[2].removeprefix("Commentary on ").split(" - Volume")[0]
                    if row[2].startswith("Commentary on ") and re.search(r"\b"+re.escape(book)+r"\b",query,re.I):
                        quoted.append(row)
            ids={k:t for k,a,t,f in quoted or books}
            writers={k:a for k,a,t,f in books}
            terms=[t for t in tokens if t not in name.lower().split() and t.isalpha()]
            if name in SCHOOLS:
                terms=[t for t in terms if t not in {"chicago","austrian","school","schools","economics","economists","economic"}]
                if not terms:terms=["prices","market","exchange"] if name=="Austrian School" else ["prices","competition","cost"]
            if quoted and name in {"John Knox","John Calvin"}:
                terms=[t for t in terms if t not in {"sermons","sermon","letters","letter","correspondence"}]
                if all(k.startswith("ED-KNOX-GOODMAN-") for k in ids):
                    terms=[t for t in terms if t not in {"goodman","christopher"}]
                if all("Sermons on" in t for t in ids.values()):
                    terms=[t for t in terms if not any(t in title.casefold().split() for title in ids.values())]
            if quoted and not terms:
                terms=["god","christ","faith"] if name in ("John Knox","John Calvin") else ["prices","market","cost"]
            if any(r[0].startswith(("ED-A0","ED-A1","ED-A6","ED-B0")) for r in books):
                terms += [x.replace("v","u") for x in terms if "v" in x]
            if quoted and any(t.endswith("y") for t in terms):
                terms += [t[:-1]+"ie" for t in terms if t.endswith("y")]
            if name=="King James Bible":
                terms+= [x.replace('v','u') for x in terms if 'v' in x]
            if not terms:continue
            if scopes and any('ANF' in k for k in ids):
                terms.append(name.split()[0].lower())
            terms=list(dict.fromkeys(terms))[:28]
            match=" OR ".join('"'+t.replace('"','""')+'"' for t in terms)
            sql="SELECT doc,ref,body FROM passages WHERE passages MATCH ? AND doc IN ("+",".join("?"*len(ids))+") ORDER BY rank LIMIT 125"
            for key,ref,body in db.execute(sql,[match,*ids]):
                if f"[{ref}]" in seen:continue
                if key in AUTHOR_RANGES:
                    start,end=AUTHOR_RANGES[key]
                    if not start<=int(ref.rsplit(":",1)[-1])<=end:continue
                if scopes and "ANF" in key and name.split()[0].lower() not in body.lower():continue
                lines=re.split(r"(?<=[.!?])\s+",body)
                def score(s):
                    return len(set(terms)&set(re.findall("[a-z]+",s.lower())))
                line=max(lines,key=lambda x:prose_score(x,terms))
                strength=prose_score(line,terms)
                if strength<0:continue
                points=strength+.2*score(body)+.35*score(ids[key])
                if not best or points>best[0]:
                    label=writers[key]
                    title=label+" — "+ids[key]
                    if key=="ED-ARCHIVE":
                        loc=ref.split(":",1)[1]
                        part=db.execute("SELECT part FROM verses WHERE location=?",(loc,)).fetchone()[0]
                        title+=f", {part} — {loc}"
                    best=points,Record(ref,title,line if key in AUTHOR_RANGES or name in SCHOOLS or name in ECONOMISTS or len(body)>700 else body)
    return best[1] if best else None


def training_samples(pack, cycle, per_book=4):
    """Read a rotating block per book without loading the entire index into RAM."""
    with closing(connect(pack)) as db:
        books={k:(a,t,f) for k,a,t,f in db.execute("SELECT id,author,title,field FROM books")}
        for key,first,last,n in db.execute("SELECT doc,min(rowid),max(rowid),count(*) FROM passages GROUP BY doc"):
            if last-first+1!=n:raise ValueError("Noncontiguous edition")
            author,title,field=books[key]
            if field=="scripture":
                for part in ("OT","NT","Apocrypha"):
                    count=db.execute("SELECT count(*) FROM verses WHERE part=?",(part,)).fetchone()[0]
                    for j in range(min(count,per_book)):
                        ref,text=db.execute("SELECT location,body FROM verses WHERE part=? ORDER BY rowid LIMIT 1 OFFSET ?",
                            (part,(cycle*per_book+j)%count)).fetchone()
                        yield dict(kind="continuation",field=field,source_id=key+":"+ref,text=f"1611 {part} {ref}\n{text}")
                continue
            if key in AUTHOR_RANGES:
                lo,hi=AUTHOR_RANGES[key]
                first+=lo-1
                n=min(n,hi)-lo+1
            # Spread reads through the book instead of repeatedly sampling title pages.
            offset=int.from_bytes(hashlib.sha256(f"{key}/{cycle}".encode()).digest()[:8],"big")%n
            for j in range(min(n,per_book)):
                index=first+(offset+j)%n
                ref,text=db.execute("SELECT ref,body FROM passages WHERE rowid=?",(index,)).fetchone()
                title_line=author+" — "+title
                if field in {"austrian","chicago","reformed"}:
                    from .reformed_economics import LENSES
                    title_line=LENSES[field]+" "+title_line
                if field=="patristics":
                    title_line="Reformed study. Distinguish the historical testimony from the rule of Scripture. "+title_line
                yield dict(kind="continuation",field=field,author=author,source_id=ref,text=title_line+"\n"+text)

def reading_rotation(samples,cycle):
    """Preserve the 13-book budget and cover each group before restarting it."""
    from collections import defaultdict
    groups=defaultdict(list)
    for row in samples:
        if row["field"]=="scripture":
            yield row
            continue
        group=row["field"]
        if group=="reformed":
            if row.get("author")=="John Knox": group="knox"
            elif row.get("author")=="John Calvin": group="calvin"
        if group not in {"austrian","chicago","knox","calvin"}:group="other"
        groups[group].append(row)
    for group,size in (("austrian",2),("chicago",2),("calvin",3),("knox",1),("other",5)):
        pool=groups[group]
        for i in range(min(len(pool),size)):
            yield pool[(cycle*size+i)%len(pool)]
