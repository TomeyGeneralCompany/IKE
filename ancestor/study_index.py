"""Passage lookup and deterministic, source-separated training reads."""
from contextlib import closing
from functools import lru_cache
from pathlib import Path
import re
import sqlite3

from .editions import PACK, PERSONAL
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
NAMES = {"plato":"Plato","aristotle":"Aristotle","church fathers":"Church Fathers",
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


def search(name,query,tokens,seen="",paths=None):
    """Restrict retrieval to the requested author or collection before ranking."""
    scopes=PATRISTIC.get(name.casefold())
    best=None
    for path in paths or (PACK,PERSONAL):
        if not path.is_file(): continue
        with closing(connect(path)) as db:
            books=db.execute("SELECT id,author,title,field FROM books WHERE author=?",
                             ("Church Fathers" if scopes else name,)).fetchall()
            if scopes:
                books=[row for row in books if any(re.fullmatch("ED-SCHAFF-"+s,row[0]) for s in scopes)]
            if not books: continue
            quoted=[r for r in books if r[2].casefold() in query.casefold()]
            if name=="John Calvin" and not quoted:
                for row in books:
                    book=row[2].removeprefix("Commentary on ").split(" - Volume")[0]
                    if row[2].startswith("Commentary on ") and re.search(r"\b"+re.escape(book)+r"\b",query,re.I):
                        quoted.append(row)
            ids={k:t for k,a,t,f in quoted or books}
            terms=[t for t in tokens if t not in name.lower().split()]
            if name=="King James Bible":
                terms+= [x.replace('v','u') for x in terms if 'v' in x]
            if not terms:continue
            if scopes and any('ANF' in k for k in ids):
                terms.append(name.split()[0].lower())
            match=" OR ".join('"'+t.replace('"','""')+'"' for t in terms)
            sql="SELECT doc,ref,body FROM passages WHERE passages MATCH ? AND doc IN ("+",".join("?"*len(ids))+") ORDER BY rank LIMIT 35"
            for key,ref,body in db.execute(sql,[match,*ids]):
                if f"[{ref}]" in seen:continue
                if scopes and "ANF" in key and name.split()[0].lower() not in body.lower():continue
                lines=re.split(r"(?<=[.!?])\s+",body)
                def score(s):
                    return len(set(terms)&set(re.findall("[a-z]+",s.lower())))
                line=max(lines,key=score)
                if len(line)<35 or not score(line):continue
                points=score(line)+.2*score(body)+.5*score(ids[key])
                if not best or points>best[0]:
                    label="Church Fathers" if scopes else name
                    title=label+" — "+ids[key]
                    if key=="ED-ARCHIVE":
                        loc=ref.split(":",1)[1]
                        part=db.execute("SELECT part FROM verses WHERE location=?",(loc,)).fetchone()[0]
                        title+=f", {part} — {loc}"
                    best=points,Record(ref,title,body if len(body)<=700 else line)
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
            for j in range(min(n,per_book)):
                index=first+(cycle*per_book+j)%n
                ref,text=db.execute("SELECT ref,body FROM passages WHERE rowid=?",(index,)).fetchone()
                title_line=author+" — "+title
                if field=="patristics":
                    title_line="Reformed study. Distinguish the historical testimony from the rule of Scripture. "+title_line
                yield dict(kind="continuation",field=field,source_id=ref,text=title_line+"\n"+text)
