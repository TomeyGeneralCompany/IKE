"""Build the offline reading index. Source digests cover the downloaded bytes."""
import concurrent.futures
import hashlib
import html
import json
import os
import time
from pathlib import Path
import re
import sqlite3
import subprocess
import tempfile
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).with_name("books")
PACK = ROOT / "editions.db"


def catalog():
    return json.loads((ROOT.parent/"editions.json").read_text(encoding="utf8"))


def fetch(item, folder):
    path = folder/item["file"]
    if item["kind"]=="letter":
        texts=json.loads((ROOT.parent/"knox_letters.json").read_text(encoding="utf8"))
        path.write_bytes(texts[item["file"]].encode("utf8"))
    if not path.exists():
        for attempt in range(4):
            try:
                req=urllib.request.Request(item["url"],headers={"User-Agent":"IKE-Reading/1.0"})
                with urllib.request.urlopen(req,timeout=120) as stream:
                    raw = stream.read(32000000)
                break
            except OSError:
                if attempt==3: raise
                time.sleep(3+attempt*4)
        if hashlib.sha256(raw).hexdigest() != item["sha256"]:
            raise ValueError(f"Changed download {path.name}")
        path.write_bytes(raw)
    if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError(f"Corrupt source {path.name}")
    return path


def clean(s):
    return " ".join(s.split())


def bible(path):
    # Lou Burnard's TEI transcription. Resolve local includes only.
    fixes = json.loads((ROOT.parent/"esther1611.json").read_text(encoding="utf8"))
    with zipfile.ZipFile(path) as archive:
        def xml(name):
            return ET.fromstring(archive.read(archive.namelist()[0]+name))

        for name in ("dedication","preface"):
            for i,p in enumerate(xml("front/"+name+".xml").iterfind(".//{*}p"),1):
                body=clean("".join(p.itertext()))
                if body:
                    yield "front",f"{name} {i}",body
        books = xml("KJV_1611.xml").findall('.//{*}div[@type="book"]')
        counts = dict(OT=0,NT=0,Apocrypha=0)
        for i,book in enumerate(books):
            part = "OT" if i<39 else "Apocrypha" if i<53 else "NT"
            name = clean(book.findtext("{*}head")).replace("-"," ")
            chapters = [x.get("href") for x in book.findall("{*}include")]
            if name=="Esther" and part=="Apocrypha":
                name="Additions to Esther"
                # Six repeated copies of 10:4-13 in the upstream archive.
                chapters=chapters[:1]+[None]*6
            for n,f in enumerate(chapters,10 if name=="Additions to Esther" else 1):
                if f is None:
                    verses=list(enumerate(fixes[str(n)],1))
                else:
                    verses=[(int(v.get("n")),clean((v.text or "")+"".join(c.tail or "" for c in v)))
                            for v in xml(f).findall("{*}ab") if v.get("n","").isdigit()]
                start = 4 if name=="Additions to Esther" and n==10 else 1
                if not verses or [k for k,v in verses if v]!=list(range(start,start+len(verses))):
                    raise ValueError(f"Bad verse numbering in {name} {n}")
                counts[part]+=len(verses)
                for k,v in verses:
                    yield part,f"{name} {n}:{k}",v
        if len(books)!=80 or counts!=dict(OT=23145,NT=7957,Apocrypha=5705):
            raise ValueError(counts)


def plain(path,kind):
    text=path.read_bytes()
    try:
        text=text.decode("utf-8-sig")
    except UnicodeDecodeError:
        text=text.decode("cp1252")
    if kind=="tcp":
        root=ET.fromstring(text)
        source=root.find("{*}text")
        if source is None or root.find("./{*}teiHeader//{*}language[@ident='eng']") is None:
            raise ValueError("Expected English TCP transcription: "+str(path))
        # Preserve the body, prefaces, appendices and inline spellings. Exclude
        # the catalogue header and mark transcription gaps instead of guessing.
        for node in source.iter():
            tag=node.tag.split("}")[-1]
            if tag=="gap":
                node[:]=[]
                node.text=" […] "
            if tag in {"p","head","item","div","lg","table","trailer"}:
                node.tail="\n\n"+(node.tail or "")
            if tag in {"lb","pb","cell","l"}:
                node.tail=" "+(node.tail or "")
        text="".join(source.itertext())
    if kind=="ocr":
        # Remove the digitizer's standard front sheet, not the author's preface.
        if "Early Journal Content" in text[:600]:
            text=re.sub(r"^.*?support\s*@\s*jstor\.org\s*\.","",text,count=1,flags=re.S|re.I)
        text=re.sub(r"(?<=[a-z])- *\r?\n *(?=[a-z])","",text)
        if len(re.findall(r"(?i)\b(?:the|to|and|of|in)\b",text))<35:
            raise ValueError("Insufficient English prose: "+str(path))
    if kind=="thml":
        text=re.search(r'<ThML.body[^>]*>(.*)</ThML.body>',text,re.S)[1]
        text=re.sub(r'<!--.*?-->|<ThML.head.*?</ThML.head>|<note\b[^>]*>.*?</note>'," ",text,flags=re.S)
        text=re.sub(r'</(?:p|h\d|div\d*)>',"\n\n",text)
        text=html.unescape(re.sub(r'<[^>]+>',"",text))
    if kind=="classics":
        text=text.split("Translated by ",1)[1].split("THE END")[0]
        if "</html>" in text.lower():
            raise ValueError(path)
    if kind=="gutenberg":
        text=re.split(r"(?im)^\*\*\* START OF .*?\*\*\*",text)[1]
        text=re.split(r"(?im)^\*\*\* END OF .*?\*\*\*",text)[0]
    if len(text)<1000:
        raise ValueError(path)
    return text.replace("\r","")


def chunks(text):
    pending=""
    for part in re.split(r"\n\s*\n",text):
        part=clean(part)
        if not part: continue
        pending=(pending+" "+part).strip()
        while len(pending)>1100:
            end=pending.rfind(". ",400,1100)+1 or pending.rfind(" ",0,1100)
            if end<1: end=1100
            yield pending[:end]
            pending=pending[end:].strip()
        if len(pending)>420:
            yield pending
            pending=""
    if pending: yield pending


def pdf(path):
    text=subprocess.check_output(["pdftotext","-enc","UTF-8",str(path),"-"]).decode()
    if len(text)<4000:
        with tempfile.TemporaryDirectory() as d:
            subprocess.run(["pdftoppm","-scale-to","1900","-png",str(path),d+"/p"],check=True)
            text="\n\n".join(subprocess.check_output(["tesseract",str(p),"stdout"],stderr=subprocess.DEVNULL).decode()
                               for p in sorted(Path(d).glob("*.png"),key=lambda f:int(f.stem.split("-")[-1])))
    if len(text)<4000:
        raise ValueError(f"Check PDF extraction for {path.name}")
    return text


def build(folder, dest=PACK, *, extend=False):
    folder.mkdir(parents=True,exist_ok=True)
    dest.parent.mkdir(parents=True,exist_ok=True)
    items=catalog()
    total=len(items)
    tmp=dest.with_suffix(".building")
    tmp.unlink(missing_ok=True)
    if extend and dest.is_file():
        from contextlib import closing
        import shutil
        with closing(sqlite3.connect(dest.resolve().as_uri()+"?mode=ro",uri=True)) as seed:
            old=set(seed.execute("SELECT id,author,title,field,url,digest FROM books"))
        def identity(r):
            return ("ED-"+Path(r["file"]).stem.upper(),r["author"],r["title"],r["field"],r["url"],r["sha256"])
        # A changed or removed source requires a full rebuild, not stale rows.
        if old and old.issubset({identity(r) for r in items}):
            shutil.copyfile(dest,tmp)
            items=[r for r in items if identity(r) not in old]
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        paths=[pool.submit(fetch,r,folder) for r in items]
    failed=[(item["file"],str(job.exception())) for item,job in zip(items,paths) if job.exception()]
    if failed:raise ValueError(failed)
    reuse=tmp.exists()
    db=sqlite3.connect(tmp)
    try:
        if not reuse:
            db.executescript("""CREATE TABLE books(id TEXT PRIMARY KEY,author,title,field,url,digest);
        CREATE TABLE documents(id TEXT PRIMARY KEY REFERENCES books(id),filename TEXT UNIQUE,pdf BLOB NOT NULL);
        CREATE VIRTUAL TABLE passages USING fts5(doc UNINDEXED,ref UNINDEXED,body,tokenize='porter unicode61');
        CREATE TABLE verses(location TEXT PRIMARY KEY COLLATE NOCASE,part,body);""")
        for item,job in zip(items,paths):
            path=job.result()
            key="ED-"+path.stem.upper()
            field=item["field"]
            if item["kind"]=="tei":
                db.executemany("INSERT INTO verses(part,location,body) VALUES(?,?,?)",bible(path))
                pairs=((k,v) for k,v in db.execute("SELECT location,body FROM verses"))
            elif item["kind"]=="hooker":
                pages=pdf(path).split("\f")[3:]
                parts=(re.sub(r"(?m)^Online Library of Liberty:.*|^\[Back to Table of Contents\]|^PLL v.*|^http://oll.*","",t) for t in pages)
                pairs=((str(i),s) for i,s in enumerate(chunks("\n\n".join(parts)),1))
            else:
                body=pdf(path) if item["kind"] in ("pdf","lecture") else plain(path,item["kind"])
                pairs=((str(i),s) for i,s in enumerate(chunks(body),1))
            data=[(key,key+":"+ref,s) for ref,s in pairs]
            if not data:raise ValueError(path)
            db.executemany("INSERT INTO passages VALUES(?,?,?)",data)
            db.execute("INSERT INTO books VALUES(?,?,?,?,?,?)",(key,item["author"],item["title"],field,item["url"],item["sha256"]))
            print(key,len(data),flush=True)
            if item["kind"]=="pdf":
                db.execute("INSERT INTO documents VALUES(?,?,?)",(key,path.name,path.read_bytes()))
        db.execute("INSERT INTO passages(passages) VALUES('optimize')")
        if db.execute("SELECT count(*) FROM books").fetchone()[0]!=total:
            raise ValueError("Library does not match catalogue")
        db.commit()
        print("Indexed",total,db.execute("SELECT count(*) FROM passages").fetchone()[0])
    finally:
        db.close()
    os.replace(tmp,dest)


if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("--cache",type=Path,default=Path.home()/".ike"/"editions")
    ap.add_argument("--extend",action="store_true",help="Reuse unchanged editions from the verified release")
    args=ap.parse_args()
    if args.extend:
        from .install_shelf import install_editions
        install_editions()
    build(args.cache,extend=args.extend)
