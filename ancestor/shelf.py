"""Reproducible owner-first reference pack. No chat data is read during training."""
import re, sqlite3, json, hashlib, zlib
from pathlib import Path
from urllib.request import urlopen
from .evidence import Record, words

ROOT = Path(__file__).resolve().parent / "books"
PACK = ROOT / "sources.db"
BOOKS = {
    21938: "John Knox — Works, volume I",
    40886: "John Knox — Works, volume II",
    48250: "John Knox — History of the Reformation in Scotland, Confession and Book of Discipline",
    9660: "John Knox — The First Blast",
    45001: "John Calvin — Institutes of the Christian Religion, volume I",
    64392: "John Calvin — Institutes of the Christian Religion, volume II",
    654: "John Bunyan — Grace Abounding to the Chief of Sinners",
    40077: "Frank Fetter — Principles of Economics",
    12217: "Frank Fetter — Modern Economic Problems",
    "positivetheoryof01bohm": "Eugen von Böhm-Bawerk — The Positive Theory of Capital",
    "riskuncertaintyp01knig": "Frank Knight — Risk, Uncertainty and Profit",
    **{f"worksofjohnknox{i}knox": f"John Knox — Works, volume {i}" for i in range(3,7)},
    "historyofbimeta00laug": "J. Laurence Laughlin — History of Bimetallism in the United States",
    "recentliterature00bhrich": "Eugen von Böhm-Bawerk — Recent Literature on Interest",
    "naturalvalue00wiesiala": "Friedrich von Wieser — Natural Value",
    "hookerbooklaws00churuoft": "Richard Hooker — Of the Laws of Ecclesiastical Polity, Book I",

}
KIRBY = {
    "creation_and_govt": "Creation and Government",
    "hooker_neoplatonic_logic_1998": "The Neoplatonic Logic of Richard Hooker’s Generic Division of Law",
    "hooker_on_natural_law_scj_1999": "Hooker on natural law",
}
MCGILL = "https://www.mcgill.ca/religiousstudies/files/religiousstudies/"


def download(key):
    urls = ([f"https://www.gutenberg.org/cache/epub/{key}/pg{key}.txt",
             f"https://www.gutenberg.org/files/{key}/{key}-0.txt"] if isinstance(key, int)
            else [f"https://archive.org/download/{key}/{key}_djvu.txt"])
    if key in {"worksofjohnknox4knox","worksofjohnknox5knox","worksofjohnknox6knox"}:
        volume=int(key[-5])
        for ia in ["cu319240924630"+{4:"52",5:"60",6:"78"}[volume], f"worksknox0{volume}knox"]:
            urls.insert(0,f"https://archive.org/download/{ia}/{ia}_djvu.txt")
    for url in urls*2:
        try:
            with urlopen(url, timeout=35) as response:
                raw = response.read(16000001)
            text = raw.decode("utf-8-sig")
            if isinstance(key,int):
                text = re.split(r"(?im)^\*\*\* START OF .*?\*\*\*",text)[1]
                text = re.split(r"(?im)^\*\*\* END OF .*?\*\*\*",text)[0]
            if not 50000 < len(text) < 16000000 or "<html" in text[:500].lower():
                raise ValueError("Invalid book length or type")
            return url,text
        except Exception as e:
            print(url,e,flush=True)
    raise ValueError(key)


def blocks(text):
    buf = []
    for p in re.split(r"\n\s*\n",text):
        p = " ".join(p.split())
        if not p:
            continue
        for sentence in re.split(r"(?<=[.!?]) +",p):
            if buf and len(" ".join(buf))+len(sentence)>900:
                yield " ".join(buf)
                buf=[]
            buf.append(sentence)
        if len(" ".join(buf))>=230:
            yield " ".join(buf)
            buf=[]
    if buf:
        yield " ".join(buf)


def features(text):
    return [zlib.crc32(w.encode()) % 65536 for w in sorted(words(text))] or [0]


def train(db):
    import torch
    from torch import nn
    torch.manual_seed(31)
    torch.set_num_threads(2)
    docs=[r[0] for r in db.execute("select id from books order by id")]
    data=[(features(p),docs.index(d)) for d,p in db.execute("select doc,body from passages")]
    net=nn.EmbeddingBag(65536,32,mode="mean")
    head=nn.Linear(32,len(docs))
    opt=torch.optim.AdamW([*net.parameters(),*head.parameters()],lr=.018)
    for epoch in range(6):
        order=torch.randperm(len(data)).tolist()
        correct=0
        for i in range(0,len(order),128):
            ids,offsets,targets=[],[],[]
            for j in order[i:i+128]:
                x,y=data[j]
                offsets.append(len(ids))
                ids.extend(x)
                targets.append(y)
            pred=head(net(torch.tensor(ids),torch.tensor(offsets)))
            target=torch.tensor(targets)
            loss=nn.functional.cross_entropy(pred,target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            correct+=int((pred.argmax(1)==target).sum())
        print("training epoch",epoch+1,"examples",len(order),"training accuracy",correct/len(order),flush=True)
    torch.save((docs,net.weight.detach(),head.weight.detach(),head.bias.detach()),ROOT/"router.pt")


def build():
    from .public_library import import_published_library
    from .corpus import Corpus
    from .manuscripts import commerce_rows
    from .reformed_economics import studies, paragraphs
    from .public_library import PUBLISHED_SOURCES
    from tempfile import TemporaryDirectory
    from concurrent.futures import ThreadPoolExecutor
    PACK.unlink(missing_ok=True)
    db=sqlite3.connect(PACK)
    db.executescript("""CREATE TABLE books(id TEXT PRIMARY KEY,title TEXT,url TEXT,digest TEXT);
    CREATE VIRTUAL TABLE passages USING fts5(doc UNINDEXED,ref UNINDEXED,body,tokenize='porter unicode61');""")
    def add(key,title,url,pairs):
        digest=hashlib.sha256()
        n=0
        for ref,p in pairs:
            digest.update((p+"\n").encode())
            db.execute("INSERT INTO passages VALUES(?,?,?)",(key,ref,p))
            n+=1
        assert n
        db.execute("INSERT INTO books VALUES(?,?,?,?)",(key,title,url,digest.hexdigest()))
        print(key,title,n,digest.hexdigest(),flush=True)
    with TemporaryDirectory() as home:
        import_published_library("published_library",home)
        c=Corpus(home)
        for key,title in c.db.execute("select id,title from documents order by id").fetchall():
            add(key,title,"",c.db.execute("select id,exact_text from records where document_id=? and kind='paragraph' order by id",(key,)))
        c.db.close()
        add("WORK-012","On the Communal Nature of Commerce","",((r.key,r.text) for r in commerce_rows()))
    study_count=0
    for key,title,field,body in studies():
        add(key,title,"",((f"{key}:P{n}",text) for n,text in paragraphs(body)))
        study_count+=1
    with ThreadPoolExecutor(4) as pool:
        tasks={key:pool.submit(download,key) for key in BOOKS}
        for key,t in tasks.items():
            try:
                url,body=t.result()
            except ValueError:
                print("MISSING",key)
                continue
            name="REF-"+str(key)
            add(name,BOOKS[key],url,((f"{name}:§{i}",p) for i,p in enumerate(blocks(body),1)))
    excerpts = [
        "On the basis of these two standpoints Hooker distinguishes a first and a second Eternal Law.",
        "Thus he proceeds to identify the Eternal Law with God himself whose very being is a law to his own divine operation.",
        "Hooker’s appeal to the authority of natural law is consistent with similar appeals made by such magisterial reformers as Luther, Melanchthon, Calvin, and Bullinger."
    ]
    for i,(slug,title) in enumerate(KIRBY.items()):
        name=f"REF-Kirby{i+1}"
        add(name,"W. J. Torrance Kirby — "+title+" (excerpt)",MCGILL+slug+".pdf",[(name+":excerpt",excerpts[i])])
    count=db.execute("select count(*) from books").fetchone()[0]
    print("Total sources",count)
    assert count==len(PUBLISHED_SOURCES)+1+study_count+len(BOOKS)+len(KIRBY), "Incomplete research collection"
    db.commit()
    train(db)
    db.close()


if __name__=="__main__":
    build()
