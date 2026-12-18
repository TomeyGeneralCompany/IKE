"""Retrieve attributable passages from the installed source model."""
import re
import sqlite3
from functools import lru_cache
from .evidence import Record, words
from .arguments import anchors
from .notes import EXCERPTS, reference
from .shelf import PACK, ROOT, features

from . import study_index

AUTHORS = {
    **study_index.NAMES,
    **{name.split()[-1].lower():name for name in EXCERPTS},
    "knox": "John Knox", "calvin": "John Calvin", "hooker": "Richard Hooker",
    "kirby": "W. J. Torrance Kirby", "knight": "Frank Knight", "fetter": "Frank Fetter",
    "wieser": "Friedrich von Wieser", "bawerk": "Eugen von Böhm-Bawerk",
    "laughlin": "J. Laurence Laughlin", "bunyan": "John Bunyan",
}
SKIP = set("milton ludwig carl john richard frank friedrich eugen von böhm bohm torrance laurence compare contrast views view believe think argue arguments teachings teach teaches also between relate relationship differ differences position account own both draw using reason conclusion conclusions support implications follows follow mean means understand author authors discuss elaborate about into under".split())


def authors(q):
    names=[name for token,name in AUTHORS.items() if re.search(r"\b"+re.escape(token)+r"\b",q,re.I)]
    if re.search(r"\b(?:my (?:books?|works?|manuscripts?|writings?|view)|tomey)\b",q,re.I):
        names.insert(0,"OWNER")
    names.extend(dict.fromkeys(re.findall(r"\bWORK-\d+",q.upper())))
    if not names and re.search(r"(?i)\b(?:co[ -]?ordination|economic|economics|price|capital|inflation|asset|monetary|financial|rational expectations|human capital|market|leverage|debt|investment|firm|cost|incentives)\b",q):
        for full in ("Robert Lucas","Lars Peter Hansen","Merton Miller","Gary Becker"):
            if re.search(r"\b"+full.split()[-1]+r"\b",q,re.I):
                names.append(full)
    return list(dict.fromkeys(names)) or study_index.schools(q)


@lru_cache(maxsize=1)
def weights():
    import torch
    return torch.load(ROOT/"router.pt",map_location="cpu",weights_only=True)


def predict(query):
    docs,embed,w,b=weights()
    probs=(w@embed[features(query)].mean(0)+b).softmax(0)
    return dict(zip(docs,probs.tolist()))


def lookup(query,seen="",pack=PACK,router=predict):
    original=_original_lookup(query,seen,pack,router)
    names=authors(query)
    if not names or pack!=PACK:
        return original
    tokens=sorted(words(query)-SKIP-set(AUTHORS)-set(
        "explain meaning write quote quotes passage what which according about tell says said give source from please".split()))
    tokens=[t for t in tokens if t not in {word for name in names for word in name.lower().split()}]
    found=[]
    for name in names:
        prior=next((r for r in original if r.title.startswith(name)
                    or r.key.split(":")[0]==name or (name=="OWNER" and r.key.startswith("WORK-"))),None)
        if not prior and name in EXCERPTS:
            prior=next((r for r in original if r==reference(name,query)),None)
        fresh=study_index.search(name,query,tokens,seen)
        targeted=fresh and (name in EXCERPTS or study_index.selected_books(
            [(fresh.key.split(":")[0],name,fresh.title.split(" — ",1)[-1],"")],query))
        if fresh and (not prior or targeted or len(words(fresh.text)&set(tokens))>len(words(prior.text)&set(tokens))):
            found.append(fresh)
        elif prior:
            found.append(prior)
    return found


def _original_lookup(query,seen="",pack=PACK,router=predict):
    if not pack.is_file():
        return [r for name in authors(query) if name in EXCERPTS
                and (r:=reference(name,query)) and f"[{r.key}]" not in seen]
    names=authors(query)
    tokens=sorted(set(re.findall(r"[a-z]{3,}", " ".join(words(query))))-SKIP-set(AUTHORS)-{"tomey","view","writings","works","work","definition","regarding"})[:16]
    if not tokens:
        return []
    scores=router(query)
    db=sqlite3.connect(pack.as_uri()+"?mode=ro&immutable=1",uri=True)
    try:
        titles={d:(t,url) for d,t,url in db.execute("SELECT id,title,url FROM books")}
        found=[]
        for name in names or [""]:
            if name in EXCERPTS:
                row=reference(name,query)
                if row and f"[{row.key}]" not in seen:
                    found.append(row)
                continue
            pool=[]
            match=" OR ".join('"'+t+'"' for t in tokens)
            ids=[d for d,(t,url) in titles.items() if not name or t.startswith(name+" —") or d==name or (name=="OWNER" and d.startswith("WORK-"))]
            sql="""SELECT doc,ref,body,rank FROM passages WHERE passages MATCH ?
                   AND doc IN ("""+",".join("?" for d in ids)+") ORDER BY rank LIMIT 100"
            if not ids:
                continue
            phrases=[needle for doc in ids for needle in anchors(doc,query)] if name else []
            priority=" OR ".join('"'+p+'"' for p in phrases)
            rows=list(db.execute(sql,[priority,*ids])) if priority else []
            rows.extend(db.execute(sql,[match,*ids]))
            for doc,ref,body,rank in rows:
                if f"[{ref}]" in seen or len(body)<45:
                    continue
                lines=re.split(r"(?<=[.!?])\s+",body)
                def hits(line):
                    return len(set(tokens)&words(line))
                def relevance(line):
                    pinned=any(p.casefold() in line.casefold() for p in anchors(doc,query)) if name else False
                    definition=any(re.search(r"\b"+t+r" (is|means|consists|requires|depends|rests|refers|implies)\b",line,re.I) for t in tokens)
                    return hits(line)+2*pinned+.35*definition+.1*(len(line)>55)
                best=max(lines,key=relevance)
                if hits(best)<max(1,(len(tokens)+2)//3):
                    continue
                title,url=titles[doc]
                if url:
                    title+=" · "+url
                score=.2*min(len(best)/150,1)+relevance(best)+.45*scores.get(doc,0)+.2*doc.startswith("WORK-")+.1*min(1,-rank)
                pool.append((score,Record(ref,title,best if len(best)<=650 else best[:645].rsplit(" ",1)[0]+"…")))
            if pool:
                found.append(max(pool,key=lambda item:item[0])[1])
        return found
    finally:
        db.close()


def support(rows,question):
    parts=[]
    for row in rows:
        lines=re.split(r"(?<=[.!?])\s+",row.text)
        selected=max(lines,key=lambda s:len(words(s)&words(question)))
        if len(selected)>475:
            selected=selected[:470].rsplit(" ",1)[0]+"…"
        parts.append(Record(row.key,row.title,selected).render())
    return "\n\n".join(parts)
