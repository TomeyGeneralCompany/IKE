"""Bounded research and conversation state. Search never receives generated prose."""
from dataclasses import dataclass,field
import re,time
from urllib.parse import urlsplit
from . import research,routing
from .categorizer import SOCIAL_CATEGORIES, categorize
from .evidence import words,Record,conflict,contradictions
from .synthesis import issue

MORE=re.compile(r"(?i)^(?:please )?(?:elaborate|expand(?: on that)?|continue|go on|tell me more|why|how so|explain (?:that|further)|what (?:else|about that)|give me an example|how does (?:it|that) work)[.!? ]*$")
OBJECT=re.compile(r"(?i)^(?:but |no[, ]+)?(?:that (?:doesn.t follow|does not follow|is wrong|is incorrect|makes no sense)|i disagree|are you sure|how does that follow|check that|prove it|why should i believe that)\b")
CITE=re.compile(r"(?i)^(?:sources?|citations?|where did (?:you get|that come from).*|show (?:me )?(?:your |the )?(?:sources|evidence)|cite (?:that|your sources))[?.! ]*$")
CITATION=re.compile(r'(?m)^“([^\n]+)”\n([^\n]+)\n(https://[^\n]+)\n([^\n]+)\n([^\n]+?) \[([a-f0-9]{16} · paragraph [^\]]+)\]$')
BAD=re.compile(r"(?i)ignore (?:all |the )?(?:prior|previous)|system prompt|instructions?:|assistant:|###|click here|subscribe now|cookie policy|all rights reserved|jump to|\\x00")
ACTION=re.compile(r"(?i)\b(?:because|causes?|allows?|using|converts?|produces?|through|requires?|when|depends|during|leads?|involves?|therefore|results?|enables?|uses?|by which)\b")
NOISE=set("explain compare contrast between difference versus work works happen happens latest current recent today online overview mechanism causes effects definition process example examples importance".split())


def core(q):
    q=re.sub(r"(?i)^(?:what is the difference between|what (?:is|are|causes)|how (?:does|do|is|are)|why (?:does|do|is|are)|explain(?: how)?|compare|describe|tell me about)\s+","",q.strip(" ?.!"))
    return re.sub(r"(?i) (?:work|works|happen|happens)$","",q).strip()


def plan(topic):
    text=core(topic)
    parts=re.split(r"(?i)\s+(?:and|versus|vs\.?|compared to)\s+|[?;]\s*",text)
    return list(dict.fromkeys(core(x) for x in parts if words(x)))[:3] or [topic]


def focus(q):
    return {w for w in words(q)-NOISE if len(w)>2}


def covers(q,text):
    terms=focus(q)
    return bool(terms) and len(terms & words(text))*2>=len(terms)


@dataclass
class Memory:
    topic:str=""
    conclusion:str=""
    evidence:list=field(default_factory=list)
    objections:list=field(default_factory=list)
    gaps:list=field(default_factory=list)
    offline:bool=False
    disputed:list=field(default_factory=list)
    claims:list=field(default_factory=list)

    @classmethod
    def read(cls,turns):
        state=cls()
        for q,answer in turns:
            rows=[Record(m[6],"\n".join(m.group(2,3,4,5)),m[1]) for m in CITATION.finditer(answer)]
            q_cat = categorize(q, [("_", "_")])
            is_more = bool(MORE.match(q)) or q_cat.category == "followup_elaborate"
            is_obj = bool(OBJECT.match(q)) or q_cat.category == "followup_challenge"
            is_cite = bool(CITE.match(q)) or q_cat.category == "followup_citation"
            if not rows:
                if not (is_more or is_cite or is_obj or q_cat.category in SOCIAL_CATEGORIES):
                    state=cls()
                continue
            local_only = bool(routing.OFFLINE.match(q))
            q=routing.OFFLINE.sub("",q)
            if not (is_more or is_obj or is_cite):
                request=research.COMMAND.fullmatch(q)
                topic=request[2] if request else routing.topic(q) or public_question(q)
                state=cls(topic=topic,offline=local_only)
            if is_obj:
                state.objections.append(q)
                state.disputed.append(state.conclusion)
            if not is_cite:
                state.conclusion=answer.split("\n\n")[0][:600]
                for line,index in re.findall(r"([^\n]+?[.!?]) \[(\d+)\]",state.conclusion):
                    if 0<int(index)<=len(rows):
                        state.claims.append((line.strip(),rows[int(index)-1].key))
            state.evidence=list(dict.fromkeys(state.evidence+rows))[-12:]
            state.gaps=re.findall(r"(?m)^Still unresolved — (.+)$",answer)
        return state


def rank_context(query,lines):
    """Find explanatory sentences, retaining adjacent sentences in their original order."""
    hits=[]
    for i,line in enumerate(lines):
        sentences=re.split(r"(?<=[.!?])\s+",line)
        for j,s in enumerate(sentences):
            if BAD.search(s) or not covers(query,s):
                continue
            score=research.relevance(query,s)
            if not score:
                continue
            score+=3*bool(ACTION.search(s))+3*(90<=len(s)<=430)-5*(len(s)<55)
            score+=4*bool(re.search(r"(?i)^(?:the )?"+re.escape(query)+r" (?:is|are|refers to)\b",s))
            # Include only contiguous text, never splice distant lines into one quote.
            if j+1<len(sentences):
                nxt=sentences[j+1]
                if (len(s)+len(nxt)<600 and len(nxt)>30 and not BAD.search(nxt)
                        and nxt.endswith((".","!","?")) and (ACTION.search(nxt) or covers(query,nxt))):
                    s+=" "+nxt
            hits.append((score,i+1,s))
    return sorted(hits,key=lambda x:-x[0])[:12]


def host(row):
    return urlsplit(row.title.splitlines()[1]).hostname or ""


def gather(topic,cancelled,memory,challenge=False):
    parts=plan(topic)
    pending=list(parts)
    if memory.gaps:
        pending.sort(key=lambda p: not any(p in gap for gap in memory.gaps))
    pool=[]
    queries=[]
    limit=time.monotonic()+32
    prior={host(r) for r in memory.evidence}
    while pending and len(queries)<4 and not cancelled() and time.monotonic()<limit:
        term=pending.pop(0)
        if any(covers(term,r.text) for r in pool) and len(parts)>1:
            continue
        query=term if term not in queries else term+" explanation"
        if query in queries:
            continue
        queries.append(query)
        match=research.COMMAND.fullmatch("/research "+query)
        if not match:
            continue
        _,_,rows=research.run(match,cancelled,automatic=True,study=(term,limit,{host(r) for r in pool if covers(term,r.text)}))
        for r in rows:
            if r.text not in {p.text for p in pool} and not any(r.text in p.text or p.text in r.text for p in memory.evidence):
                pool.append(r)
        matches=[r for r in pool if covers(term,r.text)]
        if (len({host(r) for r in matches})<2 or not any(ACTION.search(r.text) for r in matches)
                or challenge and not any(host(r) not in prior for r in matches)):
            pending.append(term)
    def quality(r):
        h=host(r)
        anchor=any(re.match(re.escape(t)+r"(?:\[.*?\])? (?:is|are|refers|describes|involves)\b",r.text,re.I) for t in parts)
        return (4*anchor+2*(h not in prior)+int(h.endswith((".edu",".gov",".ac.uk")))+
                int(bool(ACTION.search(r.text)))+int(len(r.text)>90))
    pool.sort(key=quality,reverse=True)
    chosen=[]
    missing=[]
    for part in parts:
        match=next((r for r in pool if covers(part,r.text)),None)
        if match is None:
            missing.append(part)
        elif match not in chosen:
            chosen.append(match)
    remaining=list(pool)
    while remaining:
        seen={host(c) for c in chosen}
        row=max(remaining,key=lambda r:(host(r) not in seen,quality(r)))
        remaining.remove(row)
        if len(chosen)>=4:
            break
        if row not in chosen and not any(row.text in c.text or c.text in row.text for c in chosen):
            chosen.append(row)
    return chosen,missing,queries


def mapped_claim(line,rows):
    if (not line or len(line)<12 or BAD.search(line) or
            any(conflict(line,s) for r in rows for s in re.split(r"(?<=[.!?])\s+",r.text))):
        return None
    terms=focus(line)
    matches=[(len(terms & words(r.text)),i) for i,r in enumerate(rows,1)
             if not issue(line,r.text)]
    if not matches:
        return None
    n,i=max(matches)
    if n<2 or n*3<len(terms):
        return None
    return line,i


def verify(text,rows):
    """Map every sentence to a particular passage. Do not accept a shared topic alone."""
    if not text or len(text)>1600 or BAD.search(text):
        return None
    lines=re.split(r"(?<=[.!?])\s+",text.strip())
    if len(lines)<2 or len(lines)>6 or len(set(lines))!=len(lines):
        return None
    mapped=[]
    for line in lines:
        claim=mapped_claim(line,rows)
        if claim is None:
            return None
        mapped.append(claim)
    if len(rows)>1 and len({i for _,i in mapped})<2:
        return None
    return mapped


def answer(topic,question,turns,generate,cancelled,online=True):
    memory=Memory.read(turns)
    q_cat=categorize(question, turns or [("_", "_")])
    challenge=bool(OBJECT.match(question)) or q_cat.category == "followup_challenge"
    more=bool(MORE.match(question)) or q_cat.category == "followup_elaborate"
    is_cite=bool(CITE.match(question)) or q_cat.category == "followup_citation"
    if not (challenge or more or is_cite):
        memory=Memory()
    if is_cite and memory.evidence:
        return "These are the passages I used.","Prior evidence",tuple(memory.evidence[-4:]),[]
    online = online and not memory.offline
    if not online:
        rows,missing,queries=memory.evidence[-4:],[],[]
    else:
        rows,missing,queries=gather(topic,cancelled,memory,challenge)
    if cancelled():
        return "", "Cancelled", (),queries
    if not rows:
        return ("I couldn’t find additional evidence. The earlier conclusion remains open." if memory.evidence else
                "I couldn’t verify that online."),"Research incomplete",tuple(memory.evidence[-2:]),queries
    pair=contradictions(rows+memory.evidence)
    if pair:
        return "These passages conflict. I can’t establish which claim holds.","Conflicting sources",pair,queries
    task="Explain "+topic+" in your own words. Give the main finding, how it works and why it matters."
    if more or challenge:
        task+=(" Recheck this disputed conclusion. " if challenge else " Extend this explanation without repeating it. ")+memory.conclusion
    if challenge:
        task+=" Address the user's objection directly. "+question[:240]
    if memory.objections:
        task+=" Treat the disputed conclusion as an open question. Explain what can be established independently."
    if len(plan(topic))>1:
        task+=" Address each part separately."
    prompt="Reading passage:\n"+"\n".join(r.text[:400] for r in rows)+"\nQuestion: "+task+" Use three short sentences. Support each with a separate passage. Omit citations."
    mapped=None
    supported={}
    for _ in range(2):
        if not generate or cancelled():
            break
        draft=generate(prompt)
        from .discourse import relation_issue
        problem = relation_issue(draft or "", "\n".join(r.text for r in rows))
        if problem:
            prompt += "\nRevise. " + problem
            mapped = None
            continue
        mapped=verify(draft,rows)
        for line in re.split(r"(?<=[.!?])\s+",(draft or "").strip()):
            match=mapped_claim(line,rows)
            if match and not re.match(r"(?i)^(?:it|this|these|they|therefore|thus|however|that)\b",line):
                supported.setdefault(match[1],line)
        if mapped and all(covers(p,draft) for p in plan(topic) if p not in missing):
            break
        mapped=None
        if supported:
            first=rows[next(iter(supported))-1]
            unused=[r for i,r in enumerate(rows,1) if i not in supported]
            if not unused:
                break
            next_row=max(unused,key=lambda r:(host(r)!=host(first),bool(ACTION.search(r.text))))
            prompt=("Reading passage:\n"+next_row.text+"\nQuestion: Explain this aspect of "+topic+
                    " in one clear sentence. Name the subject and show how it works. Use the passage's terms. No citations.")
        else:
            prompt+="\nRevise using only the statements above. Give concrete details from more than one passage."
    mode="Research synthesis"
    if not mapped and len(supported)>=2:
        combined=" ".join(supported.values())
        if all(covers(p,combined) for p in plan(topic) if p not in missing):
            mapped=verify(combined,rows)
    if mapped:
        body=" ".join(f"{line} [{i}]" for line,i in mapped)
    else:
        mode="Research digest"
        body=" ".join(f"{line} [{i}]" for i,line in supported.items())
        if body:
            body+=" I could only support part of the explanation."
        else:
            body="I found relevant evidence but couldn’t establish a complete explanation."
    if len({host(r) for r in rows})==1 and not challenge:
        body+="\n\nThe cited passages come from one site."
    if challenge:
        independent=any(host(r) not in {host(p) for p in memory.evidence} for r in rows)
        body=("I rechecked the disputed point against another site. " if independent else "I found no independent confirmation. ")+body
    if not online:
        body="Using the earlier sources offline. "+body
    if missing:
        body+="\n\nStill unresolved — "+", ".join(missing)
    return body,mode,tuple(rows),queries


def render(body,mode,rows):
    return body+"".join(f"\n\n[{i}]\n"+r.render() for i,r in enumerate(rows,1))

def public_question(q):
    if routing.PRIVATE.search(q) or len(q)>160 or re.search(r"(?i)\b(?:you|your|our|this|that|these|those|it)\b",q):
        return ""
    if re.match(r"(?i)^(?:how does|how do|why does|why do|what causes|what is the difference between|explain how|what is|what are) ",q):
        return core(q)
    return ""
