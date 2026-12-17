"""Rebuild a session's reasoning state from user turns. Drafts never become premises."""
from collections import deque
from dataclasses import dataclass, field
import re
from . import evidence as ev

_VERBS = {
    "acquire": "acquire acquires acquired buy buys bought purchase purchases purchased",
    "hire": "hire hires hired employ employs employed",
    "pay": "pay pays paid", "own": "own owns owned",
    "enable": "enable enables enabled", "require": "require requires required",
    "produce": "produce produces produced generate generates generated",
    "cause": "cause causes caused", "support": "support supports supported",
    "prevent": "prevent prevents prevented", "facilitate": "facilitate facilitates facilitated",
    "imply": "imply implies implied", "depend": "depend depends depended",
}
_FORMS = {v:k for k,forms in _VERBS.items() for v in forms.split()}
_VERB = "(?:"+"|".join(_FORMS)+")"
_NOUN = r"[\w'-]+(?: +[\w'-]+){0,7}"
_PASSIVE = re.compile(rf"({_NOUN}?) (?:is|are|was|were) (not )?({_VERB}) by ({_NOUN})", re.I)
_ACTIVE = re.compile(rf"({_NOUN}?) (?:(?:did|does|do) (not )?)?({_VERB}) ({_NOUN})", re.I)
_UNSAFE = re.compile(r"\b(?:not|may|might|could|would|should|can|never|no|only|if|unless|perhaps|or|and|either|neither|possibly|allegedly|said|says|think|believe|whether|who|what|which|why|how|did|do|does|was|were|is|are)\b", re.I)
_ASSERT = re.compile(r"^(premises?|facts?|assume|given|source|correction|dispute|retract)\s*:\s*(.+)$",re.I|re.S)
_BARE = re.compile(r"[A-Z][\w-]* (?:acquired|bought|hired|paid|owns|purchased|was (?:acquired|hired|paid|bought) by) [A-Z][\w-]*[.]?")
_CHECK = re.compile(r"^(?:(?:claim|check|conclusion|verify)\s*:|does it follow that|is it true that)\s*(.+)",re.I)
_PATH = re.compile(r"^(?:how (?:does|do|can) (.+?) (?:lead to|connect to|relate to|result in)|(?:what is the (?:link|connection) between|connect) (.+?) (?:and|to)) (.+)$",re.I)
_STATUS = re.compile(r"(?:show|list|review|what are) (?:the |our )?(?:reasoning state|premises|assumptions|open questions|disputed claims)",re.I)


def node(s):
    return re.sub(r"^(?:the|a|an) ", "", ev.norm(s))


@dataclass(frozen=True)
class Edge:
    actor: str
    verb: str
    obj: str
    negative: bool = False

    def reverse(self):
        return Edge(self.obj,self.verb,self.actor,self.negative)

    def opposite(self):
        return Edge(self.actor,self.verb,self.obj,not self.negative)


def parse(text):
    text = ev.norm(text)
    passive = _PASSIVE.fullmatch(text)
    m = passive or _ACTIVE.fullmatch(text)
    if not m or _UNSAFE.search(m[1]+" "+m[4]):
        return None
    left,right = node(m[1]),node(m[4])
    if passive:
        left,right = right,left
    verb = _FORMS[m[3]]
    if verb=="depend" and right.startswith("on "):
        right = node(right[3:])
    return Edge(left,verb,right,bool(m[2]))


def relation_issue(answer, source):
    """Reject role swaps, unsupported relations and polarity changes in grounded drafts."""
    def edges(s):
        for line in ev.split(s):
            edge = parse(line.rsplit(" — ",1)[-1])
            if edge:
                yield edge
    evidence = set(edges(source))
    for claim in edges(answer):
        if claim.opposite() in evidence:
            return "Check the negation against the cited passage."
        if claim in evidence:
            continue
        if claim.reverse() in evidence:
            return "The actor and recipient are reversed. Restore their roles from the passage."
        if any(e.verb == claim.verb or {e.actor,e.obj} == {claim.actor,claim.obj} for e in evidence):
            return "The passage does not establish that relationship. Use the participants and verb it supports."
    return None


@dataclass
class Result:
    text: str
    mode: str
    rows: tuple = ()

    def render(self):
        if self.mode=="Premise path":
            return self.text
        return self.text + "".join(f"\n“{r.text}” [{r.key}]" for r in self.rows)


@dataclass
class State:
    facts: dict = field(default_factory=dict)
    edges: dict = field(default_factory=dict)
    disputed: dict = field(default_factory=dict)
    pending: dict = field(default_factory=dict)
    conclusions: dict = field(default_factory=dict)
    topic: str = ""
    last_claim: str = ""
    changes: tuple = ()

    def invalidate(self, row):
        for goal, result in list(self.conclusions.items()):
            if row in result.rows:
                self.pending[goal] = None
                del self.conclusions[goal]

    def update(self, kind, text, index):
        parts = ev.split(text)
        if not parts or len(parts)>100 or any(len(s)>300 or s.endswith("?") for s in parts):
            return Result("Please give me short declarative premises.", "Clarification")
        keys = [parse(s) or ev.norm(s) for s in parts]
        if kind in {"dispute", "retract"} and (len(set(keys))!=len(keys) or any(k not in self.facts for k in keys)):
            return Result("Which existing premise do you want to challenge?", "Clarification")
        if kind not in {"dispute","retract","correction"} and any(k in self.disputed for k in keys):
            return Result("That premise is disputed. Use Correction to reinstate it.", "Clarification")
        changes = []
        for n, line in enumerate(parts,1):
            edge = parse(line)
            key = edge or ev.norm(line)
            row = ev.Record(f"T{index}.P{n}", "User premise", line)
            if kind in {"dispute","retract"}:
                old = self.facts.pop(key,None)
                self.disputed[key] = old
                self.edges.pop(edge,None)
                self.invalidate(old)
                changes.append(old)
                continue
            if kind=="correction":
                for k, old in list(self.facts.items()):
                    if (edge and k in (edge.opposite(),edge.reverse()) and edge.actor!=edge.obj) or ev.conflict(old.text,line):
                        self.facts.pop(k)
                        self.edges.pop(k,None)
                        self.disputed[k] = old
                        self.invalidate(old)
                        changes.append(old)
            self.disputed.pop(key,None)
            row = self.facts.setdefault(key,row)
            if edge:
                self.edges[edge]=row
            self.topic = line
            changes.append(row)
        for row in changes:
            e = parse(row.text)
            if e and e.opposite() in self.edges:
                self.invalidate(self.edges[e.opposite()])
        self.changes = tuple(changes)
        if kind=="correction":
            body = "I’ve applied the correction."
            if len(changes)>len(parts):
                body += " The earlier premise is marked as disputed."
        elif kind in {"dispute","retract"}:
            body = "I’ve set that premise aside."
        else:
            body = "I’ll use that as a premise in this conversation." if len(parts)==1 else "I’ll use those premises in this conversation."
        if any(e.opposite() in self.edges for e in self.edges):
            body += " The premises conflict, so that point is unresolved."
        return Result(body,"Session premises",tuple(changes))

    def trace(self, start, end):
        queue = deque([(node(start), ())])
        seen = {node(start)}
        while queue:
            here,path = queue.popleft()
            for e,row in self.edges.items():
                if e.actor!=here or e.negative or e.opposite() in self.edges or e.obj in seen:
                    continue
                if e.verb not in {"enable","produce","cause","support","facilitate","imply"}:
                    continue
                steps = path+(row,)
                if e.obj==node(end):
                    return Result("Here’s the connection in your premises. "+ " ".join(
                        f"{r.text.rstrip('.')} [{r.key}]." for r in steps)
                        + (" This chain alone doesn’t prove a direct causal link." if len(steps)>1 else ""),
                        "Premise path",steps)
                seen.add(e.obj)
                queue.append((e.obj,steps))
        return Result("I’m missing a supported link between those points.", "Open question")

    def prove(self, claim):
        edge = parse(claim)
        if edge:
            yes,no = self.edges.get(edge),self.edges.get(edge.opposite())
            if yes and no:
                return Result("The premises disagree on that point.", "Conflicting premises",(yes,no))
            if yes or no:
                return Result("Yes, given your premise." if yes else "Your premise says the opposite.",
                              "Supported by premises" if yes else "Opposed by premises",(yes or no,))
            if edge.reverse() in self.edges:
                return Result("That reverses the roles. The reverse claim hasn’t been established.",
                              "Open question",(self.edges[edge.reverse()],))
        if len(self.facts)<=100:
            proof = ev.reason(tuple(self.facts.values()),claim)
            if proof:
                mode, body, rows = proof
                return Result(body,mode,rows)
        return Result("That doesn’t follow from the available premises.", "Open question")

    def process(self, text, index):
        q = text.strip().rstrip(".?! ")
        match = _ASSERT.fullmatch(text.strip())
        if match and not ev.supplied(text):
            result = self.update(match[1].lower(),match[2],index)
            if match[1].lower() not in {"correction","dispute","retract"}:
                self.last_claim = ""
            return result
        if _BARE.fullmatch(text) and parse(q):
            return self.update("fact",q,index)
        if q.lower()=="what changed" and self.changes:
            return Result("Here’s the latest premise update.", "Session changes",self.changes)
        if _STATUS.fullmatch(q):
            for goal in [*self.conclusions,*self.pending]:
                self.process(goal, index)
            lines = [f"Current subject — {self.topic or 'none'}"]
            for title, values in [("Premises",self.facts.values()), ("Disputed",self.disputed.values())]:
                lines.append(title+" — "+("; ".join(f"{r.text} [{r.key}]" for r in values) or "none"))
            lines.append("Conclusions — "+(", ".join(self.conclusions) or "none"))
            lines.append("Open questions — "+(", ".join(self.pending) or "none"))
            return Result("\n".join(lines),"Session summary")
        if not (self.facts or self.disputed):
            return None
        if re.fullmatch(r"(?i)(?:why|how so|show your reasoning|show the proof|what changed|does that still follow)",q) and self.last_claim:
            q = self.last_claim
        route = _PATH.fullmatch(q)
        check = _CHECK.fullmatch(q)
        query = re.fullmatch(rf"(?:did|does|do) (.+?) ({_VERB}) (.+)",q,re.I)
        who = re.fullmatch(rf"(?:who|what) ({_VERB}) (.+)",q,re.I)
        if route:
            start = route[1] or route[2]
            if not any(isinstance(e,Edge) and (e.actor==node(start) or e.obj==node(route[3]))
                       for e in (*self.facts,*self.disputed)):
                return None
            result = self.trace(start,route[3])
        elif check:
            result = self.prove(check[1])
        elif query and parse(" ".join(query.groups())):
            claim = " ".join(query.groups())
            if not any(isinstance(e,Edge) and node(query[1]) in (e.actor,e.obj)
                       for e in (*self.edges,*self.disputed)):
                return None
            result = self.prove(claim)
        elif who:
            if who[2].casefold() in {"it","them","that","him","her"}:
                options = list(dict.fromkeys(e.obj for e in self.edges if e.verb==_FORMS[who[1].lower()]))
                if len(options)!=1:
                    return Result("Which do you mean — "+", ".join(options[:5])+"?" if options else "Which subject do you mean?", "Clarification")
                q = q[:-len(who[2])] + options[0]
                return self.process(q,index)
            rows = [(e,r) for e,r in self.edges.items() if e.verb==_FORMS[who[1].lower()] and
                    e.obj==node(who[2]) and not e.negative and e.opposite() not in self.edges]
            if not rows:
                if not any(e.obj==node(who[2]) for e in (*self.edges, *[k for k in self.disputed if isinstance(k,Edge)])):
                    return None
                return Result("The current premises don’t establish an answer.", "Open question")
            def name(edge,row):
                match = re.search(r"(?i)\b"+re.escape(edge.actor)+r"\b",row.text)
                return match[0] if match else edge.actor
            result = Result("From your premises, "+", ".join(name(e,r) for e,r in rows)+".",
                            "Supported by premises",tuple(r for _,r in rows))
        else:
            return None
        self.last_claim = q
        if result.mode in {"Supported by premises","Premise path","Opposed by premises"}:
            self.conclusions[q] = result
            self.pending.pop(q,None)
        else:
            self.pending[q] = None
            self.conclusions.pop(q,None)
        return result


def resolve(text, turns, cancelled):
    """Deterministic replay also restores old saved chats without a new file format."""
    if not (_ASSERT.match(text) or _BARE.fullmatch(text) or _STATUS.fullmatch(text.rstrip("?.! ")) or
            re.match(r"(?i)^(?:claim|check|conclusion|verify|does|do|did|who|what|why|how|is it true|show|connect)\b",text)):
        return None
    if ev.supplied(text):
        return None
    state=State()
    for i,(q,_) in enumerate(turns,1):
        if cancelled():
            return None
        if len(q)>32000:
            continue
        if parsed:=ev.supplied(q):
            state.update("source","; ".join(r.text for r in parsed[0]),i)
        elif _ASSERT.match(q) or state.facts or _BARE.fullmatch(q):
            prior = state.process(q,i)
            if not prior and not re.match(r"(?i)^(thanks|ok|okay|thank you|hi|hey)[.! ]*$",q):
                state.last_claim = ""
    return state.process(text,len(turns)+1)
