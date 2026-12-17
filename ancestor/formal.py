"""Controlled English and propositional logic. No eval, SMT text or generated code."""
from __future__ import annotations
from dataclasses import dataclass
from itertools import product
import re
from .evidence import Record, split, supplied, target


class Unsupported(ValueError):
    pass


@dataclass(frozen=True)
class Formula:
    op: str
    args: tuple

    def show(self):
        op, a = self.op, self.args
        if op == "atom":
            return a[0]
        if op == "cmp":
            return " ".join(map(str,a))
        if op == "not":
            return "¬("+a[0].show()+")"
        return "("+a[0].show()+" "+op+" "+a[1].show()+")"

    def evaluate(self, values):
        """Independent Python evaluation of solver witnesses."""
        op, a = self.op, self.args
        if op=="atom":
            return values[a[0]]
        if op=="cmp":
            name, rel, bound = a
            n = values[name]
            return {"=":n==bound,"!=":n!=bound,">":n>bound,"<":n<bound,
                    "<=":n<=bound,">=":n>=bound}[rel]
        left = a[0].evaluate(values)
        if op=="not":
            return not left
        right = a[1].evaluate(values)
        return {"→":not left or right,"↔":left==right,"∧":left and right,"∨":left or right}[op]


def atom(s):
    return Formula("atom",(s,))


def neg(x):
    return x.args[0] if x.op=="not" else Formula("not",(x,))


def binary(op, x, y):
    return Formula(op,(x,y))


_CLASS = re.compile(r"(all|no) ([a-z]+) are ([a-z]+)",re.I)
_MEMBER = re.compile(r"([\w'-]+) is (not )?(?:an? )?([\w'-]+)",re.I)
_CMP = re.compile(r"([a-z][\w ]{0,49}?)\s*(>=|<=|!=|=|<|>|is at least |is at most |is greater than |is less than |is )\s*(-?\d{1,30})",re.I)
_NUM = {"is":"=", "is at least":">=", "is at most":"<=", "is greater than":">", "is less than":"<"}
_WORDS = re.compile(r"[\w'-]+(?: [\w'-]+){0,22}")
_STOP = re.compile(r"\b(some|none|most|sometimes|probably|maybe|may|might|possibly|usually|except|either|neither|nor|every|all|no|unless|only|not|if|then|and|or|never|must|necessarily|perhaps|should|would|could|cannot|can['’]t|doesn['’]t|didn['’]t|isn['’]t|aren['’]t)\b",re.I)


def name(s):
    return s if re.fullmatch("[A-Z]",s) else s.casefold()


def literal(s):
    if m:=_CMP.fullmatch(s):
        if _STOP.search(m[1]):
            raise Unsupported("Use an unambiguous integer name and comparison.")
        op=m[2].strip().lower()
        return Formula("cmp",(name(m[1].strip()),_NUM.get(op,op),int(m[3])))
    if re.fullmatch(r"(?:true|false|and|or|not|if|then)",s,re.I):
        raise Unsupported("Use a named proposition.")
    if m:=re.fullmatch(r"(.+? (?:is|are|was|were|will|can)) not (.+)",s,re.I):
        return neg(literal(m[1]+" "+m[2]))
    if m:=re.fullmatch(r"(.+?) (?:does|do|did) not (.+)",s,re.I):
        return neg(literal(m[1]+" "+m[2]))
    if _STOP.search(s) or not _WORDS.fullmatch(s) or re.match(r"(?i)^(who|what|why|which|where|how|when|is|are|did|does|do)\b",s):
        raise Unsupported("Use one declarative statement per premise and explicit logical connectives.")
    # Only supported active/passive forms are normalized. Other clauses are opaque.
    from .discourse import parse
    edge=parse(s)
    if edge and edge.verb!="require":
        return atom(f"{edge.actor} {edge.verb} {edge.obj}")
    if m:=_MEMBER.fullmatch(s):
        return atom(f"{m[1].lower()} is {m[3].lower()}")
    return atom(name(s))


def compile_text(text, depth=0):
    if depth>24 or len(text)>400:
        raise Unsupported("Use shorter statements or less nesting.")
    s=" ".join(text.strip().rstrip(".").split())
    if not s or "?" in s:
        raise Unsupported("A question is not a premise.")
    s=s.replace("<->","↔").replace("->","→").replace("=>","→").replace("&","∧").replace("|","∨").replace("~","¬")
    depth_now=0
    outer=True
    top=[]
    for i,ch in enumerate(s):
        if ch=="(":
            depth_now+=1
        elif ch==")":
            depth_now-=1
        if depth_now<0:
            raise Unsupported("Unbalanced parentheses.")
        if not depth_now and i<len(s)-1:
            outer=False
        top.append(" " if depth_now else ch)
    if depth_now:
        raise Unsupported("Unbalanced parentheses.")
    sub=lambda t: compile_text(t,depth+1)
    if outer and s.startswith("("):
        return sub(s[1:-1])
    surface="".join(top)
    if re.match(r"(?i)^if ",s):
        cuts=list(re.finditer(r"(?i)\bthen\b",surface))
        if len(cuts)!=1:
            raise Unsupported("Use ‘If … then …’ with one explicit consequent.")
        m=cuts[0]
        return binary("→",sub(s[3:m.start()].rstrip(" ,")),sub(s[m.end():]))
    for pattern,op in [(r"↔|\bif and only if\b|\biff\b","↔"),
                       (r"→|\bonly if\b|\bif\b|\brequires?\b|\bimplies\b|\bis (?:necessary|sufficient) for\b|\bunless\b","→"),
                       (r"∨|\bor\b","∨"),(r"∧|\band\b","∧")]:
        parts=list(re.finditer(pattern,surface,re.I))
        if not parts:
            continue
        if len(parts)>1 and op in ("→","↔"):
            raise Unsupported("Parenthesize nested implications.")
        if op=="∨" and re.search(r"\band\b",surface,re.I) and re.search(r"\bor\b",surface,re.I):
            raise Unsupported("Use parentheses to group mixed ‘and’ and ‘or’.")
        m=parts[0]
        left,right=sub(s[:m.start()]),sub(s[m.end():])
        connective=m[0].lower()
        if connective in ("if","is necessary for"):
            left,right=right,left
        if connective=="unless":
            return binary("∨",left,right)
        return binary(op,left,right)
    if s.startswith("¬"):
        return neg(sub(s[1:]))
    if s.lower().startswith("not "):
        return neg(sub(s[4:]))
    return literal(s)



def checked(text):
    """Check the direction of an English conditional against its surface slots."""
    parsed=compile_text(text)
    raw=" ".join(text.strip().rstrip(".").split())
    # Independent clause segmentation for the high-risk necessary/sufficient reversal.
    patterns=[
        (r"if (.+?),? then (.+)",False), (r"(.+?) only if (.+)",False),
        (r"(.+?) is necessary for (.+)",True), (r"(.+?) is sufficient for (.+)",False),
        (r"(.+?) requires? (.+)",False), (r"(.+?) implies (.+)",False), (r"(.+?) if (.+)",True),
    ]
    if parsed.op=="→" and not any(x in raw for x in ("→","->","=>","(",")")):
        for pattern,reverse in patterns:
            m=re.fullmatch(pattern,raw,re.I)
            if not m:
                continue
            parts=tuple(compile_text(x) for x in m.groups())
            if parsed.args!=(parts[::-1] if reverse else parts):
                raise Unsupported("The two readings disagree about the direction of implication.")
            break
        else:
            raise Unsupported("Please write the conditional as ‘If … then …’.")
    if re.match(r"(?i)^not .+ (?:and|or) ",raw) and "(" not in raw:
        raise Unsupported("Parenthesize the scope of ‘not’.")
    return parsed

def singular(word):
    if word.endswith(("ss","us","is")):
        return word
    return word.removesuffix("s")


def ground(records, goal):
    """Finite unary Datalog rules instantiated over named subjects, with no existential import."""
    names=set()
    for text in [goal]+[r.text for r in records]:
        for m in re.finditer(r"\b([\w'-]+) is (?:not )?(?:an? )?[\w'-]+\b",text,re.I):
            names.add(m[1].lower())
    rows=[]
    for i,r in enumerate(records):
        match=_CLASS.fullmatch(r.text.strip().rstrip("."))
        if match:
            quant,subject,pred=match[1].lower(),match[2].lower(),match[3].lower()
            if not names or not subject.endswith("s"):
                raise Unsupported("Class rules need a named individual and regular plural class nouns.")
            for person in sorted(names):
                before=atom(f"{person} is {singular(subject)}")
                after=atom(f"{person} is {singular(pred)}")
                rows.append((i,binary("→",before,neg(after) if quant=="no" else after)))
        else:
            rows.append((i,checked(r.text)))
        if len(rows)>512:
            raise Unsupported("Too many grounded rules.")
    return rows,checked(goal)


def closure(rows):
    """Least fixed point for ground Horn clauses. Track the support of each derived literal."""
    facts={}
    rules=[]
    def conjunction(f):
        if f.op=="∧":
            yield from conjunction(f.args[0])
            yield from conjunction(f.args[1])
        else:
            yield f
    for i,formula in rows:
        for f in conjunction(formula):
            if f.op=="→":
                rules.append((tuple(conjunction(f.args[0])),f.args[1],i))
            elif f.op=="↔":
                a,b=f.args
                rules.extend([((a,),b,i),((b,),a,i)])
            else:
                facts.setdefault(f,(i,))
    for _ in range(len(rules)+1):
        size=len(facts)
        for inputs,output,i in rules:
            if all(x in facts for x in inputs):
                for f in conjunction(output):
                    if f not in facts:
                        path=[n for x in inputs for n in facts[x]]
                        facts[f]=tuple(dict.fromkeys(path+[i]))
        if size==len(facts):
            break
    return facts


def lower(f,z3,symbols):
    op,a=f.op,f.args
    if op in ("atom","cmp"):
        key=a[0]
        if key not in symbols:
            symbols[key]=(z3.Bool if op=="atom" else z3.Int)("v"+str(len(symbols)))
        v=symbols[key]
        if (op=="atom") != z3.is_bool(v):
            raise Unsupported("Use separate names for truth values and integer quantities.")
        if op=="atom":
            return v
        n=a[2]
        return {"=":v==n,"!=":v!=n,">":v>n,"<":v<n,">=":v>=n,"<=":v<=n}[a[1]]
    args=[lower(x,z3,symbols) for x in a]
    return {"not":z3.Not,"∧":z3.And,"∨":z3.Or,"→":z3.Implies,"↔":lambda x,y:x==y}[op](*args)


def solve(records, goal, cancelled=lambda:False):
    """Check P, then P and not C, then P and C. No proof from inconsistency."""
    from .discourse import Result
    import z3
    try:
        if len(records)>100 or not records:
            raise Unsupported("Use between one and 100 premises.")
        rows,claim=ground(records,goal)
        formulas=[f for _,f in rows]
        symbols={}
        groups=[[] for _ in records]
        for i,f in rows:
            groups[i].append(lower(f,z3,symbols))
        c=lower(claim,z3,symbols)
        solver=z3.Solver()
        solver.set(timeout=1500)
        switches=[z3.Bool("use"+str(i)) for i in range(len(records))]
        for switch,group in zip(switches,groups):
            solver.add(z3.Implies(switch,z3.And(*group)))
        def check(extra):
            if cancelled():
                raise Unsupported("Check cancelled.")
            solver.push()
            solver.add(extra)
            status=solver.check(*switches)
            if status==z3.unknown:
                raise Unsupported("Solver limit reached.")
            if status==z3.unsat:
                core={str(x) for x in solver.unsat_core()}
                result=None,tuple(i for i,s in enumerate(switches) if str(s) in core)
            else:
                model=solver.model()
                values={k:(z3.is_true(model.eval(v,model_completion=True)) if z3.is_bool(v)
                           else model.eval(v,model_completion=True).as_long()) for k,v in symbols.items()}
                if not all(f.evaluate(values) for f in formulas):
                    raise Unsupported("The witness failed independent verification.")
                result=values,()
            solver.pop()
            return result
        base,core=check(True)
        detail=""
        if base is None:
            mode,body="Conflicting premises","The premises are inconsistent. No conclusion accepted."
            indices=core
        else:
            negative,proof=check(z3.Not(c))
            positive,opposition=check(c)
            for values,expected in [(negative,False),(positive,True)]:
                if values is not None and claim.evaluate(values)!=expected:
                    raise Unsupported("The conclusion failed independent evaluation.")
            if negative is None and positive is None:
                raise Unsupported("Both alternatives were rejected. Check the interpretation.")
            if negative is None:
                mode,body="Supported by premises",f"The conclusion follows. {claim.show()}."
                indices=closure(rows).get(claim,proof)
            elif positive is None:
                mode,body="Opposed by premises",f"The premises contradict {claim.show()}."
                indices=closure(rows).get(neg(claim),opposition)
            else:
                mode,body="Unresolved inference","The conclusion does not follow. Both outcomes are possible."
                indices=tuple(range(len(records)))
                detail="\nCounterexample — "+", ".join(f"{k} = {str(v).lower()}" for k,v in negative.items())
        # Independently enumerate small propositional arguments, including inconsistent ones.
        if len(symbols)<=10 and all(z3.is_bool(v) for v in symbols.values()):
            outcomes=set()
            for bits in product((False,True),repeat=len(symbols)):
                values=dict(zip(symbols,bits))
                if all(f.evaluate(values) for f in formulas):
                    outcomes.add(claim.evaluate(values))
            expected={(): "Conflicting premises",(True,):"Supported by premises",
                      (False,):"Opposed by premises",(False,True):"Unresolved inference"}[tuple(sorted(outcomes))]
            if expected!=mode:
                raise Unsupported("The independent truth table disagreed with the solver.")
        # Recheck the reported premise subset before attributing a proof to it.
        if mode!="Unresolved inference":
            verify=z3.Solver()
            verify.set(timeout=1500)
            for i in indices:
                verify.add(*groups[i])
            if mode=="Supported by premises":
                verify.add(z3.Not(c))
            elif mode=="Opposed by premises":
                verify.add(c)
            if verify.check()!=z3.unsat:
                raise Unsupported("The cited premises failed independent replay.")
        used=tuple(records[i] for i in indices)
        if mode=="Supported by premises" and claim.op=="not":
            # Walk a validated chain backwards to explain contraposition.
            link=claim.args[0]
            chain=[]
            for _ in range(len(indices)):
                step=next((f for i,f in rows if i in indices and f.op=="→" and f.args[0]==link),None)
                if not step or step in chain:
                    break
                chain.append(step)
                link=step.args[1]
                if any(i in indices and f==neg(link) for i,f in rows):
                    detail="\n"+" ".join(
                        f"{neg(f.args[1]).show()} rules out {f.args[0].show()} by {f.show()}."
                        for f in reversed(chain))
                    break
        symbol = {"Supported by premises":"⊢", "Opposed by premises":"⊢ ¬",
                  "Conflicting premises":"⊢ ⊥  (claim not evaluated) ", "Unresolved inference":"⊬"}[mode]
        mapping="; ".join(f"[{records[i].key}] {f.show()}" for i,f in rows if i in indices)
        return Result(body+detail+"\nFormal reading — "+(mapping or "no assumptions needed")+" "+symbol+" "+claim.show(),mode,used)
    except (Unsupported,z3.Z3Exception,RecursionError) as e:
        return Result("I couldn’t verify this argument. "+str(e)[:170],"Unresolved inference")


def argument(text, cancelled=lambda:False):
    """Recognize an isolated argument. Leave open-ended passage questions to retrieval."""
    from .discourse import Result
    q=text.strip()
    if q.lower().startswith("/assess "):
        from .assessment import assess
        return assess(q[8:].strip(),cancelled)
    if q.lower().startswith("/datalog "):
        from .datalog import query
        return query(q[9:].strip(),cancelled)
    explicit=bool(re.match(r"(?i)^/prove\b",q))
    q=re.sub(r"(?i)^/prove\b\s*","",q)
    if not re.search(r"(?i)\b(?:if|then)\b",q) and re.search(r"(?i),\s*therefore\b",q):
        q=q.replace(",",";")
    parsed=supplied(q)
    if parsed:
        records,goal=parsed
        if re.search(r"(?i)\bquestion\s*:",q):
            if re.match(r"(?i)^(?:what|why|where|when|which|who|how|describe|explain)\b",goal):
                return None
            goal=target(goal)
    else:
        m=re.fullmatch(r"(.+?)(?:\s*(?:[.;\n]\s*therefore\b[,: ]*|⊢|∴|\b(?:claim|conclusion)\s*:)\s*)(.+)",q,re.I|re.S)
        if not m:
            if explicit:
                return Result("Try /prove A → B; B → C; ¬C; therefore ¬A","Unresolved inference")
            return None
        raw=re.sub(r"^(?:premises?|facts?|given)\s*:\s*","",m[1],flags=re.I)
        if not explicit and re.match(r"(?i)^(?:write|translate|rewrite|quote|summarize|analyze|debug|/)",raw):
            return None
        records=[Record(f"P{i}","Premise",s) for i,s in enumerate(split(raw),1)]
        goal=m[2]
    return solve(records,goal.strip().rstrip("?"),cancelled)
