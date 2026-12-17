"""Small positive, function-free, range-restricted Datalog with grounded provenance."""
import re
from .discourse import Result
from .evidence import Record

_LITERAL = re.compile(r"([a-z]\w*)\s*\(\s*(\w+(?:\s*,\s*\w+){0,3})\s*\)")


def parse(text):
    m=_LITERAL.fullmatch(text.strip())
    if not m:
        raise ValueError("Use predicates such as parent(ada,bob), with uppercase variables.")
    return m[1], tuple(x.strip() for x in m[2].split(","))


def variables(term):
    return {x for x in term[1] if x[0].isupper()}


def bind(pattern, fact, env):
    updated=env.copy()
    for x,y in zip(pattern[1],fact[1]):
        if x[0].isupper():
            if updated.setdefault(x,y)!=y:
                return None
        elif x!=y:
            return None
    return updated


def show(term):
    return f"{term[0]}({', '.join(term[1])})"


def query(text, cancelled=lambda:False):
    try:
        if len(text)>8192:
            raise ValueError("Use a smaller program.")
        program,sep,goal=text.partition("?-")
        if not sep:
            raise ValueError("End the rules with ?- and a query.")
        target=parse(goal.rstrip(" .?"))
        arities={target[0]:len(target[1])}
        facts,rules={},[]
        source=[]
        for item in re.split(r"[.;\n]+",program):
            if not item.strip():
                continue
            head,_,body=item.partition(":-")
            dest=parse(head)
            inputs=tuple(parse(s) for s in re.split(r"(?<=\))\s*,",body)) if body else ()
            if not variables(dest)<=set().union(*(variables(term) for term in inputs)):
                raise ValueError("Every head variable must occur in a positive body predicate.")
            for term in (dest,*inputs):
                if arities.setdefault(term[0],len(term[1]))!=len(term[1]):
                    raise ValueError("Use a consistent argument count for each predicate.")
            index=len(source)
            source.append(Record(f"P{index+1}","Rule",item.strip()))
            if inputs:
                rules.append((dest,inputs,index))
            else:
                facts.setdefault(dest,(index,))
        budget=50000
        while True:
            if cancelled():
                return Result("Check cancelled.","Unresolved inference")
            previous=len(facts)
            by_name={}
            for term,path in facts.items():
                by_name.setdefault(term[0],[]).append((term,path))
            for dest,inputs,index in rules:
                bindings=[({},())]
                for pattern in inputs:
                    matched=[]
                    for env,used in bindings:
                        for fact,path in by_name.get(pattern[0],()):
                            budget-=1
                            if budget<0 or len(facts)>2000:
                                raise ValueError("Join limit reached. Narrow the program.")
                            update=bind(pattern,fact,env)
                            if update is not None:
                                matched.append((update,tuple(dict.fromkeys(used+path))))
                    bindings=matched
                for env,path in bindings:
                    fact=dest[0],tuple(env.get(v,v) for v in dest[1])
                    facts.setdefault(fact,tuple(dict.fromkeys(path+(index,))))
            if len(facts)==previous:
                break
        hits=[(term,path) for term,path in facts.items()
              if term[0]==target[0] and bind(target,term,{}) is not None]
        if not hits:
            return Result("No derivation under these rules. That leaves the claim open.","Unresolved inference")
        if len(hits)>64:
            raise ValueError("More than 64 results. Bind another argument.")
        used=tuple(source[i] for i in dict.fromkeys(i for _,path in hits for i in path))
        return Result("Derived from the supplied facts and rules.\n"+"\n".join(
            show(term)+" "+" ".join(f"[P{i+1}]" for i in path) for term,path in hits),
            "Supported by premises",used)
    except ValueError as exc:
        return Result(str(exc),"Unresolved inference")
