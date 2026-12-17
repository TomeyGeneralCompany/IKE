"""Non-deductive assessments expose limits of the supplied observations."""
import re
from .discourse import Result, State
from .formal import solve, checked, Unsupported
from .evidence import Record, split


def assess(text, cancelled):
    kind,_,body=text.partition(" ")
    kind=kind.lower()
    def ask(message):
        return Result(message,"Clarification")
    if kind=="induction":
        m=re.fullmatch(r"(\d{1,9}) (?:of|out of) (\d{1,9}) (.+)",body,re.I)
        if not m or not 0<int(m[2]) or int(m[1])>int(m[2]):
            return ask("Give a count and sample size, such as 37 of 50 pumps passed.")
        n,total=int(m[1]),int(m[2])
        return Result(f"Your observed rate is {n}/{total} ({100*n/total:.2f}%). "
                      "This describes the sample. A population inference needs a representative sampling method.",
                      "Sample observation",(Record("P1","Observation",body),))
    data,separator,goal=body.partition("?")
    if not separator or not goal.strip():
        return ask("Separate the observations and target with a question mark.")
    rows=tuple(Record(f"P{i}","Observation",s) for i,s in enumerate(split(data),1))
    goal=goal.strip().rstrip("?.")
    if not rows or len(rows)>32:
        return ask("Supply between 1 and 32 observations.")
    if kind=="causal":
        ends=goal.split(" -> ")
        if len(ends)!=2:
            return ask("Specify the direction as cause -> effect.")
        state=State()
        state.update("premises",data,1)
        result=state.trace(*ends)
        if result.mode=="Premise path":
            result.text+=" The links are assumptions. Test alternative causes and the order of events."
        else:
            result.text+=" Correlation by itself does not establish causation."
        return result
    if kind=="abduction":
        try:
            observed=checked(goal)
            if observed.op!="atom":
                return ask("Use a single observation.")
            rules=[(r,checked(r.text)) for r in rows]
            check=solve((*rows,Record("Obs","Observation",goal)),goal,cancelled)
            if check.mode!="Supported by premises":
                return check
            possible=[]
            for row,rule in rules:
                if rule.op!="→" or rule.args[1]!=observed or rule.args[0].op!="atom":
                    continue
                hypothesis=rule.args[0].show()
                trial=(*rows,Record("H","Hypothesis",hypothesis))
                if solve(trial,goal,cancelled).mode=="Supported by premises":
                    possible.append(f"{hypothesis} [{row.key}]")
            if possible:
                return Result("Compatible explanations include "+", ".join(possible)+
                              ". The observation alone cannot distinguish them.","Plausible inference",rows)
            return Result("None of the supplied single-step rules explains this observation.","Open question")
        except Unsupported as exc:
            return ask(str(exc))
    if kind=="analogy":
        props={}
        for row in rows:
            m=re.fullmatch(r"(\w+) (?:is|has) (.+)",row.text.lower().rstrip("."))
            if not m:
                return ask("Use observations such as Alpha has wheels.")
            props.setdefault(m[1],set()).add(row.text.lower().rstrip(".").split(" ",1)[1])
        if len(props)!=2:
            return ask("Compare two named subjects.")
        a,b=props
        shared=props[a]&props[b]
        pair=goal.lower().split(" ",1)
        if len(pair)!=2 or pair[0] not in props:
            return ask("Use a target with one of the two subjects.")
        other=a if pair[0]==b else b
        if pair[1] in props[pair[0]]:
            return Result("That property was supplied directly.","Observation",rows)
        if shared and pair[1] in props[other]:
            return Result("Shared properties — "+", ".join(sorted(shared))+
                          ". Transferring the additional property is a hypothesis, not a deduction.",
                          "Plausible inference",rows)
        return Result("The supplied properties do not establish that analogy.","Open question",rows)
    return ask("Choose induction, abduction, causal or analogy.")
