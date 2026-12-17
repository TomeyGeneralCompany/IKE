"""Resolve short conversational replies against the current conversation only."""
import re
from .evidence import words

MORE = re.compile(r"(?:please )?(?:(?:can|could|would) you )?(?:elaborate(?: on (?:that|this))?|tell me more(?: about that)?|expand(?: on that)?|go on|continue|why|how so|explain(?: that| further| more)?|say more|give me more detail|what do you mean)(?: please)?", re.I)
OBJECTION = re.compile(r"(?:how|why|what).{0,110}\b(?:related|relevant|do with|relate|connection|connect)\b|(?:that|this)(?:'s| is) (?:irrelevant|unrelated|off topic)", re.I)


def followup(question, turns):
    def kind(text):
        q = text.strip().rstrip("!?. ").strip()
        if OBJECTION.fullmatch(q) or (OBJECTION.match(q) and re.search(r"\b(?:that|this|question|prior|previous|asked|you)\b", q, re.I)):
            return "challenge"
        if MORE.fullmatch(q):
            return "more"
    intent = kind(question)
    if not intent:
        return None
    seen = []
    for previous, answer in reversed(turns):
        seen.append(answer)
        if not kind(previous):
            return intent, previous, "\n".join(seen)
    return intent, "", ""


def usable(text):
    return (text.count("(") == text.count(")") and not re.search(
        r"(?:\b(?:pts?|chs?|vol|pp|ed|trans|fig|etc)\.|https?://\S*)$|"
        r"^[\w’' -]{2,45}: (?:[A-Za-z][\w'-]* ){1,10}[A-Z][\w'-]*\.$", text))


def topic(text):
    body = re.sub(r"\([^()]*\)", "", text)
    return {re.sub(r"(?<=\w)(ism|ists?)$", "ism", term) for term in words(body)}


def select(index, query, group, follow):
    """Use contiguous evidence and linked explanatory sentences from the same work."""
    intent, _, seen = follow or ("", "", "")
    lead = group[0]
    doc = lead.key.split(":")[0]
    if lead.key.startswith(("LOCAL-", "WORK-012:")):
        related = [r for r in group if r.key.split(":")[0] == doc and f"[{r.key}]" not in seen]
        if not related:
            return "I don't have another supporting paragraph in that source.", "No further evidence", ()
        return "From the manuscript", "Source context", (related[0],)
    pos = index.positions[lead]
    rows = index.records
    def same(row):
        return row.key.split(":")[0] == doc and usable(row.text)
    def fresh(row):
        return same(row) and row.text not in seen
    nearby = [r for r in rows[max(0,pos-16):pos] if same(r)]
    after = []
    for r in rows[pos+1:pos+5]:
        if not same(r) or r.key != lead.key:
            break
        after.append(r)
    chosen = []
    why = re.match(r"(?i)^(?:why|how|explain)\b", query)
    if not intent and why:
        # Search backwards for an introduction to the same concept and its explanation.
        pivot = topic(lead.text) - topic(query) - set("into out when there their these those also without them through from".split())
        for n in reversed(range(len(nearby)-1)):
            row = nearby[n]
            if (pivot & topic(row.text) and re.search(r"\b(?:argument|principle|reason|explanation|concept|theory)\b", row.text, re.I)
                    and nearby[n+1].key == row.key):
                chosen.extend([row, nearby[n+1]])
                break
    if fresh(lead):
        chosen.append(lead)
    if intent:
        chosen.extend(r for r in after if fresh(r))
        if not chosen:
            chosen.extend(r for r in group[1:] if fresh(r))
    elif why and len(chosen) == 1 and after:
        chosen.append(after[0])
    if not chosen and intent == "challenge":
        return "I can’t establish that connection. I should have stayed with the original question.", "Relevance check", ()
    if not chosen:
        return "I don't have another supporting passage on that topic.", "No further evidence", ()
    if intent == "challenge":
        label = "I can’t establish that connection. Here’s what I found on your original topic."
    elif intent:
        label = "The same work goes into more detail."
    elif why:
        label = "Relevant excerpts from the argument"
    else:
        label = "From the local library"
    return label, "Source context", tuple(chosen[:3])
