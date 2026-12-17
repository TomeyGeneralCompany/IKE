"""Resolve short conversational replies against the current conversation only."""
import re
from .categorizer import categorize
from .evidence import words


def followup(question, turns):
    def kind(text, prior_turns):
        # Evaluate in conversation context so deictic follow-ups classify accurately by word order.
        ctx_turns = prior_turns if prior_turns else (("_", "_"),)
        cat = categorize(text, ctx_turns)
        if cat.category == "followup_challenge":
            return "challenge"
        if cat.category == "followup_elaborate":
            return "more"
        return None

    intent = kind(question, turns)
    if not intent:
        return None
    seen = []
    for idx in range(len(turns) - 1, -1, -1):
        previous, answer = turns[idx]
        if categorize(previous, turns[max(0,idx-2):idx]).category.startswith("social_"):
            continue
        seen.append(answer)
        if not kind(previous, turns[:idx]):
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
