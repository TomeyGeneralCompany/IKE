"""Draft an answer from the selected context. Citations belong to the controller."""
import re
from .evidence import conflict, split, words


def comparison_issue(question,records,answer):
    """Require an attributable proposition per named author, beyond shared topic words."""
    if len(records)<2:
        return None
    from .reading import authors
    named=authors(question)
    if len(named)<2:
        return None
    lines=split(answer)
    for row in records:
        author=next((a for a in named if row.title.startswith(a+" —")),None)
        if not author:
            continue
        surname=author.split()[-1].split("-")[-1]
        others=set().union(*(words(r.text) for r in records if r!=row))
        specific={w for w in words(row.text)-others-words(question) if len(w)>=4}
        def attributed(line):
            return re.search(r"\b"+re.escape(surname)+r"\b",line,re.I) and (
                not specific or any(w[:5]==v[:5] for w in specific for v in words(line)))
        if not any(attributed(line) for line in lines):
            return f"Explain {surname}'s contribution in its own sentence with a specific term from that passage."
    return None


def explain(question, records, generate, cancelled, follow):
    budget = min(2400, 4800 // len(records))
    context = "\n".join(r.title.split(" · ")[0][:85]+" — "+r.text[:budget] for r in records)
    task = "Explain the next part of the argument" if follow else "Answer the question directly"
    prompt = (f"Reading passage:\n{context}\n\nQuestion: {question}\n"
              f"{task} thoroughly in your own words. "
              "State your conclusion clearly, then walk step by step through the premises, definitions, and logical chain showing how the evidence supports it. "
              "Use each source distinctly, distinguish inference from quotation, and include clear plain ASCII relations where helpful. "
              "Do not stop at a terse summary; write a complete explanation.")
    from .study_index import ECONOMISTS
    from .reformed_economics import LENSES
    fields={ECONOMISTS.get(r.title.split(" — ")[0]) for r in records}
    if fields & {"austrian","chicago"}:
        prompt+=" Reason from private ownership and voluntary exchange. Name each economist and distinguish his argument from your inference."
        for field in ("austrian","chicago"):
            if field in fields:prompt+=" "+LENSES[field]
    if any("John Calvin —" in r.title or "John Knox —" in r.title for r in records):
        prompt+=" "+LENSES["reformed"]
    if any(r.key.startswith("ED-SCHAFF-") for r in records):
        prompt+=" Read the Fathers from a confessional Reformed standpoint. State their historical position accurately, then test it against Scripture. Distinguish your inference from their words."
    if any("Apocrypha" in r.title for r in records):
        prompt+=" Treat the Apocrypha as historical testimony, not a rule of faith."
    if len(records)>1 and any(r.key.startswith(("REF-","ED-")) for r in records):
        prompt+=" Give each author a separate sentence naming them and a distinctive idea from their passage. Then explain the connection."
    for _ in range(2):
        if cancelled():
            break
        answer = generate(prompt)
        if answer is None:
            break
        if not answer.strip():
            prompt += "\nTry again with one complete sentence connecting the evidence to the question."
            continue
        answer = answer.strip()
        if answer and answer[-1] not in '.!?”"':
            complete = re.match(r'^(.+[.!?]["”\']?)(?:\s|$)', answer, re.S)
            if complete:
                answer = complete[1].strip()
        reason = issue(answer, context) if answer else "Give a complete answer."
        if not reason:
            reason=comparison_issue(question,records,answer)
        if not reason and len(records)>1:
            for r in records:
                anchors=words(r.text[:budget]) | words(r.title.split(" · ")[0])
                if not anchors & words(answer):
                    reason="Connect the conclusion to "+r.title.split(" · ")[0]+"."
                    break
        if not reason:
            return answer
        prompt = f"{prompt}\nRevise. {reason}"
    return None


def issue(answer, source):
    if re.search(r"\b(?:the controller|my instructions|governing premises|as an ai)\b",answer,re.I) and "controller" not in source.casefold():
        return "Attribute arguments only to the named sources."

    if re.search(r"https?://|\[\w+|###|(?:^|\n)(?:Question|Instruction|Answer):", answer, re.I):
        return "Only give the explanation."
    if answer[-1] not in '.!?”"':
        return "Use a complete sentence."
    if set(re.findall(r"\b\d+(?:\.\d+)?\b", answer)) - set(re.findall(r"\b\d+(?:\.\d+)?\b", source)):
        return "Remove unsupported numbers."
    if not words(answer) & words(source):
        return "Explain the connection to the supplied evidence."
    for quote in re.findall(r'[“"]([^”"]+)[”"]',answer):
        if quote not in source:
            return "Remove the inaccurate quotation."
    from .discourse import relation_issue
    problem = relation_issue(answer, source)
    if problem:
        return problem
    source_words = words(source)
    grounded_words = set(source_words)
    analytical_lead = re.compile(
        r"(?i)^(?:thus|so|consequently|therefore|hence|it follows|this means|that means|"
        r"we can infer|in short|in other words|put simply|taken together|by contrast|"
        r"more broadly|accordingly|as a result|from this|crucially|specifically|"
        r"this shows|that shows|this explains|in practice|in turn|first|second|third|finally)\b"
    )
    seen = set()
    for sentence in split(answer):
        normalized = " ".join(sentence.lower().rstrip(".!?").split())
        if normalized in seen:
            return "Remove the repeated claim and explain the next supported step."
        seen.add(normalized)
        s_words = words(sentence)
        if not (s_words & grounded_words) and not analytical_lead.match(sentence):
            return "Tie each factual assertion to evidence and explain the inference."
        if s_words & source_words:
            grounded_words.update(s_words)
        if any(conflict(sentence, line) for line in split(source)):
            return "Correct the contradiction with the passage."
    return None


def causal_answer(question, records):
    """Restate explicit loss-of-input arguments without prompting the model."""
    if not re.match(r"^(why|how|explain|what (?:happens|is the problem))\b", question, re.I):
        return None
    for row in records:
        lines = re.split(r"(?<=[.!?])\s+", row.text)
        for pos, line in enumerate(lines):
            m = re.fullmatch(r"Remove (.{2,95}?) and ([^,;]+?) (loses?|lacks?) (.{3,240})\.", line)
            if not m or re.search(r"\b(?:and|or|if|unless)\b", m[1]):
                continue
            condition, actor, verb, effect = m.groups()
            link = re.fullmatch(r"(the |a |an )?(.+?) (?:through|by) which (.+?) (?:become|are made) ([\w -]+)", effect)
            if link and link[2].endswith("s") and not re.search(r"\b(?:no|not|never|only|may|might)\b", effect):
                _, resource, objects, property_ = link.groups()
                subject = resource[0].upper() + resource[1:]
                topic = re.fullmatch(r"why is ([a-zA-Z]+ism) (?:bad|stupid|wrong|a problem|inefficient)[?.!]*", question, re.I)
                lead = ""
                if topic and re.search(r"\b" + re.escape(topic[1][:-3]) + r"(ism|ist)\b", row.text, re.I):
                    lead = f"The argument against {topic[1]} here is about {resource}. "
                return (lead + f"{subject} make {objects} {property_}. "
                        f"Without {condition}, {actor} {verb} those {resource}.")
            return f"Without {condition}, {actor} {verb} {effect}."
    return None
