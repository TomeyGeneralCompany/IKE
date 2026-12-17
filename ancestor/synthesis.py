"""Draft an answer from the selected context. Citations belong to the controller."""
import re
from .evidence import conflict, split, words


def explain(question, records, generate, cancelled, follow):
    source = " ".join(r.text for r in records)
    context = source[:1800]
    task = "Explain the next part of the argument" if follow else "Answer the question directly"
    prompt = (f"Reading passage:\n{context}\n\nQuestion: {question}\n"
              f"{task} in one or two short sentences in your own words. "
              "Apply your governing premises. Ground factual claims in the passage. Explain the reason. Do not add a citation.")
    for _ in range(2):
        if cancelled():
            break
        answer = generate(prompt)
        if not answer:
            break
        answer = answer.strip()
        complete = re.match(r"^(.+?[.!?])(?:\s|$)", answer)
        if complete and answer[-1] not in ".!?":
            answer = complete[1]
        reason = issue(answer, context) if answer else "Give a complete answer."
        if not reason:
            return answer
        prompt = f"{prompt}\nRevise. {reason}"
    return None


def issue(answer, source):
    if re.search(r"https?://|\[\w+|###|(?:^|\n)(?:Question|Instruction|Answer):", answer, re.I):
        return "Only give the explanation."
    if answer[-1] not in '.!?”"':
        return "Use a complete sentence."
    if set(re.findall(r"\b\d+(?:\.\d+)?\b", answer)) - set(re.findall(r"\b\d+(?:\.\d+)?\b", source)):
        return "Remove unsupported numbers."
    for sentence in split(answer):
        content = words(sentence)
        overlap = content & words(source)
        if not overlap or len(overlap)*4 < len(content):
            return "Stay on the subject of the passage."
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
