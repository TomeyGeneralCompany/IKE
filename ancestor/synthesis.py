"""Draft an answer from the selected context. Citations belong to the controller."""
import re
from .evidence import conflict, split, words


def explain(question, records, generate, cancelled, follow):
    source = " ".join(r.text for r in records)
    context = source[:1800]
    task = "Explain the next part of the argument" if follow else "Answer the question directly"
    prompt = (f"Reading passage:\n{context}\n\nQuestion: {question}\n"
              f"{task} in one or two short sentences in your own words. "
              "Use only the passage. Explain the reason. Do not add a citation.")
    for _ in range(2):
        if cancelled():
            break
        answer = generate(prompt)
        if not answer:
            break
        reason = issue(answer, context)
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
