"""Local evidence review. Retrieval supplies candidates, never proof by similarity."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import log
import re


@dataclass(frozen=True)
class Record:
    key: str
    title: str
    text: str

    def render(self):
        return f'“{self.text}”\n{self.title} [{self.key}]'


def split(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|[;\n]+", text) if s.strip()]


def norm(text):
    return " ".join(text.strip().rstrip(".?!").split()).casefold()


def atom(text):
    # Keep symbol case significant. Reject ambiguous logical connectives.
    text = text.strip().rstrip(".?!")
    if (not re.fullmatch(r"[\w' -]{1,150}", text)
            or re.search(r"\b(if|then|or|unless|and|except|therefore|only if)\b", text, re.I)):
        return None
    return text if len(text) == 1 or re.fullmatch(r"not [A-Z]", text) else norm(text)


def opposite(text):
    if text.startswith("not "):
        return text[4:]
    m = re.search(r"\b(is|are|was|were|can|will|has|have|does|do|did) (not )?", text)
    if m:
        return text[:m.end(1)] + (" " if m[2] else " not ") + text[m.end():]
    return "not " + text


def conflict(left, right):
    a, b = atom(left) or norm(left), atom(right) or norm(right)
    if opposite(a) == b or opposite(b) == a:
        return True
    # Flag competing numbers for review, never decide which number is true.
    pattern = r"(?<!\w)\d+(?:\.\d+)?\b"
    return a != b and re.sub(pattern, "#", a) == re.sub(pattern, "#", b)


def supplied(question):
    """Source boundaries must come from the user, never from a generated draft."""
    m = re.fullmatch(r"\s*(?:sources?|evidence|premises?|context)\s*:\s*(.+?)\s+"
                     r"(?:question|claim|conclusion|check)\s*:\s*(.+)", question, re.I | re.S)
    if not m:
        return None
    rows = re.split(r"(?im)^\s*(?:source|premise|evidence)\s*:\s*", m[1])
    items = [s for row in rows for s in split(row)]
    return [Record(f"P{i}", "Supplied text", s) for i, s in enumerate(items, 1)], m[2].strip()


def target(text):
    text = re.sub(r"^(?:is it true that|does it follow that|verify that)\s+", "", text, flags=re.I)
    m = re.fullmatch(r"(is|are|was|were|can|will) ((?:(?:the|a|an) )?[\w'-]+) (.+)", text, re.I)
    if m:
        return f"{m[2]} {m[1]} {m[3]}"
    return text


def reason(records, goal):
    """Forward chaining over explicit facts and rules. Cite every premise used."""
    wanted = atom(target(goal))
    if not wanted:
        return None
    facts, rules = {}, []
    for row in records:
        if row.text.endswith("?"):
            continue
        m = re.fullmatch(r"(?:if (.+?),?\s+then (.+)|(.+?)\s*(?:->|→)\s*(.+))",
                         row.text.rstrip(".?!"), re.I)
        if m:
            left, right = (m[1], m[2]) if m[1] else (m[3], m[4])
            inputs = tuple(atom(t) for t in re.split(r"\s+and\s+", left, flags=re.I))
            output = atom(right)
            if all(inputs) and output:
                rules.append((inputs, output, row))
        else:
            key = atom(row.text)
            if key:
                facts.setdefault(key, (row,))
    # Instantiate only explicit universal class statements for the requested subject.
    member = re.fullmatch(r"([\w'-]+) is (?:not )?(?:a |an )?([\w'-]+)", wanted)
    if member:
        name = member[1]

        def classes(label):
            return ["a " + label, "an " + label]

        def singular(label):
            # Restrict inflection to regular plurals.
            if label.endswith(("ss", "us", "is")):
                return label
            return label.removesuffix("s")

        labels = {wanted, opposite(wanted)}
        for row in records:
            m = re.fullmatch(r"(all|no) ([\w'-]+) are ([\w'-]+)", norm(row.text))
            if not m or row.text.endswith("?"):
                continue
            if not m[2].endswith("s"):
                continue
            kind = singular(m[2])
            pred = singular(m[3])
            for subject in classes(kind):
                for obj in (sorted(classes(pred)) if m[3].endswith("s") else [m[3]]):
                    output = f"{name} is " + ("not " if m[1] == "no" else "") + obj
                    if output in labels or output.startswith(f"{name} is a "):
                        rules.append(((f"{name} is {subject}",), output, row))
    for _ in range(len(rules)):
        size = len(facts)
        for inputs, output, rule in rules:
            if output not in facts and all(k in facts for k in inputs):
                path = [r for k in inputs for r in facts[k]]
                facts[output] = tuple(dict.fromkeys(path + [rule]))
        if size == len(facts):
            break
    relevant = {wanted, opposite(wanted)}
    for _ in range(len(rules)):
        for inputs, output, rule in rules:
            if output in relevant:
                relevant.update(inputs)
    for k, path in facts.items():
        if k not in relevant:
            continue
        for other, other_path in facts.items():
            if conflict(k, other):
                return "Conflicting premises", "The evidence conflicts. I’m withholding the conclusion.", tuple(dict.fromkeys(path + other_path))
    if any(conflict(k, wanted) and k != opposite(wanted) for k in facts):
        return "Conflicting values", "The supplied value differs from the requested claim.", next(path for k, path in facts.items() if conflict(k, wanted))
    if wanted in facts:
        return "Supported by premises", f"Given these premises, {wanted}.", facts[wanted]
    if opposite(wanted) in facts:
        return "Opposed by premises", f"The premises support the opposite conclusion, {opposite(wanted)}.", facts[opposite(wanted)]
    return None


FILLER = set("""the a an to by and as of at in from on this for is are it its has have about
what who which when why how does do did would could you your my me please give show tell
quote text explain cite evidence source sources with passage say says according find prove
that can provide claim check verify book books manuscripts work
very thorough thoroughly explanation elaborate detail details detailed if so or be these
those something anything everything there here just also more most full fully really
actually should will may might question answer talk let need want
kind come comes came go goes get gets got thank thanks sure
sense make makes mean means thing things""".split())


def words(text):
    return set(re.findall(r"[\w'-]+", re.sub(r"work-\d+", "", text.casefold()))) - FILLER


class Index:
    def __init__(self, rows):
        self.positions = {}
        self.records = []
        self.postings = defaultdict(list)
        self.counter = defaultdict(list)
        for row in rows:
            i = len(self.records)
            self.positions[row] = i
            self.records.append(row)
            self.counter[self.signature(row.text)].append(i)
            for word in words(row.text) | {re.sub(r"ists?$", "ism", w) for w in words(row.text) if w.endswith(("ist", "ists"))}:
                self.postings[word].append(i)

    @staticmethod
    def signature(text):
        return re.sub(r"\bnot\s+|\d+(?:\.\d+)?", "", norm(text))

    def expand(self, chosen):
        result = list(chosen)
        for row in chosen:
            for i in self.counter[self.signature(row.text)]:
                other = self.records[i]
                if conflict(row.text, other.text) and other not in result:
                    result.append(other)
                    break
        return result

    def find(self, question, limit=5):
        ids = set(re.findall(r"\bWORK-\d+", question.upper()))
        query = words(question)
        scores = defaultdict(float)
        hits = defaultdict(int)
        for word in sorted(query):
            rows = self.postings.get(word, ())
            weight = log(1 + len(self.records) / (1 + len(rows)))
            for i in rows:
                hits[i] += 1
                scores[i] += weight
        def rank(i):
            return (-scores[i], len(self.records[i].text), i)
        ranked = sorted(scores, key=rank)
        chosen = []
        for i in ranked:
            row = self.records[i]
            if ids and row.key.split(":")[0] not in ids:
                continue
            if 2 * hits[i] < len(query):
                continue
            chosen.append(row)
            if len(chosen) == limit:
                break
        if not chosen and len(query) >= 4:
            for i in ranked:
                row = self.records[i]
                if ids and row.key.split(":")[0] not in ids:
                    continue
                if hits[i] < 2:
                    continue
                chosen.append(row)
                if len(chosen) == limit:
                    break
        return self.expand(chosen)


def contradictions(rows):
    for i, left in enumerate(rows):
        for right in rows[i+1:]:
            if conflict(left.text, right.text):
                return left, right
    return ()


def verify(answer, records):
    """Every submitted claim must reproduce a complete candidate, with the right ID."""
    accepted, errors = [], []
    for line in answer.splitlines():
        if not line.strip():
            continue
        m = re.fullmatch(r"\s*\[(\d{1,3})\]\s+(.+?)\s*", line)
        if not m or not 1 <= int(m[1]) <= len(records):
            errors.append("Missing or unknown source number")
            continue
        row = records[int(m[1])-1]
        if m[2] != row.text:
            errors.append(f"Claim differs from passage [{m[1]}]")
        else:
            accepted.append(row)
    return tuple(dict.fromkeys(accepted)) if not errors else (), errors


def review(question, controller, generate, cancelled, follow=None):
    from .dialogue import select, usable, topic
    parsed = supplied(question)
    if parsed:
        records, query = parsed
        if len(records) > 100:
            return "Please use up to 100 premises per question.", "Withheld", ()
        proof = reason(records, query)
        if proof:
            mode, explanation, path = proof
            return explanation, mode, path
        index = Index(records)
    else:
        query = question
        from .manuscripts import rows, rank
        if not hasattr(controller, "_index"):
            import itertools
            local = rows(controller.home) if hasattr(controller, "home") else ()
            bundled = (Record(key, controller.documents[doc], text)
                       for key, doc, text in controller.sentences(set()))
            controller._index = Index(itertools.chain(local, bundled))
        index = controller._index
    if not parsed:
        from .reading import authors, lookup
        requested = authors(query)
        if requested and (len(requested)>1 or not requested[0].startswith("WORK-")):
            matches = lookup(query, follow[2] if follow else "")
            if matches:
                if len(matches) != len(requested):
                    return "I found only partial evidence for that comparison.", "Partial evidence", tuple(matches)
                return "From the research library", "Source context", tuple(matches)
    raw_queries = split(query) or [query]
    if not parsed and len(raw_queries) > 1:
        queries = [part for part in raw_queries if words(part)] or raw_queries
    else:
        queries = raw_queries
    if len(queries) > 6:
        return "Please ask up to six questions at a time.", "Withheld", ()
    active_docs = ()
    if not parsed and follow and follow[2] and not re.search(r"\bWORK-\d+", query, re.I) and not requested:
        active_docs = tuple(dict.fromkeys(re.findall(r"\bWORK-\d+", follow[2].upper())))

    def _search_part(part):
        if parsed:
            return index.find(part)
        if active_docs:
            scoped_query = part + " " + " ".join(active_docs)
            scoped = rank(index, part, index.find(scoped_query, limit=100))[:6]
            if scoped:
                return scoped
        return rank(index, part, index.find(part, limit=100))[:6]

    groups = [_search_part(part) for part in queries]
    if not parsed and len(queries) > 1 and any(not group for group in groups):
        combined = _search_part(query)
        if combined:
            groups = [g for g in groups if g] or [combined]
            if combined[0] not in groups[0]:
                groups.append(combined)
    candidates = list(dict.fromkeys(row for group in groups for row in group))
    if not parsed and len(queries) == 1 and candidates:
        # Expand backwards to find the stated premises for matching implications.
        pool = list(candidates)
        for row in pool:
            rule = re.fullmatch(r"if (.+?),? then .+", row.text, re.I)
            if rule and len(pool) < 30:
                for part in re.split(r"\s+and\s+", rule[1], flags=re.I):
                    for item in index.find(part, limit=8):
                        if item not in pool and len(pool) < 30:
                            pool.append(item)
        proof = reason(pool, query)
        if proof:
            mode, explanation, path = proof
            return explanation, mode, path
    pair = contradictions(candidates)
    if pair:
        return "These passages differ. I can’t resolve the discrepancy from this evidence.", "Conflicting passages", pair
    if parsed and re.search(r"(?:claim|conclusion|check)\s*:", question, re.I):
        return ("That conclusion does not follow under the supported rules. I could not establish a complete chain.",
                "Unresolved inference", tuple(candidates[:3]))
    if not candidates and not parsed and not re.search(r"WORK-\d+",query,re.I):
        matches = lookup(query, follow[2] if follow else "")
        if matches:
            return "From the research library", "Source context", tuple(matches)
    if not candidates:
        return ("I couldn't substantiate that from the available text. Paste evidence using "
                "“Source: … Question: …” and I’ll check it."), "Withheld", ()
    if any(not group for group in groups):
        return "I found only partial evidence. The full answer remains unresolved.", "Partial evidence", tuple(g[0] for g in groups if g)
    if not parsed and len(groups) == 1:
        label,mode,path=select(index,query,groups[0],follow)
        if (mode=="Source context" and not follow and not requested and path
                and not path[0].key.startswith(("WORK-012:", "LOCAL-"))):
            # Bring a second work into the argument if it shares specific terms.
            focus=words(query)-{"important","bad","good","role","think","meaning"}
            for other in groups[0]:
                if (other.key.split(":")[0]!=path[0].key.split(":")[0]
                        and len(focus & words(other.text) & words(path[0].text))>=2):
                    path=(*path[:2],other)
                    break
        return label,mode,path
    if not parsed:
        return "From the library", "Source context", tuple(dict.fromkeys(g[0] for g in groups))
    # Keep the selection prompt compact and never let model text supply citations.
    shortlist = list(dict.fromkeys([g[0] for g in groups] + candidates))[:6]
    listing = "\n".join(f"[{i}] {r.text}" for i, r in enumerate(shortlist, 1))
    from .synthesis import issue
    prompt = (f"Question: {query}\nPassages:\n{listing}\n"
              "Give a complete conclusion and explain how it follows from the premises. The controller will supply quotations and citations.")
    for _ in range(2):
        if cancelled():
            break
        answer = generate(prompt)
        if answer is None:
            break
        if answer and not re.search(r"\[\d+\]",answer):
            problem=issue(answer," ".join(r.text for r in shortlist))
            if not problem and all(any(words(answer)&words(row.text) for row in g) for g in groups):
                return answer, "Source-based draft", tuple(dict.fromkeys(g[0] for g in groups))
            prompt += "\nRevise. " + (problem or "Explain each premise.")
            continue
        accepted, errors = verify(answer, shortlist)
        if accepted and all(any(row in g for row in accepted) for g in groups):
            return "The relevant evidence is below.", "Cited passages", accepted
        feedback = ", ".join(dict.fromkeys(errors)) or "Missing evidence for part of the question"
        prompt = f"{feedback}. Recheck the passages and try again.\n{prompt}"
    return ("I couldn’t verify a complete answer. These are the closest passages I found.",
            "Evidence only", tuple(dict.fromkeys(group[0] for group in groups)))


def excerpt_request(question):
    return bool(re.fullmatch(r"(?:please )?(?:quote|cite|give me a quote (?:from|about)|show a passage from) [^?;\n]+[.]?", question.strip(), re.I))


def requires_review(question):
    q = question.strip()
    if supplied(q):
        return True
    if excerpt_request(q):
        return False
    if re.search(r"\b(?:evidence|sources?|prove|verify|according to|citations?|fact.check|why|therefore)\b", q, re.I) and "source code" not in q.lower():
        return True
    if re.fullmatch(r"(?:hi|hello|hey|good (?:morning|evening)|thanks|thank you|how are you|bye)(?: ike)?[!.? ]*", q, re.I):
        return False
    if re.match(r"(?i)^(?:please )?(?:write|draft|compose|create|generate|rewrite|translate|edit|format|brainstorm|debug|implement|continue|imagine|pretend|tell me a joke)\b", q):
        return False
    return True
