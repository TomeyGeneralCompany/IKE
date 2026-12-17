"""Resolve independent tasks and references before invoking a response handler."""
import re
from .categorizer import categorize, SOCIAL_CATEGORIES, FOLLOWUP_CATEGORIES
from . import routing

# Quoted text, commands, source blocks and edits may contain arbitrary questions.
_LITERAL = re.compile(r'["“”‘\x60\n{}:/]|->|→|(?:^|\s)\'[^ \n].*?\'(?:\s|$)|\b(?:write|rewrite|translate|edit|summarize|draft|debug|implement|quote|cite|compose|rephrase|repeat|say exactly)\b', re.I)
_BOUNDARY = re.compile(
    r"(?:[?;!]\s*(?:and\s+)?|,?\s+(?:and(?: then)?|then|also)\s+)"
    r"(?=(?:what(?:['’]?s)?|who|where|when|why|how|which|can|could|would|is|are|does|do|"
    r"tell|explain|compare|define|calculate|compute|look up|describe|research)\b|\d)", re.I)
_DEPENDENT = re.compile(r"\b(?:it|that|those|this|these|they|them|their|former|latter|same|above)\b|^(?:why|how so|explain why)$", re.I)
_ORDINAL = re.compile(
    r"(?:(explain|expand on|elaborate on|tell me more about|repeat|what was|what about|i meant)\s+)?"
    r"(?:the )?(first|second|third|fourth|last|former|latter)(?: one| question| point| answer| result)?", re.I)
_ORDER = {"first": 0, "second": 1, "third": 2, "fourth": 3, "last": -1, "former": 0, "latter": 1}
_SIDEBAR = SOCIAL_CATEGORIES - {"identity_inquiry", "capability_inquiry"}


def independent(text, turns=()):
    """A bounded set of complete requests. Never execute embedded commands."""
    if len(text) > 800 or _LITERAL.search(text):
        return ()
    parts = _BOUNDARY.split(text.strip().rstrip("?! "))
    if not 2 <= len(parts) <= 4 or any(_DEPENDENT.search(p.strip(" .!?")) for p in parts[1:]):
        return ()
    direct = False
    for part in parts:
        cat = categorize(part, turns)
        direct |= cat.category in {"calculation", "identity_inquiry", "capability_inquiry"}
        if cat.category in _SIDEBAR | FOLLOWUP_CATEGORIES | {
            "clarification", "general_statement", "writing_editing", "coding_technical",
            "command_research", "library_excerpt", "logic_verification",
        }:
            return ()
    # Keep evidence coverage checks across related factual questions.
    return tuple(parts) if direct else ()


def active_turn(turns):
    """Stop at the latest subject change. Polite acknowledgments don't change it."""
    for index in range(len(turns)-1, max(-1, len(turns)-25), -1):
        q, a = turns[index]
        raw = routing.OFFLINE.sub("", q, count=1)
        cat = categorize(raw, turns[max(0, index-2):index])
        if cat.category in _SIDEBAR or cat.category in FOLLOWUP_CATEGORIES:
            continue
        return cat.payload, a
    return "", ""


_OP = re.compile(
        r"(?:(?:now|then|and|please) )?(?:what(?: is|['’]?s) )?"
        r"(?:(?:that|it|the result|the answer) )?"
        r"(add|plus|subtract|minus|multiply|times)(?: (?:that|it|the result|the answer))?"
        r"(?: by)? (-?\d{1,60})(?: (?:to|from) (?:that|it|the result|the answer))?")
_CORRECTION = re.compile(r"(?:no[, ]+)?(?:i meant |use )(-?\d{1,60}) (?:instead of|not) (-?\d{1,60})")


def _apply(previous, value, operation, correction):
    if correction:
        matches = list(re.finditer(r"(?<![\d-])"+re.escape(correction[2])+r"(?!\d)", previous))
        if len(matches) != 1:
            return ""
        m = matches[0]
        return previous[:m.start()] + correction[1] + previous[m.end():]
    symbol = {"multiply":"*", "times":"*", "add":"+", "plus":"+", "minus":"-", "subtract":"-"}[operation[1]]
    return f"{value} {symbol} {operation[2]}"


def _last_calculation(turns, calculate):
    """Recompute a short chain from user operands, rejecting stale or edited results."""
    pending = []
    recent = turns[-24:]
    for i in range(len(recent)-1, -1, -1):
        q, answer = recent[i]
        cat = categorize(routing.OFFLINE.sub("", q, count=1), recent[max(0,i-2):i])
        if cat.category in _SIDEBAR or cat.category in FOLLOWUP_CATEGORIES:
            continue
        previous = cat.payload
        key = previous.strip().rstrip("!? .").casefold()
        op, edit = _OP.fullmatch(key), _CORRECTION.fullmatch(key)
        if op or edit:
            pending.append((op, edit, answer))
            continue
        value = calculate(previous)
        if value is None or value != answer.strip():
            return "", None
        for op, edit, recorded in reversed(pending):
            previous = _apply(previous, value, op, edit)
            value = calculate(previous)
            if value is None or value != recorded.strip():
                return "", None
        return previous, value
    return "", None


def recall(text, turns, calculate, expression):
    """Return a controller reply and strategy, or defer to normal routing."""
    key = text.strip().rstrip("!? .").casefold()
    ordinal = _ORDINAL.fullmatch(key)
    operation = _OP.fullmatch(key)
    correction = _CORRECTION.fullmatch(key)
    explain = re.fullmatch(r"(?:how did you (?:get|calculate) (?:that|it)|why|explain (?:that|it)|show (?:your|the) work|elaborate)", key)
    if not (ordinal or operation or correction or explain):
        return None
    clarify = "Which calculation do you mean?", "clarify"
    if ordinal:
        previous, answer = active_turn(turns)
        parts = independent(previous)
        position = _ORDER[ordinal[2]]
        if not parts or position >= len(parts) or (ordinal[2] in {"former","latter"} and len(parts) != 2):
            return "Which items do you mean? I need the list or questions first.", "clarify"
        chosen = parts[position]
        value = calculate(chosen)
        if value is not None:
            return f"{chosen.rstrip('?')} = {value}", "recall"
        # Recall the selected reply only when its boundaries are unambiguous.
        items = re.split(r"(?m)^\d+\. ", answer)
        if len(items) == len(parts)+1 and not items[0].strip():
            return items[1:][position].strip(), "recall"
        return f"Do you mean “{chosen}”?", "clarify"
    previous, value = _last_calculation(turns, calculate)
    if value is None:
        return None if explain else clarify
    if explain:
        return f"{expression.search(previous)[0]} = {value}.", "math_engine"
    task = _apply(previous, value, operation, correction)
    if not task:
        return "Which number should I replace?", "clarify"
    result = calculate(task)
    return (result, "math_engine") if result is not None else clarify


def complete_request(cat, turns):
    """Bind a short answer to a missing object or action for one turn only."""
    if not turns or cat.category in SOCIAL_CATEGORIES:
        return None
    previous, _ = turns[-1]
    earlier = categorize(routing.OFFLINE.sub("", previous, count=1), turns[-3:-1])
    if earlier.response_plan.strategy != "clarify":
        return None
    fragment = cat.payload.strip().rstrip("!.?")
    prior = earlier.payload.strip().rstrip("!.?")
    if not fragment or _LITERAL.search(fragment) or _LITERAL.search(prior):
        return None
    if cat.category == "general_statement" and re.fullmatch(
            r"(?i)(?:what is|what are|who is|where is|define|explain|describe|compare|explain (?:it|this|that))", prior):
        if len(fragment.split()) <= 12 and not re.match(
                r"(?i)^(?:i|my|we|never mind|nevermind|forget it|nothing|hmm|yes|no|not sure|maybe|idk)\b", fragment):
            return re.sub(r"(?i) (?:it|this|that)$", "", prior) + " " + fragment
    if earlier.category == "general_statement" and re.fullmatch(
            r"(?i)(?:explain|define|describe|summarize|compare)(?: (?:it|this|that|them))?", fragment):
        if len(prior.split()) <= 10 and not re.match(r"(?i)^(?:hmm|um|yes|no|i|we|my|idk)\b", prior):
            return fragment.split()[0] + " " + prior
    return None


# Translate the request frame only. Keep the original object and its case.
_INDIRECT = re.compile(
    r"^(?:please\s+)?(?:"
    r"(?:(?:i['’]d|i would|i(?:['’]m| am)) (?:really )?(?:like|love|curious) (?:to know|about)|"
    r"i (?:want|need) to know|i(?:['’]m| am) curious|i (?:was |am )?wondering|i wonder)"
    r"(?: if you (?:can|could|would))?|"
    r"(?:i don['’]?t understand|i do not understand|i(?:['’]m| am) (?:confused|unclear) about)|"
    r"(?:would you mind|do you mind|could you(?: please)?|can you(?: please)?|would you(?: please)?)|"
    r"(?:it would|it['’]d) (?:really )?help if you (?:could|would)|"
    r"(?:any chance|is there any chance) you (?:can|could)|"
    r"i (?:could use|need|would like) (?:a |an )?(?:quick |short )?(?:explanation|overview) of)"
    r"[, ]+(.+)$", re.I)
_ACTIONS = {"explaining":"Explain", "telling":"Tell", "showing":"Show", "writing":"Write",
            "comparing":"Compare", "describing":"Describe", "calculating":"Calculate",
            "summarizing":"Summarize", "rewriting":"Rewrite", "checking":"Check"}
_TOPIC = re.compile(
    r"^(?:let['’]?s revisit|(?:can|could) we revisit|(?:can|could) we (?:go back|return) to|(?:going |getting )?back to|return to|"
    r"what did (?:we|i|you) (?:say|discuss|conclude|talk|ask|decide)(?: earlier)? (?:about|on)|"
    r"remind me (?:what (?:we|you|i) (?:said|discussed|concluded|asked) about|about)|"
    r"what were we (?:saying|discussing) about)\s+(.{1,150}?)"
    r"(?:\s*[,;—:]\s*(?:can you |could you )?(elaborate|explain further|tell me more|"
    r"what were (?:your|the) sources|sources|where did you get that|why))?[?.! ]*$", re.I)
_SHORT = re.compile(r"(?:that(?:['’]s| was| is) (?:a bit |way )?too long|too long|shorter|"
                    r"(?:give me )?the short version|(?:can you )?(?:shorten (?:it|that)|make (?:that|it) shorter)|"
                    r"tl;?dr)[.?! ]*", re.I)


def direct_request(text):
    match = _INDIRECT.fullmatch(text.strip())
    if not match:
        if re.fullmatch(r"(?i)(?:i (?:don['’]?t|do not) (?:get|understand|follow) (?:it|that|this)|you lost me|i['’]?m lost)[.!? ]*", text):
            return "Elaborate"
        return text
    body = match[1].strip()
    if re.match(r"(?i)^(?:/|research:|save as pdf:|source:|premises:|search the web for|not\b)", body):
        return text
    body = re.sub(r"(?i)^(?:tell|show) me (?=(?:what|which|why|how|who|where|when)\b)", "", body)
    # Embedded English questions use declarative word order.
    body = re.sub(r"(?i)^(what|how|why|where) you (believe|think|do|work|know|mean|use|handle|calculate|decide)\b",
                  r"\1 do you \2", body)
    body = re.sub(r"(?i)^(what|who|where) ([\w -]{1,80}) (is|are|was|were)([?.!]*)$",
                  r"\1 \3 \2\4", body)
    first, _, tail = body.partition(" ")
    if first.lower() in _ACTIONS and tail:
        return _ACTIONS[first.lower()] + " " + tail
    if re.match(r"(?i)^(?:how|who|what|why|which|where|when|can|is|are|does|do|tell|show|"
                r"explain|calculate|compare|describe|write|draft|rewrite|summarize|define|translate|"
                r"debug|fix|implement|look up|research|give|check|verify|remind)\b", body):
        return body
    if re.match(r"(?i)^(?:would|could|can|do) you", text):
        return text
    return "Explain " + body


def focus_request(text, turns, similarity=None):
    """Return a local reply or a selected prior exchange for evidence review."""
    from .context import ContextBuilder
    if turns and turns[-1][1].startswith(("Which earlier question do you mean?\n","Did you mean this earlier question?\n")):
        choice = re.fullmatch(r"(?:the |number )?(first|second|third|fourth|[1-4])(?: one)?[.?! ]*", text, re.I)
        confirm = turns[-1][1].startswith("Did you mean this earlier question?\n")
        if confirm and text.strip(" .?!").lower() in {"no", "nope", "neither"}:
            return ("What else do you remember about the topic?", "clarify"), None
        if choice or (confirm and text.strip(" .?!").lower() in {"yes", "yeah", "yep", "correct", "right"}):
            key = choice[1].casefold() if choice else "first"
            position = int(key)-1 if key.isdigit() else _ORDER[key]
            question = direct_request(categorize(turns[-1][0], turns[-3:-1]).payload)
            original = _TOPIC.fullmatch(question)
            hits = ContextBuilder.topic_candidates(original[1], turns[:-1], similarity).rows if original else []
            if (position >= len(hits) or
                    f"{position+1}. {hits[position][0][:120]}" not in turns[-1][1].splitlines()):
                return ("Which of the listed questions do you mean?", "clarify"), None
            return _selected(original, question, hits[position])
    if _SHORT.fullmatch(text):
        _, answer = active_turn(turns)
        if not answer:
            return ("Which answer should I shorten?", "clarify"), None
        # Preserve sentences, numbers and attribution. Never truncate code.
        if "\x60\x60\x60" in answer or re.match(r"^\d+\. ", answer):
            return ("Which part should I shorten?", "clarify"), None
        lead = answer.split("\n\n")[0].strip()
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", lead)
        if not lead or lead.startswith(("From the ", "Here’s what", "“")):
            return ("Which point should I summarize?", "clarify"), None
        if len(sentences) > 1 and len(sentences[0]) > 15:
            lead = sentences[0]
        refs = list(dict.fromkeys(re.findall(r"\[(?:WORK-|REF-|LOCAL-)[^\]\n]+\]", answer)))
        if refs and not any(ref in lead for ref in refs):
            lead += " " + " ".join(refs[:3])
        return (lead, "recall"), None
    match = _TOPIC.fullmatch(text)
    if not match:
        return None, None
    subject, action = match.groups()
    matches = ContextBuilder.topic_candidates(subject, turns, similarity)
    hits = matches.rows
    if not hits:
        return ("Which earlier question do you mean? Give me a few words from it.", "clarify"), None
    if len(hits) > 1 or matches.tentative:
        choices = "\n".join(f"{i}. {q[:120]}" for i, (q, _) in enumerate(hits[:4], 1))
        label = "Which earlier question do you mean?" if len(hits)>1 else "Did you mean this earlier question?"
        return (label + "\n" + choices, "clarify"), None
    return _selected(match, text, hits[0])


def _selected(match, text, row):
    q, answer = row
    action = match[2]
    if not action:
        if re.match(r"(?i)^what did i ask", text):
            return (q, "recall"), None
        return (answer, "recall"), None
    if "source" in action.lower() or "where" in action.lower():
        if " · paragraph " not in answer:
            refs = list(dict.fromkeys(re.findall(r"\[(?:WORK-|REF-|LOCAL-)[^\]\n]+\]", answer)))
            return (" ".join(refs) if refs else "That answer didn’t include a source.", "recall"), None
        return None, ("Where did you get that?", [(q, answer)])
    return None, ("Elaborate", [(q, answer)])


def resumed_history(turns, similarity=None):
    """Reconnect a selected question to later follow-ups, including after a saved session."""
    from .context import ContextBuilder
    for i in range(len(turns)-1, max(-1, len(turns)-25), -1):
        q, answer = turns[i]
        cat = categorize(routing.OFFLINE.sub("", q), turns[max(0, i-2):i])
        match = _TOPIC.fullmatch(direct_request(cat.payload))
        if match:
            hits = ContextBuilder.topic_candidates(match[1], turns[:i], similarity).rows
            if len(hits) == 1 and hits[0][1] == answer:
                return [hits[0], *turns[i+1:]]
            if hits and i+1<len(turns):
                selected = [row for row in hits[:4] if row[1] == turns[i+1][1]]
                if len(selected) == 1:
                    return [selected[0], *turns[i+2:]]
            break
        if cat.category not in _SIDEBAR | FOLLOWUP_CATEGORIES and not _ORDINAL.fullmatch(q.strip(" .?!")) and not re.fullmatch(r"(?i)(?:[1-4]|yes|yeah|yep|correct|right)[.!? ]*", q):
            break
    return None
