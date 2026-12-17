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
