"""Context- and word-order-aware input categorization and response planning for IKE.

Replaces brittle flat greeting/phrase lists with:
1. Ordered token tagging (grammatical/semantic roles, not rigid phrase tables).
2. Clause boundary splitting so social openings never swallow substantive tasks.
3. Word-order & negation-aware syntactic scoring across ALL input categories
   (social, follow-up, logical verification, arithmetic, library citation,
   research, coding/technical, writing/editing, knowledge, and general speech).
4. Conversational context weighting from prior turns (check-in reciprocity,
   mood replies, deictic follow-ups, citation lookups, and acknowledgments).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Iterable, Sequence

# ---------------------------------------------------------------------------
# Grammatical & Semantic Word Roles (ordered sequence building blocks)
# ---------------------------------------------------------------------------

ROLE_LEXICON: dict[str, frozenset[str]] = {
    "VOCATIVE": frozenset({
        "ike", "buddy", "pal", "friend", "man", "dude", "bro", "boss",
        "chief", "mate", "sir", "folks", "everyone", "guys", "partner",
    }),
    "SALUTATION": frozenset({
        "hi", "hey", "hello", "yo", "howdy", "greetings", "hiya", "sup",
        "salutations", "hola", "aloha", "cheerio", "welcome", "heya",
    }),
    "TIME_GREETING": frozenset({"morning", "afternoon", "evening"}),
    "TIME_WORD": frozenset({
        "morning", "afternoon", "evening", "night", "today", "tonight",
        "lately", "day", "week", "weekend", "now", "far", "next", "soon",
    }),
    "INTERROGATIVE": frozenset({"how", "what", "who", "why", "where", "when", "which"}),
    "AUX_BE": frozenset({"am", "is", "are", "was", "were", "be", "been", "being", "m", "s", "re", "r"}),
    "AUX_DO": frozenset({"do", "does", "did", "don", "doesn", "didn"}),
    "AUX_HAVE": frozenset({"have", "has", "had", "ve", "got", "gotten"}),
    "MODAL": frozenset({"can", "could", "would", "will", "shall", "should", "may", "might", "mind"}),
    "SECOND_PERSON": frozenset({"you", "your", "yours", "yourself", "u", "ya"}),
    "FIRST_PERSON": frozenset({"i", "me", "my", "mine", "myself", "we", "us", "our"}),
    "DEICTIC": frozenset({
        "that", "this", "it", "those", "these", "prior", "previous", "last",
        "earlier", "above", "answer", "point", "claim", "statement", "part",
    }),
    "WELLBEING_VERB": frozenset({
        "doing", "doin", "feel", "feeling", "feelin", "holding", "going", "goin",
        "treating", "hanging", "faring", "getting", "keeping", "rolling",
        "surviving", "coping", "managing", "coming", "running",
    }),
    "WELLBEING_NOUN": frozenset({
        "day", "morning", "afternoon", "evening", "night", "week", "things",
        "life", "everything", "world", "stuff",
    }),
    "MOOD_POS": frozenset({
        "good", "great", "well", "fine", "okay", "ok", "alright", "wonderful",
        "fantastic", "excellent", "awesome", "solid", "smooth", "smoothly",
        "decent", "better", "happy", "rested", "blessed", "amazing", "chill",
        "relaxed", "pumped", "ready", "terrific", "peachy", "complain",
    }),
    "MOOD_NEG": frozenset({
        "tired", "exhausted", "rough", "bad", "stressed", "awful", "terrible",
        "horrible", "brutal", "beat", "drained", "overwhelmed", "frustrated",
        "sick", "burnt", "burned", "swamped", "miserable", "sad", "anxious",
        "worn", "tough", "long", "crappy", "lousy", "ragged", "wiped",
    }),
    "GRATITUDE": frozenset({"thanks", "thank", "appreciate", "appreciated", "grateful", "cheers", "thx", "ty"}),
    "FAREWELL": frozenset({
        "bye", "goodbye", "goodnight", "farewell", "later", "cya", "peace",
        "tomorrow", "heading", "signing", "logging", "care", "catch", "see", "talk",
    }),
    "ACK": frozenset({
        "ok", "okay", "alright", "cool", "gotcha", "understood", "roger",
        "copy", "sense", "fair", "enough", "sounds", "noted", "right",
        "clear", "clears", "yep", "yup", "yeah", "yes", "sure", "nice",
        "sweet", "perfect", "great", "awesome", "makes", "got",
    }),
    "NEGATION": frozenset({
        "not", "no", "never", "dont", "don", "doesnt", "doesn", "cant",
        "cannot", "isnt", "isn", "arent", "aren", "wont", "won", "neither",
        "nor", "hardly", "barely", "t",
    }),
    "PRESENCE": frozenset({
        "there", "here", "around", "awake", "alive", "online", "working",
        "ready", "listening", "hear", "back", "active", "available",
    }),
    "IDENTITY_NOUN": frozenset({"name", "called", "identity", "creator", "assistant", "bot", "ai"}),
    "CAPABILITY": frozenset({
        "do", "help", "assist", "handle", "capable", "abilities", "skills",
        "features", "purpose", "tasks",
    }),
    "HELP_NOUN": frozenset({
        "help", "hand", "question", "something", "favor", "minute", "second",
        "sec", "moment", "brain", "advice", "thing",
    }),
    "ELABORATE": frozenset({
        "elaborate", "expand", "explain", "continue", "clarify", "unpack",
        "detail", "details", "more", "further", "deeper", "example",
        "examples", "break", "walk", "mean", "meaning", "else",
    }),
    "CHALLENGE": frozenset({
        "related", "relevant", "irrelevant", "unrelated", "connection",
        "connect", "follow", "wrong", "incorrect", "disagree", "sure",
        "prove", "nonsense", "topic", "contradict", "contradicts", "false",
        "doubt", "believe", "recheck", "off",
    }),
    "CITATION": frozenset({
        "source", "sources", "citation", "citations", "cite", "quote",
        "excerpt", "passage", "reference", "references", "origin", "come",
        "came", "bibliography", "link", "links", "evidence", "proof", "work",
    }),
    "CODING": frozenset({
        "code", "coding", "python", "javascript", "typescript", "rust",
        "golang", "java", "kotlin", "cpp", "sql", "html", "css", "bash",
        "shell", "script", "function", "class", "debug", "bug", "error",
        "traceback", "exception", "compile", "regex", "api", "json", "xml",
        "yaml", "git", "docker", "algorithm", "refactor", "loop", "array",
        "dict", "database", "query", "endpoint", "unittest", "pytest",
        "software", "program", "programming", "variable", "async", "import",
    }),
    "WRITING": frozenset({
        "write", "draft", "rewrite", "edit", "proofread", "polish",
        "summarize", "summary", "paraphrase", "rephrase", "shorten",
        "condense", "letter", "email", "essay", "paragraph", "story",
        "poem", "speech", "memo", "article", "headline", "copy", "bio",
        "outline", "tone", "sentence", "sentences", "wording", "prose",
    }),
    "LOGIC": frozenset({
        "premises", "premise", "claim", "therefore", "implies", "conclude",
        "conclusion", "valid", "invalid", "syllogism", "deduce", "entails",
        "contradicts", "assume", "suppose",
    }),
    "MATH": frozenset({
        "plus", "minus", "times", "multiplied", "divided", "equals",
        "calculate", "compute", "sum", "product", "difference", "quotient",
        "percent", "percentage", "square", "root", "solve", "equation",
        "integer", "number", "add", "subtract", "multiply", "divide",
    }),
    "RESEARCH": frozenset({
        "research", "lookup", "search", "find", "check", "investigate",
        "browse", "fetch", "verify", "look",
    }),
    "CURRENT": frozenset({
        "latest", "current", "currently", "today", "recent", "recently",
        "news", "headline", "headlines", "price", "prices", "rate", "rates",
        "score", "weather", "president", "ceo", "governor", "release",
        "version", "election", "inflation", "gdp", "law", "bill", "ruling",
        "2025", "2026", "2027",
    }),
    "PRIVACY": frozenset({
        "password", "passwd", "secret", "token", "apikey", "account",
        "ssn", "bank", "credit", "private", "email", "inbox",
    }),
    "SOCIAL_FILLER": frozenset({
        "so", "well", "and", "just", "really", "very", "pretty", "quite",
        "a", "an", "bit", "little", "too", "much", "all", "total", "totally",
        "oh", "ah", "uh", "um", "please", "anyway", "anyways", "wait", "hold",
        "honestly", "actually", "still", "kind", "sort", "of", "the", "if",
        "to", "in", "on", "for", "with", "at", "up", "down", "out", "over",
        "through", "hope", "hopes", "hoping", "about", "as", "by", "good",
        "quick", "fast", "brief", "real", "here", "there", "now", "then", "completely", "absolutely", "extremely", "super", "rather", "bunch", "lot", "ton",
    }),
}

WORD_TO_ROLES: dict[str, frozenset[str]] = {}
for _role, _words in ROLE_LEXICON.items():
    for _w in _words:
        WORD_TO_ROLES[_w] = WORD_TO_ROLES.get(_w, frozenset()) | frozenset({_role})

SOCIAL_CATEGORIES = frozenset({
    "social_greeting",
    "social_checkin",
    "social_gratitude",
    "social_farewell",
    "social_mood_positive",
    "social_mood_negative",
    "social_acknowledgment",
    "identity_inquiry",
    "capability_inquiry",
    "presence_check",
    "help_opener",
})

FOLLOWUP_CATEGORIES = frozenset({
    "followup_citation",
    "followup_challenge",
    "followup_elaborate",
})

SOCIAL_PREFACE_STRIPPABLE = frozenset({
    "social_greeting",
    "social_checkin",
    "social_gratitude",
    "social_acknowledgment",
    "presence_check",
    "help_opener",
})

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+(?:'[A-Za-z]+)?|->|=>|[+\-*/=<>?!.,;:]")
_WORK_ID_RE = re.compile(r"\b(?:WORK|LOCAL|REF)-\d+\b", re.I)
_COMMAND_RE = re.compile(r"^\s*(/research|/pdf|/fetch|/archive|save as pdf:|research:|search the web for)\s+\S", re.I)
_EMAIL_OR_URL_RE = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
_ARITH_EXPR_RE = re.compile(r"\b\d+\s*(?:[+\-*/×÷]|plus|minus|times|multiplied by|divided by)\s*\d+\b", re.I)
_LOGIC_ARROW_RE = re.compile(r"->|→|\b(?:premises?|source|claim)\s*:", re.I)


@dataclass(frozen=True)
class Token:
    raw: str
    norm: str
    roles: frozenset[str]
    index: int


@dataclass(frozen=True)
class ConversationContext:
    turn_count: int = 0
    last_user: str = ""
    last_assistant: str = ""
    assistant_asked_checkin: bool = False
    assistant_asked_open: bool = False
    has_prior_evidence: bool = False
    has_prior_substantive: bool = False


@dataclass(frozen=True)
class ResponsePlan:
    strategy: str
    tone: str
    allow_web: bool
    allow_library: bool
    is_direct_social: bool
    prompt_directive: str = ""


@dataclass(frozen=True)
class Categorization:
    category: str
    family: str
    confidence: float
    payload: str
    original: str
    signals: tuple[str, ...] = ()
    scores: dict[str, float] = field(default_factory=dict)
    preface_category: str = ""
    preface_text: str = ""
    response_plan: ResponsePlan = field(default_factory=lambda: ResponsePlan(
        strategy="knowledge_prompt",
        tone="direct",
        allow_web=True,
        allow_library=True,
        is_direct_social=False,
    ))


# ---------------------------------------------------------------------------
# Tokenization & Ordered Sequence Helpers
# ---------------------------------------------------------------------------

def tokenize(text: str) -> list[Token]:
    """Tokenize into ordered normalized words, splitting contractions so word-order rules see aux verbs."""
    out: list[Token] = []
    idx = 0
    for m in _TOKEN_RE.finditer(text or ""):
        raw = m.group(0)
        if not re.match(r"^[A-Za-z0-9_]", raw):
            continue
        # Normalize curly apostrophes and split contractions: how's -> how, s; I'm -> i, m; don't -> don, t
        cleaned = raw.replace("’", "'").casefold()
        if "'" in cleaned:
            parts = [p for p in cleaned.split("'") if p]
            for part in parts:
                out.append(Token(raw=raw, norm=part, roles=WORD_TO_ROLES.get(part, frozenset()), index=idx))
                idx += 1
        else:
            # Handle merged contractions without apostrophe like im, whats, dont, cant
            split_map = {
                "im": ("i", "m"),
                "ive": ("i", "ve"),
                "whats": ("what", "s"),
                "whos": ("who", "s"),
                "hows": ("how", "s"),
                "thats": ("that", "s"),
                "cant": ("can", "not"),
                "dont": ("do", "not"),
                "doesnt": ("does", "not"),
                "isnt": ("is", "not"),
                "arent": ("are", "not"),
                "youre": ("you", "re"),
                "goodnight": ("good", "night"),
            }
            if cleaned in split_map:
                for part in split_map[cleaned]:
                    out.append(Token(raw=raw, norm=part, roles=WORD_TO_ROLES.get(part, frozenset()), index=idx))
                    idx += 1
            else:
                out.append(Token(raw=raw, norm=cleaned, roles=WORD_TO_ROLES.get(cleaned, frozenset()), index=idx))
                idx += 1
    return out


def _matches_spec(tok: Token, spec: str) -> bool:
    if "|" in spec:
        return any(_matches_spec(tok, part) for part in spec.split("|"))
    if spec.startswith("="):
        return tok.norm == spec[1:]
    return spec in tok.roles


def has_order(tokens: Sequence[Token], *specs: str, max_gap: int = 4) -> tuple[bool, int, int]:
    """Check if tokens satisfy an ordered grammatical sequence with bounded inter-token gaps."""
    if not specs or not tokens:
        return False, -1, -1
    n = len(tokens)
    for start in range(n):
        if not _matches_spec(tokens[start], specs[0]):
            continue
        cur = start
        ok = True
        for spec in specs[1:]:
            found = -1
            limit = min(n, cur + 1 + max_gap)
            for nxt in range(cur + 1, limit):
                if _matches_spec(tokens[nxt], spec):
                    found = nxt
                    break
            if found < 0:
                ok = False
                break
            cur = found
        if ok:
            return True, start, cur
    return False, -1, -1


def has_preceding_negation(tokens: Sequence[Token], pos: int, window: int = 3) -> bool:
    """Return True if a negation token precedes position `pos` within `window` tokens."""
    lo = max(0, pos - window)
    return any("NEGATION" in tokens[i].roles for i in range(lo, pos))


def non_social_content_ratio(tokens: Sequence[Token]) -> tuple[int, float]:
    """Count tokens that carry non-social substantive meaning (excluding social/grammatical glue)."""
    social_roles = {
        "VOCATIVE", "SALUTATION", "TIME_GREETING", "TIME_WORD", "AUX_BE",
        "AUX_DO", "AUX_HAVE", "MODAL", "SECOND_PERSON", "FIRST_PERSON",
        "WELLBEING_VERB", "WELLBEING_NOUN", "MOOD_POS", "MOOD_NEG",
        "GRATITUDE", "FAREWELL", "ACK", "NEGATION", "PRESENCE",
        "SOCIAL_FILLER", "INTERROGATIVE", "DEICTIC",
    }
    substantive = 0
    for tok in tokens:
        if not (tok.roles & social_roles) and len(tok.norm) > 1:
            substantive += 1
    ratio = substantive / max(1, len(tokens))
    return substantive, ratio


# ---------------------------------------------------------------------------
# Conversation Context Extraction
# ---------------------------------------------------------------------------

def build_context(turns: Sequence[tuple[str, str]] = ()) -> ConversationContext:
    if not turns:
        return ConversationContext()
    last_u, last_a = turns[-1][0], turns[-1][1]
    last_a_low = (last_a or "").casefold()
    asked_checkin = bool(re.search(
        r"\b(?:how are you|how's your day|how is your day|how have you been|what's going on|what’s going on)\b",
        last_a_low,
    ))
    asked_open = "?" in last_a_low
    has_evidence = any(
        ("[WORK-" in a or "[LOCAL-" in a or "[REF-" in a or " · paragraph " in a or "https://" in a)
        for _, a in turns
    )
    has_substantive = any(len((q or "").split()) >= 2 and not _quick_is_greeting_only(q) for q, _ in turns)
    return ConversationContext(
        turn_count=len(turns),
        last_user=last_u,
        last_assistant=last_a,
        assistant_asked_checkin=asked_checkin,
        assistant_asked_open=asked_open,
        has_prior_evidence=has_evidence,
        has_prior_substantive=has_substantive,
    )


def _quick_is_greeting_only(text: str) -> bool:
    toks = tokenize(text)
    if not toks or len(toks) > 4:
        return False
    allowed = {"SALUTATION", "VOCATIVE", "TIME_GREETING", "TIME_WORD", "SOCIAL_FILLER", "PRESENCE"}
    has_greet = any(bool(t.roles & {"SALUTATION", "TIME_GREETING"}) for t in toks)
    return has_greet and all(bool(t.roles & allowed) for t in toks)


# ---------------------------------------------------------------------------
# Clause Splitting (separates social openings from substantive payloads)
# ---------------------------------------------------------------------------

_SOCIAL_TO_TASK_TRANSITION = re.compile(
    r"(?:[?!.;—]+|,\s*(?=(?:can you|could you|would you|will you|what |why |how |who |where |when |"
    r"please |explain |look up|research |calculate |compute |write |draft |rewrite |summarize |"
    r"quote |cite |debug |fix |show |tell |compare |source:|premises:|/|how about|what about|and you)))\s*",
    re.I,
)

_CONJUNCTION_TASK_SPLIT = re.compile(
    r"\s+(?:and|but|also|so|now)\s+(?=(?:can you|could you|would you|what (?:is|are|was|were|does|do)|"
    r"why (?:is|are|does|do)|how (?:does|do|to|can)|explain |look up|research |calculate |write |draft |"
    r"rewrite |debug |quote |cite |/))",
    re.I,
)


_LEADING_GREETING_SEP = re.compile(r"^([^?!.,;—\n]{1,40}?)(?:\s*[?!.,;—]+\s+|\s+-\s+)(.+)$", re.S)


# Candidate boundaries only. A task word in quoted material, an existing
# request or an unfinished check-in is not enough to discard the prefix.
_TASK_START = re.compile(
    r"(?:\s*[,;!?—.]+\s*|\s+)(?:(?:and|but|also|so|now)\s+)?"
    r"(?=(?:what|why|where|when|who|which|how|can|could|would|will|please|"
    r"explain|compare|tell|show|look up|research|calculate|compute|write|draft|"
    r"rewrite|translate|summarize|quote|cite|fix|debug|source|premises)\b|/|\d)", re.I)
_TASK_COMPLEMENT = re.compile(
    r"\b(?:going to|trying to|supposed to|able to|(?:doing|do|fix|handle|solve|make) (?:it|that|this)|"
    r"(?:feeling|think|feel) about|(?:up|going on|new) (?:with|in|about|for) (?!you\b))\b")
_INCOMPLETE = re.compile(
    r"(?:what|who|where|when|how|which|why)(?: (?:is|are|do|does|can|the|a|an))*"
    r"|(?:can|could|will|would) you(?: please)?|(?:explain|describe|compare|define|summarize)(?: (?:it|that|this))?")


def _inline_preface(text, ctx):
    # Bound work on long pasted documents. Keep the original suffix verbatim.
    choice = None
    for match in _TASK_START.finditer(text, 0, 180):
        head = text[:match.start()].strip()
        if not head or any(c in head for c in '"“”\x60:/=0123456789'):
            continue
        if re.search(r"(?i)\b(?:what|how|when|why|who|where|which|can|will|could|would)(?: (?:is|are|you please|you|do|does))?$", head) and not re.search(r"(?i)\bhow (?:are )?you$", head):
            continue
        scores, _ = _score_clause(head, ctx)
        category, _ = _best_category(scores)
        if category in SOCIAL_PREFACE_STRIPPABLE:
            tail = text[match.end():].strip()
            choice = head, tail
            # Only keep peeling if the next clause itself starts socially.
            if not re.match(r"(?i)^(?:how|what|can|could|would|will)\b", tail):
                break
            next_clause = _TASK_START.split(tail[:180], maxsplit=1)[0]
            next_scores, _ = _score_clause(next_clause, ctx)
            if _best_category(next_scores)[0] not in SOCIAL_PREFACE_STRIPPABLE:
                break
    return choice


def split_clauses(text: str) -> list[str]:
    """Split input into ordered clauses while keeping logic/source blocks and commands intact."""
    s = (text or "").strip()
    if not s:
        return []
    # Peel a leading salutation/vocative preface even before logic arrows or /commands
    # e.g., "Hi, A -> B; B; therefore A" or "Hey Ike, /research inflation"
    m_lead = _LEADING_GREETING_SEP.match(s)
    if m_lead:
        lead_head, lead_tail = m_lead.group(1).strip(), m_lead.group(2).strip()
        if lead_tail and _quick_is_greeting_only(lead_head):
            if _COMMAND_RE.match(lead_tail) or _LOGIC_ARROW_RE.search(lead_tail):
                return [lead_head, lead_tail]
            return [lead_head, *split_clauses(lead_tail)]
    # Do not shatter explicit commands or structured Source:/Premises: blocks
    if _COMMAND_RE.match(s) or _LOGIC_ARROW_RE.search(s):
        return [s]

    # First check leading salutation prefix like "Hey Ike, ..." or "Hi there! ..."
    # Split on clear punctuation / clause transitions
    parts: list[str] = []
    pos = 0
    for m in _SOCIAL_TO_TASK_TRANSITION.finditer(s):
        seg = s[pos:m.end()].strip()
        if seg:
            parts.append(seg)
        pos = m.end()
    tail = s[pos:].strip()
    if tail:
        parts.append(tail)

    # Also check inline social-to-task conjunction split if still single clause
    if len(parts) == 1:
        m = _CONJUNCTION_TASK_SPLIT.search(parts[0])
        if m:
            left = parts[0][:m.start()].strip()
            right = parts[0][m.end():].strip()
            if left and right:
                return [left, right]

    # Also split bare leading salutation + space before a non-vocative task ("Hi what is 2+2" / "Hey can you help me with python")
    if len(parts) == 1:
        toks = tokenize(parts[0])
        if len(toks) >= 3 and ("SALUTATION" in toks[0].roles or (toks[0].norm == "good" and "TIME_GREETING" in toks[1].roles)):
            cut = 2 if (toks[0].norm == "good" and "TIME_GREETING" in toks[1].roles) else 1
            while cut < len(toks) and ("VOCATIVE" in toks[cut].roles or toks[cut].norm == "there"):
                cut += 1
            if cut < len(toks):
                # Re-slice raw string cleanly right before toks[cut]
                pattern = r"^\s*(?:good\s+(?:morning|afternoon|evening)|[A-Za-z]+)(?:[\s,!-]+(?:there|ike|buddy|pal|friend|man|dude|bro|boss|chief|mate|sir|folks|everyone|guys|partner))*[\s,!.:—-]+"
                m = re.match(pattern, parts[0], re.I)
                if m and m.end() < len(parts[0]):
                    lead = parts[0][:m.end()].strip(" ,!-")
                    rest = parts[0][m.end():].strip()
                    if lead and rest:
                        return [lead, rest]

    return [p for p in parts if p]


# ---------------------------------------------------------------------------
# Clause Scoring Engine (Word-Order + Context)
# ---------------------------------------------------------------------------

def _score_clause(clause: str, ctx: ConversationContext) -> tuple[dict[str, float], list[str]]:
    tokens = tokenize(clause)
    scores: dict[str, float] = {}
    signals: list[str] = []

    def add(cat: str, pts: float, sig: str) -> None:
        scores[cat] = scores.get(cat, 0.0) + pts
        signals.append(f"{cat}:{sig}")

    if not tokens:
        add("general_statement", 1.0, "empty")
        return scores, signals

    n = len(tokens)
    substantive_count, sub_ratio = non_social_content_ratio(tokens)
    meta_roles = {"HELP_NOUN", "CAPABILITY", "IDENTITY_NOUN", "ELABORATE", "CHALLENGE", "CITATION"}
    domain_count = sum(1 for t in tokens if len(t.norm) > 1 and not (t.roles & (meta_roles | {"VOCATIVE", "SALUTATION", "TIME_GREETING", "TIME_WORD", "AUX_BE", "AUX_DO", "AUX_HAVE", "MODAL", "SECOND_PERSON", "FIRST_PERSON", "WELLBEING_VERB", "WELLBEING_NOUN", "MOOD_POS", "MOOD_NEG", "GRATITUDE", "FAREWELL", "ACK", "NEGATION", "PRESENCE", "SOCIAL_FILLER", "INTERROGATIVE", "DEICTIC"})))
    is_negated_head = len(tokens) >= 2 and "NEGATION" in tokens[1].roles
    is_question = "?" in clause or (not is_negated_head and tokens[0].norm in {"how", "what", "who", "why", "where", "when", "which", "is", "are", "can", "could", "would", "do", "does", "did"})

    # 1. Explicit commands (/research, /fetch, /archive, research:, search the web for)
    if _COMMAND_RE.match(clause):
        add("command_research", 12.0, "explicit_command")

    # 2. Logic / formal deduction / Source:... Claim:...
    if _LOGIC_ARROW_RE.search(clause):
        add("logic_verification", 11.0, "structured_logic_syntax")
    ok, _, _ = has_order(tokens, "LOGIC", "LOGIC", max_gap=12)
    if ok:
        add("logic_verification", 7.0, "order:logic+logic")
    ok, _, _ = has_order(tokens, "=if", "=then", max_gap=10)
    if ok and any(t.norm in {"therefore", "claim", "conclude"} for t in tokens):
        add("logic_verification", 9.0, "order:if+then+therefore")

    # 3. Calculation / arithmetic
    if _ARITH_EXPR_RE.search(clause):
        add("calculation", 10.5, "order:num+op+num")
    ok, _, _ = has_order(tokens, "MATH", "MATH", max_gap=5)
    if ok and any(t.norm.isdigit() for t in tokens):
        add("calculation", 8.5, "order:math+digits")
    if any(t.norm in {"calculate", "compute", "solve"} for t in tokens[:3]) and any(t.norm.isdigit() for t in tokens):
        add("calculation", 7.5, "head:calc_verb+digit")

    # 4. Library / manuscript excerpt requests
    if _WORK_ID_RE.search(clause):
        add("library_excerpt", 10.0, "work_id_token")
    ok, _, _ = has_order(tokens, "=quote|=cite|=excerpt", "CITATION|VOCATIVE", max_gap=4)
    if ok or (tokens[0].norm in {"quote", "cite", "excerpt"} and n >= 2):
        add("library_excerpt", 8.0, "head:quote_or_cite")

    # 5. Coding & Technical tasks (word-order: action verb or question + coding tokens)
    code_hits = [t for t in tokens if "CODING" in t.roles]
    if code_hits:
        pts = 4.5 + min(4.5, 1.8 * len(code_hits))
        if tokens[0].norm in {"write", "debug", "fix", "refactor", "build", "create", "explain", "implement", "convert", "parse", "run", "test"}:
            pts += 2.5
            signals.append("coding_technical:head:action+code")
        add("coding_technical", pts, f"code_tokens({len(code_hits)})")

    # 6. Writing & Editing tasks (word-order: writing verb near head + writing artifact, NOT coding)
    write_hits = [t for t in tokens if "WRITING" in t.roles]
    if write_hits and not code_hits:
        ok_w, _, _ = has_order(tokens, "=write|=draft|=rewrite|=edit|=polish|=proofread|=summarize|=paraphrase|=rephrase|=shorten|=condense", "WRITING|SOCIAL_FILLER|DEICTIC", max_gap=5)
        if ok_w or tokens[0].norm in {"write", "draft", "rewrite", "edit", "proofread", "polish", "summarize", "paraphrase", "rephrase"}:
            add("writing_editing", 7.5 + min(2.5, len(write_hits)), "order:write_verb+artifact")
        elif len(write_hits) >= 2:
            add("writing_editing", 5.5, "multi_writing_tokens")

    # 7. Contextual Follow-ups (ONLY strongly weighted when conversation turns exist!)
    has_ctx = ctx.turn_count > 0
    if has_ctx:
        # 7a. Follow-up citation ("where did you get that?", "show me your sources", "citations?")
        ok_where_src, _, _ = has_order(tokens, "=where", "AUX_DO|AUX_BE", "SECOND_PERSON|DEICTIC", max_gap=3)
        if ok_where_src and any(t.norm in {"get", "got", "find", "found", "come", "came", "from", "source", "sources"} for t in tokens):
            add("followup_citation", 9.5, "order:where+aux+you+get+ctx")
        elif n <= 7 and any(t.norm in {"source", "sources", "citation", "citations", "cite", "evidence", "references"} for t in tokens):
            if not _WORK_ID_RE.search(clause) and substantive_count <= 2:
                add("followup_citation", 8.5 + (1.5 if ctx.has_prior_evidence else 0.0), "short_citation_request+ctx")

        # 7b. Follow-up challenge / relevance objection
        # e.g., "how is that related to my question?", "that doesn't follow", "i disagree", "that's irrelevant", "prove it"
        ok_rel, _, _ = has_order(tokens, "=how|=why|=what", "DEICTIC", "CHALLENGE", max_gap=5)
        ok_rel_rev, _, _ = has_order(tokens, "=how|=why|=what", "CHALLENGE", "DEICTIC|HELP_NOUN|=asked", max_gap=6)
        ok_rel2, _, _ = has_order(tokens, "DEICTIC", "AUX_BE|AUX_DO|NEGATION", "CHALLENGE", max_gap=4)
        ok_have_to_do, _, _ = has_order(tokens, "=what|=how", "DEICTIC", "=have|=got", "=do", "=with", max_gap=3)
        ok_disagree, _, _ = has_order(tokens, "FIRST_PERSON", "CHALLENGE", max_gap=3)
        ok_not_follow, _, _ = has_order(tokens, "DEICTIC", "NEGATION", "=follow|=sense|=connect|=relate", max_gap=4)
        if ok_rel or ok_rel_rev or ok_rel2 or ok_have_to_do or ok_not_follow:
            add("followup_challenge", 9.6, "order:deictic+challenge+ctx")
        elif ok_disagree or (n <= 6 and any(t.norm in {"disagree", "irrelevant", "unrelated", "prove"} for t in tokens)):
            add("followup_challenge", 8.5, "order:disagree_or_prove+ctx")
        elif re.fullmatch(r"(?:are you (?:really )?sure(?: about (?:this|that))?|"
                          r"(?:you|that|this) (?:are|re|is|s) (?:wrong|incorrect)|"
                          r"why should i believe (?:you|that|this))", " ".join(t.norm for t in tokens)):
            add("followup_challenge", 7.8, "order:doubt_prior_turn+ctx")

        # 7c. Follow-up elaboration ("tell me more", "go on", "why?", "how so?", "can you break that down?")
        ok_tell_more, _, _ = has_order(tokens, "=tell|=give|=say", "ELABORATE", max_gap=3)
        ok_break_down, _, _ = has_order(tokens, "=break|=walk", "DEICTIC|FIRST_PERSON", "=down|=through", max_gap=3)
        ok_what_mean, _, _ = has_order(tokens, "=what", "AUX_DO", "SECOND_PERSON", "=mean", max_gap=2)
        ok_go_on, _, _ = has_order(tokens, "=go", "=on", max_gap=1)
        if (ok_tell_more or ok_break_down or ok_what_mean or ok_go_on) and domain_count <= 1:
            add("followup_elaborate", 8.8, "order:elaborate_phrase+ctx")
        elif n <= 6 and domain_count == 0 and (
            any(t.norm in {"elaborate", "expand", "continue", "clarify", "unpack", "why", "details"} for t in tokens)
            or (tokens[0].norm == "how" and n <= 4 and any(t.norm in {"so", "work", "that", "it"} for t in tokens[1:]))
            or (tokens[0].norm == "explain" and (n == 1 or any(t.roles & {"DEICTIC", "ELABORATE"} for t in tokens[1:])))
        ):
            add("followup_elaborate", 8.4, "short_elaborate+ctx")

    # 8. Social & Conversational Categories (purely ordered grammatical + context rules!)
    # Penalty if the clause is loaded with non-social domain nouns (prevents false social hits)
    social_domain_penalty = 0.0
    if substantive_count >= 2:
        social_domain_penalty = min(8.0, 2.8 * substantive_count)
    elif substantive_count == 1 and n >= 5:
        social_domain_penalty = 1.5

    # 8a. Greeting (salutation or good + morning/afternoon/evening)
    has_sal = any("SALUTATION" in t.roles for t in tokens[:3])
    ok_good_tod, _, _ = has_order(tokens[:4], "=good", "TIME_GREETING", max_gap=1)
    bare_tod = (n <= 3 and "TIME_GREETING" in tokens[0].roles)
    if (has_sal or ok_good_tod or bare_tod) and substantive_count == 0 and n <= 5:
        add("social_greeting", 7.8, "order:salutation_only")
    elif (has_sal or ok_good_tod) and substantive_count == 0:
        add("social_greeting", 5.5, "order:salutation_with_social_tail")

    # 8b. Social check-in ("how are you", "how's your day going", "hope things are going smoothly", "what's up", "and you?")
    ok_how_you, _, _ = has_order(tokens, "=how", "AUX_BE|AUX_HAVE|SECOND_PERSON", "SECOND_PERSON|WELLBEING_VERB|WELLBEING_NOUN", max_gap=3)
    ok_how_things, _, _ = has_order(tokens, "=how", "AUX_BE", "WELLBEING_NOUN", max_gap=3)
    ok_what_up, _, _ = has_order(tokens, "=what", "AUX_BE", "=up|=new|=going", max_gap=2)
    ok_hope_well, _, _ = has_order(tokens, "=hope", "SECOND_PERSON|WELLBEING_NOUN", "WELLBEING_VERB|MOOD_POS", max_gap=4)
    ok_you_good, _, _ = has_order(tokens, "SECOND_PERSON", "MOOD_POS|WELLBEING_VERB", max_gap=2)
    if ok_how_you or ok_how_things or ok_what_up or ok_hope_well or (ok_you_good and n <= 5 and is_question) or (n <= 2 and tokens[0].norm == "sup"):
        pts = 9.2 - social_domain_penalty
        if pts > 0:
            add("social_checkin", pts, "order:checkin_structure")
    # Reciprocal check-in in context ("and you?", "how about you?", "what about you?", "same to you")
    if ctx.assistant_asked_checkin or (ctx.turn_count > 0 and "how are you" in ctx.last_assistant.casefold()):
        ok_recip, _, _ = has_order(tokens, "=and|=how|=what|=about", "SECOND_PERSON", max_gap=2)
        if ok_recip and n <= 5 and substantive_count == 0:
            add("social_checkin", 9.6, "ctx:reciprocal_checkin")

    # 8c. Mood reply (positive / negative) — word-order + negation polarity + context boost!
    # Look for first-person / elliptical wellbeing state
    mood_pos_idx = [t.index for t in tokens if "MOOD_POS" in t.roles and t.norm != "good" or (t.norm == "good" and not ok_good_tod)]
    mood_neg_idx = [t.index for t in tokens if "MOOD_NEG" in t.roles]
    has_fp_state = (
        has_order(tokens, "FIRST_PERSON", "AUX_BE|WELLBEING_VERB|AUX_HAVE", max_gap=3)[0]
        or has_order(tokens, "=doing|=feeling|=hanging", "MOOD_POS|MOOD_NEG|SOCIAL_FILLER", max_gap=3)[0]
        or has_order(tokens, "FIRST_PERSON", "WELLBEING_NOUN", "AUX_BE", max_gap=3)[0]
        or (n <= 5 and ctx.assistant_asked_checkin)
    )
    if (mood_pos_idx or mood_neg_idx) and not is_question and (has_fp_state or ctx.assistant_asked_checkin) and substantive_count <= 1:
        ctx_bonus = 3.2 if ctx.assistant_asked_checkin else 0.0
        # Check negation polarity in word order!
        for idx in mood_neg_idx:
            if has_preceding_negation(tokens, idx):
                # e.g. "not bad", "can't complain" -> positive!
                add("social_mood_positive", 6.8 + ctx_bonus - social_domain_penalty, "order:neg+mood_neg=>pos")
            else:
                add("social_mood_negative", 7.2 + ctx_bonus - social_domain_penalty, "order:state+mood_neg")
        for idx in mood_pos_idx:
            if tokens[idx].norm == "complain":
                if has_preceding_negation(tokens, idx, window=4):
                    add("social_mood_positive", 7.0 + ctx_bonus - social_domain_penalty, "order:cant+complain=>pos")
                continue
            if has_preceding_negation(tokens, idx):
                # e.g. "not great", "not doing well" -> negative!
                add("social_mood_negative", 7.4 + ctx_bonus - social_domain_penalty, "order:neg+mood_pos=>neg")
            else:
                add("social_mood_positive", 6.8 + ctx_bonus - social_domain_penalty, "order:state+mood_pos")

    # 8d. Gratitude ("thanks", "thank you so much", "appreciate your help")
    if any("GRATITUDE" in t.roles for t in tokens) and not is_question and substantive_count <= 2 and domain_count == 0 and n <= 10:
        pts = 9.0 - social_domain_penalty
        if pts > 0:
            add("social_gratitude", pts, "token:gratitude")

    # 8e. Farewell ("goodbye", "good night", "see you later", "catch you next week", "heading out")
    ok_see_later, _, _ = has_order(tokens, "=see|=catch|=talk", "SECOND_PERSON", "FAREWELL|TIME_WORD", max_gap=3)
    ok_good_night, _, _ = has_order(tokens, "=good", "=night", max_gap=1)
    ok_take_care, _, _ = has_order(tokens, "=take", "=care", max_gap=1)
    has_bye = any(t.norm in {"bye", "goodbye", "farewell", "cya"} for t in tokens)
    if (has_bye or ok_see_later or ok_good_night or ok_take_care) and domain_count == 0:
        add("social_farewell", 9.6 - social_domain_penalty, "order:farewell")

    # 8f. Identity inquiry ("who are you?", "what's your name?", "what are you?")
    ok_who_you, _, _ = has_order(tokens, "=who", "AUX_BE", "SECOND_PERSON", max_gap=2)
    ok_what_name, _, _ = has_order(tokens, "=what", "AUX_BE", "SECOND_PERSON", "IDENTITY_NOUN", max_gap=2)
    ok_what_you, _, _ = has_order(tokens, "=what", "AUX_BE", "SECOND_PERSON", max_gap=2)
    if (ok_who_you or ok_what_name or (ok_what_you and n <= 4)) and domain_count == 0:
        add("identity_inquiry", 9.5, "order:who/what+be+you/name")

    # 8g. Capability inquiry ("what can you do?", "how can you help me?", "what are you capable of?")
    ok_cap1, _, _ = has_order(tokens, "=what|=how", "MODAL|AUX_DO|AUX_BE", "SECOND_PERSON", "CAPABILITY", max_gap=3)
    ok_cap2, _, _ = has_order(tokens, "=what", "CAPABILITY", "MODAL|AUX_DO", "SECOND_PERSON", max_gap=4)
    if (ok_cap1 or ok_cap2) and domain_count == 0 and not code_hits and not write_hits:
        add("capability_inquiry", 9.4, "order:what/how+aux+you+capability")

    # 8h. Presence check ("are you there?", "you awake?", "can you hear me?", "you online?")
    ok_pres1, _, _ = has_order(tokens, "AUX_BE|MODAL", "SECOND_PERSON", "PRESENCE", max_gap=2)
    ok_pres2, _, _ = has_order(tokens, "SECOND_PERSON", "PRESENCE", max_gap=2)
    if (ok_pres1 or (ok_pres2 and n <= 4)) and substantive_count == 0:
        add("presence_check", 9.1, "order:aux+you+presence")

    # 8i. Help opener ("can I ask you a question?", "got a minute?", "mind if I pick your brain?")
    ok_ask_q, _, _ = has_order(tokens, "MODAL|AUX_HAVE", "FIRST_PERSON|SECOND_PERSON", "HELP_NOUN|=ask|=pick", max_gap=3)
    ok_got_min, _, _ = has_order(tokens, "AUX_HAVE|=got", "HELP_NOUN", max_gap=3)
    ok_need_help, _, _ = has_order(tokens, "FIRST_PERSON", "=need|=want", "HELP_NOUN", max_gap=3)
    ok_pick_brain, _, _ = has_order(tokens, "=pick|=ask", "SECOND_PERSON", "HELP_NOUN", max_gap=3)
    if (ok_ask_q or ok_got_min or ok_need_help or ok_pick_brain) and domain_count <= 1 and not code_hits and not write_hits:
        add("help_opener", 9.0, "order:help_opener")

    # 8j. Contextual Acknowledgment ("ok", "got it", "makes sense", "sounds good", "fair enough", "that clears it up")
    if has_ctx and not is_question and n <= 8 and domain_count == 0:
        ack_count = sum(1 for t in tokens if "ACK" in t.roles)
        if ack_count >= 1 and not any("NEGATION" in t.roles for t in tokens):
            add("social_acknowledgment", 7.6, "ctx:short_acknowledgment")

    # 9. Web Research vs Knowledge Question vs General Statement
    has_privacy = any("PRIVACY" in t.roles for t in tokens) or bool(_EMAIL_OR_URL_RE.search(clause))
    has_current = any("CURRENT" in t.roles for t in tokens)
    ok_lookup, _, _ = has_order(tokens[:4], "RESEARCH", max_gap=2)
    if not has_privacy and not code_hits and not write_hits:
        if ok_lookup and substantive_count >= 1:
            add("web_research", 7.8, "head:research_verb+subject")
        elif has_current and (is_question or ok_lookup):
            add("web_research", 8.4, "temporal_current+query")

    is_explain_imperative = tokens[0].norm in {
        "explain", "describe", "define", "compare", "contrast", "list", "tell", "show", "outline", "give",
    }
    if is_question and substantive_count >= 1:
        add("knowledge_question", 5.8 + min(2.0, 0.5 * substantive_count), "interrogative+content")
    elif is_explain_imperative and substantive_count >= 1:
        add("knowledge_question", 5.4, "imperative:explain+content")
    else:
        add("general_statement", 2.0 + min(2.0, 0.3 * substantive_count), "declarative_statement")

    # A predicate or topic following a social-looking subject changes the
    # function of the clause. Do not let a check-in outvote the actual request.
    normalized = " ".join(t.norm for t in tokens)
    if is_question and (domain_count or _TASK_COMPLEMENT.search(normalized)) and not (
            "help_opener" in scores and re.search(r"\bask (?:you )?(?:something|a question)$", normalized)):
        for label in ("social_checkin", "help_opener", "capability_inquiry", "identity_inquiry"):
            scores.pop(label, None)
        scores.setdefault("knowledge_question", 5.8)
    if (_INCOMPLETE.fullmatch(normalized) and not scores.keys() & SOCIAL_CATEGORIES
            and not (has_ctx and (normalized == "why" or normalized.endswith((" this", " that", " it"))))):
        add("clarification", 10, "missing_question_object")
    if not ctx.has_prior_substantive and re.fullmatch(
            r"how (?:are you|is it|do you) (?:going to )?(?:fix|solve|handle|do|doing|change|repair) (?:it|this|that)", normalized):
        add("clarification", 12, "missing_referent")
    if not has_ctx and normalized in {"elaborate", "expand", "continue", "tell me more", "go on"}:
        add("clarification", 10, "missing_previous_turn")
    if tokens[0].norm in {"translate", "reformat", "condense"}:
        add("writing_editing", 10, "transformation_request")
    if re.match(r"^(?:i (?:want|need) to know|i wonder|tell me about|i was wondering)\b", normalized):
        add("knowledge_question", 7, "indirect_request")
    if tokens[0].norm in {"discuss", "analyze", "analyse", "evaluate", "teach", "verify", "prove", "solve"}:
        add("knowledge_question", 5, "task_verb")

    return scores, signals


def _best_category(scores: dict[str, float]) -> tuple[str, float]:
    if not scores:
        return "general_statement", 0.5
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    top_cat, top_val = ranked[0]
    second_val = ranked[1][1] if len(ranked) > 1 else 0.0
    # Soft normalized confidence reflecting absolute strength and margin over runner-up
    margin = max(0.0, top_val - second_val)
    conf = min(0.99, round(0.45 + min(0.35, top_val / 28.0) + min(0.19, margin / 15.0), 3))
    return top_cat, conf


# ---------------------------------------------------------------------------
# Response Plan & Family Mapping
# ---------------------------------------------------------------------------

def _family_for(category: str) -> str:
    if category in SOCIAL_CATEGORIES:
        return "social"
    if category in FOLLOWUP_CATEGORIES:
        return "followup"
    if category in {"logic_verification", "calculation"}:
        return "analytical"
    if category in {"command_research", "web_research", "library_excerpt"}:
        return "research"
    if category == "coding_technical":
        return "technical"
    if category == "writing_editing":
        return "creative"
    return "general"


def _response_plan_for(category: str) -> ResponsePlan:
    if category in {"general_statement", "clarification"}:
        return ResponsePlan("clarify", "conversational", False, False, False)
    if category in SOCIAL_CATEGORIES:
        return ResponsePlan(
            strategy="direct_social",
            tone="warm_direct",
            allow_web=False,
            allow_library=False,
            is_direct_social=True,
        )
    if category in FOLLOWUP_CATEGORIES:
        return ResponsePlan(
            strategy="followup_memory",
            tone="grounded",
            allow_web=True,
            allow_library=True,
            is_direct_social=False,
        )
    if category == "command_research":
        return ResponsePlan(
            strategy="web_research",
            tone="attributed",
            allow_web=True,
            allow_library=False,
            is_direct_social=False,
        )
    if category == "logic_verification":
        return ResponsePlan(
            strategy="logic_engine",
            tone="rigorous",
            allow_web=False,
            allow_library=True,
            is_direct_social=False,
        )
    if category == "calculation":
        return ResponsePlan(
            strategy="math_engine",
            tone="exact",
            allow_web=False,
            allow_library=False,
            is_direct_social=False,
        )
    if category == "library_excerpt":
        return ResponsePlan(
            strategy="library_evidence",
            tone="verbatim",
            allow_web=False,
            allow_library=True,
            is_direct_social=False,
        )
    if category == "coding_technical":
        return ResponsePlan(
            strategy="technical_prompt",
            tone="precise_technical",
            allow_web=False,
            allow_library=False,
            is_direct_social=False,
            prompt_directive="Answer directly with accurate, runnable code or concrete technical steps.",
        )
    if category == "writing_editing":
        return ResponsePlan(
            strategy="writing_prompt",
            tone="clear_editorial",
            allow_web=False,
            allow_library=False,
            is_direct_social=False,
            prompt_directive="Respond with clean, direct prose matching the requested format.",
        )
    if category == "web_research":
        return ResponsePlan(
            strategy="web_research",
            tone="attributed",
            allow_web=True,
            allow_library=True,
            is_direct_social=False,
        )
    return ResponsePlan(
        strategy="knowledge_prompt",
        tone="direct",
        allow_web=True,
        allow_library=True,
        is_direct_social=False,
    )


# ---------------------------------------------------------------------------
# Public Entry Point: categorize() + generate_social_response()
# ---------------------------------------------------------------------------

def categorize(text: str, turns: Sequence[tuple[str, str]] = ()) -> Categorization:
    """Classify ANY user input using clause structure, ordered grammatical roles, and conversation context."""
    original = (text or "").strip()
    ctx = build_context(turns)
    inline = None if _COMMAND_RE.match(original) else _inline_preface(original, ctx)
    clauses = list(inline) if inline else split_clauses(original)
    if not clauses:
        plan = _response_plan_for("general_statement")
        return Categorization(
            category="general_statement",
            family="general",
            confidence=0.5,
            payload="",
            original=original,
            response_plan=plan,
        )

    # Evaluate each clause in order
    evaluated = []
    for cl in clauses:
        sc, sigs = _score_clause(cl, ctx)
        cat, conf = _best_category(sc)
        evaluated.append((cl, cat, conf, sc, sigs))

    # Strip leading social preface clauses if a substantive clause follows!
    # e.g., "Good morning Ike! How are you? What is 17 times 19?" -> preface=social_checkin, payload="What is 17 times 19?"
    preface_cat = ""
    preface_parts: list[str] = []
    first_substantive = 0
    while first_substantive < len(evaluated) - 1 and evaluated[first_substantive][1] in SOCIAL_PREFACE_STRIPPABLE:
        preface_parts.append(evaluated[first_substantive][0])
        preface_cat = evaluated[first_substantive][1]
        first_substantive += 1

    remaining = evaluated[first_substantive:]
    if len(remaining) == 1:
        payload, best_cat, conf, sc, sigs = remaining[0]
        if preface_parts:
            sigs = [*sigs, f"clause:preface_stripped({preface_cat})"]
    else:
        # Check if all remaining clauses are social (e.g. "Good morning! How's your day going?" or "Thanks! Catch you later")
        if all(item[1] in SOCIAL_CATEGORIES for item in remaining):
            # Priority order among multiple social acts in one turn:
            # farewell > mood > identity/capability/presence/help > checkin > gratitude > greeting > ack
            social_priority = {
                "social_farewell": 9,
                "social_mood_negative": 8,
                "social_mood_positive": 8,
                "identity_inquiry": 7,
                "capability_inquiry": 7,
                "presence_check": 6,
                "help_opener": 6,
                "social_checkin": 5,
                "social_gratitude": 4,
                "social_greeting": 3,
                "social_acknowledgment": 2,
            }
            winner = max(remaining, key=lambda x: (social_priority.get(x[1], 1), x[2]))
            payload = " ".join(x[0] for x in remaining).strip()
            best_cat, conf, sc, sigs = winner[1], winner[2], winner[3], list(winner[4])
        else:
            start = 0
            for part in preface_parts:
                start = original.index(part, start) + len(part)
            payload = original[start:].lstrip(" ,;!?—.") if start else original
            sc, sigs = _score_clause(payload, ctx)
            best_cat, conf = _best_category(sc)
            if preface_parts:
                sigs.append(f"clause:preface_stripped({preface_cat})")

    top_scores = dict(sorted(sc.items(), key=lambda kv: -kv[1])[:4])
    return Categorization(
        category=best_cat,
        family=_family_for(best_cat),
        confidence=conf,
        payload=payload,
        original=original,
        signals=tuple(sigs),
        scores=top_scores,
        preface_category=preface_cat,
        preface_text=" ".join(preface_parts).strip(),
        response_plan=_response_plan_for(best_cat),
    )


def generate_social_response(cat: Categorization, turns: Sequence[tuple[str, str]] = ()) -> str | None:
    """Produce a natural, context-aware reply for social/conversational categories."""
    if cat.response_plan.strategy == "clarify":
        if re.match(r"(?i)^(?:i(?:['’]m| am| just| got| have| had| feel| was)|my |we )", cat.payload):
            return "Tell me more. How’s that going for you?"
        if "clarification:missing_referent" in cat.signals:
            return "Which problem are you referring to?"
        if re.search(r"(?i)\bhelp (?:me )?with\b", cat.payload):
            return "Sure. What are you trying to do, and where are you getting stuck?"
        if "clarification:missing_previous_turn" in cat.signals:
            return "Which point would you like me to expand on?"
        if cat.category == "clarification":
            return "What would you like me to explain?"
        return "What would you like to know or do with that?"
    if not cat.response_plan.is_direct_social:
        return None
    ctx = build_context(turns)
    low = cat.original.casefold()
    c = cat.category

    if c == "social_greeting":
        tod = re.search(r"\b(morning|afternoon|evening)\b", low)
        if tod:
            return f"Good {tod.group(1)}. How are you doing?"
        if ctx.turn_count > 0:
            return "Hey, good to see you. What’s on your mind?"
        return "Hi! I'm IKE. What's on your mind?"

    if c == "social_checkin":
        if ctx.assistant_asked_checkin:
            return "Still doing well, thanks. What’s on your mind?"
        tod = re.search(r"\b(morning|afternoon|evening)\b", low)
        if tod and re.search(r"\bgood\s+" + tod.group(1) + r"\b", low):
            return f"Good {tod.group(1)}. Doing well here — how are you doing?"
        return "I’m doing pretty well, thanks. How are you?"

    has_recip = bool(re.search(r"\b(?:how about|what about|and|how are|how's|how’s|hows)\s+(?:you|yourself|your)\b", low))

    if c == "social_mood_positive":
        if has_recip:
            return "Glad to hear it. I’m doing well too — what are you working on today?"
        return "Glad to hear it. What are you working on today?"

    if c == "social_mood_negative":
        if has_recip:
            return "Sorry it’s been a rough one. I’m holding steady over here — what’s going on?"
        return "Sounds like it’s been a long day. What’s going on?"

    if c == "social_gratitude":
        return "Anytime."

    if c == "social_farewell":
        if "night" in low:
            return "Good night. Get some rest."
        return "See you later."

    if c == "identity_inquiry":
        return "I’m IKE, Tomey General Company’s local assistant."

    if c == "capability_inquiry":
        return (
            "I can talk through an argument, check sources, research a question, "
            "work through math, or help you write and debug code. What are we working on?"
        )

    if c == "presence_check":
        return "I’m here. What’s up?"

    if c == "help_opener":
        return "Of course. What’s on your mind?"

    if c == "social_acknowledgment":
        return "Sounds good."

    return None
