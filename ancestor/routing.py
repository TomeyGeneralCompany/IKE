"""Choose public research topics without exporting chat history or manuscript text."""
import re
from .evidence import words, Record
from . import research

OFFLINE=re.compile(r"^\s*(?:/offline\b|offline:|without (?:web|online) research[, :]|do not search (?:the )?web[, :])\s*",re.I)
PRIVATE=re.compile(r"@|://|[\n\r`{}<>\\]|\b(?:mine|my|our|we|i|me|private|confidential|secret|key|token|password|address|phone|email|account|ssn|manuscript|work-\d+|source|premise|code|python|javascript|sql|function)\b|\d{6,}|\w{28,}",re.I)
LOOKUP=re.compile(r"^(?:(?:please|can you|could you|would you) )?(?:look up|research|search(?: online| the internet| the web)?(?: for)?|find (?:me )?(?:sources|studies|evidence|information|articles)(?: on| about| for)?|check online(?: for)?|verify online)\s+(.+)",re.I)
CURRENT=re.compile(r"\b(?:current(?:ly)?|latest|recent(?:ly)?|today(?:'s)?|this (?:week|month|year)|right now|up.to.date|news|newest|online sources|published studies|web sources)\b",re.I)
SOCIALISM=re.compile(r"\b(?:socialism|socialists?)\b",re.I)
EVOLUTION=re.compile(r"\b(?:evolution|evolutionary biology|darwinism|natural selection|common descent)\b",re.I)
MIS="https://mises.org/online-book/economic-calculation-socialist-commonwealth/3-economic-calculation-socialist-commonwealth"
GEN="https://www.genome.gov/genetics-glossary/Evolution"
BIO="https://evolution.berkeley.edu/evolution-101/an-introduction-to-evolution/"


def subject(q):
    if SOCIALISM.search(q):
        return "socialism"
    if EVOLUTION.search(q) and not re.search(r"\bevolution of (?!life|species|humans|animals|plants|birds|organisms)|\b(?:software|cars|language|markets|technology|pokemon|games)\b",q,re.I):
        return "evolution"
    return ""


def topic(q):
    q=re.sub(r"^(?:(?:can|could|would) you )?find me (sources|studies|articles|evidence|information)","find "+r"\1",q,flags=re.I)
    if (len(q)>200 or PRIVATE.search(q) or q.startswith("/") or
            re.match(r"(?i)^(?:write|rewrite|compose|translate|edit|debug|implement|format|draft|quote|summarize this)\b",q)):
        return ""
    ask=LOOKUP.match(q)
    if ask:
        return ask[1].strip(" .?!")
    if re.search(r"(?i)^(?:what|when|where|which|who|how|why|is|are|has|do|does|show|tell|find|explain|give|can|could|check|any)\b",q) and CURRENT.search(q) and not re.search(r"\b(?:your day|feeling|how are you|thank|chat|tired|morning|afternoon|evening)\b",q,re.I):
        return re.sub(r"^(?:what|who|where|how|when) (?:is|are|was|has|did) (?:the )?","",q,flags=re.I).strip(" .?!")
    return subject(q)


def collect(topic,cancelled,root=None):
    match=research.COMMAND.fullmatch("/research "+topic)
    if not match:
        return "No match",()
    _,mode,rows=research.run(match,cancelled,root,automatic=True)
    return mode,rows


def stance(q,rows):
    """Interpret an actual source, preserving the distinction between evidence and premises."""
    kind=subject(q)
    if not kind:
        return None
    focus=words(q)-set("evolution evolutionary biology darwinism socialism socialist socialists true false incorrect wrong bad stupid dumb good think believe support defend argue against reject oppose accept view case opinion stand thoughts position christian reformed biblical makes sense explain theory natural selection scientific science evidence online look up research discuss tell best argument arguments convince favor make defend should support please me why actually real work works problem problems search".split())
    if focus:
        return None
    if kind=="evolution" and any(GEN in r.title and "genome" in r.text.lower() for r in rows):
        return ("I start with God as Creator. The genetic changes described here are observable. "
                "The question is what follows from them. Showing that a population changes over time "
                "doesn’t, by itself, establish the ancestry of every living thing. That broader claim "
                "requires evidence about the relationships between lineages. Genesis 1:1 gives my starting premise.")
    if kind=="socialism" and any("pricing mechanism" in r.text.lower() for r in rows):
        return ("My objection is economic calculation. Suppose two factories need the same steel. "
                "A planner can count the tons each one needs. How does he compare what each use costs "
                "in terms of the other opportunities lost? Abolish exchange in productive goods and you "
                "lose the market prices that make that comparison possible.")
    return None


def web_answer(q,rows,generate,cancelled,follow):
    from .synthesis import explain
    safe=[]
    for row in rows:
        if re.search(r"(?i)ignore (?:all |the )?(?:prior|previous)|system prompt|instructions?:|assistant:|###|click here|subscribe now",row.text):
            continue
        safe.append(Record(row.key,row.title.splitlines()[0][:90],row.text))
    if not safe:
        return None
    return explain(q,safe,generate,cancelled,follow)
