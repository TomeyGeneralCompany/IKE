"""English subject recall. Match user prompts only, never generated answers."""
from dataclasses import dataclass
import re

# Longest phrases win before projecting individual terms. These are subject
# aliases for finding a conversation, not factual equivalences for inference.
_GROUPS = """
inflation|prices keep rising|prices rise|prices are rising|prices go up|things getting more expensive|general rise in prices|rising prices|prices rising|prices going up|loss of purchasing power|declining purchasing power|money losing value|money buying less|money buys less|cost of living going up
deflation|general fall in prices|falling prices|prices falling|prices going down
interest rates|cost of borrowing|borrowing costs|price of credit
opportunity cost|next best alternative forgone|value of the best alternative given up|foregone alternative
price controls|government imposed prices|government setting prices
price ceiling|maximum legal price|price cap
price floor|minimum legal price
economic calculation|economic calculation problem|calculation debate|calculating without market prices|planning without market prices
central planning|centrally planned economy|command economy|state planning
free market|free markets|market economy|free enterprise
private property|private ownership
profit|profits|net earnings|net income|money left after expenses
revenue|revenues|gross receipts|sales revenue|top line
cash flow|cashflow|cash coming in and going out
payroll|employee pay|staff wages
mortgage|home loan|housing loan
unemployment|joblessness
company|companies|business|businesses|firm|firms|enterprise
acquire|acquires|acquired|acquiring|acquisition|purchasing|purchase|purchased|bought|buy|buys|buying|buyout
pay|pays|paying|paid
hire|hires|hired|hiring|employ|employs|employed
lend|lends|lent|lending
borrow|borrows|borrowed|borrowing
sell|sold|selling|sale
cost|costs|expense|expenses|expenditure|spending
reduce|reducing|decrease|decreasing|cut|cutting|lower|lowering|shrink
increase|improve|improving|increasing|raise|raising|grow|growing|boost|boosting
advantage|advantages|benefit|benefits|pros|upside
disadvantage|disadvantages|drawback|drawbacks|cons|downside
support|supporting|defend|defending|in favor of
oppose|opposing|against|critique|criticize|objection to|objections to
cause|causes|reason|reasons|caused|causing
effect|effects|impact|consequence|consequences
justification by faith alone|justification through faith alone|sola fide|faith alone
sola scriptura|scripture alone
unconditional election|election without conditions
perseverance of the saints|preservation of the saints
holy spirit|holy ghost
holy scripture|bible|scripture|scriptures|holy bible
reformed theology|calvinist theology|calvinism
worldview|what do you believe|governing beliefs|guiding principles|core beliefs|belief system
artificial intelligence|ai
language model|large language model|llm|language models|llms
processor|cpu|central processing unit
graphics card|gpu|graphics processor
ram|system memory|random access memory
disk space|storage space|drive capacity
offline|without internet|without an internet connection|disconnected from the internet
latency|response time|response delay|time to respond
performance|speed
speed up|accelerate|make faster
slow down|decelerate
debug|debugging|troubleshoot|troubleshooting|diagnose
repair|repairs|repairing|fix|fixing|mend
install|installation|installing|set up|setting up
uninstall|uninstalling|remove|removal
software|application|app|program
laptop|notebook computer|portable computer
email|emails|e mail|electronic mail
junk mail|spam|unsolicited email|unwanted messages
sort|sorts|sorting|categorize|categorizing|classify|classifying|organize|organizing
car|cars|automobile|automobiles|vehicle|vehicles
fuel economy|gas mileage|miles per gallon|mpg
gasoline|petrol
engine|motor
house|home|residence
electricity|electric power
evaporation|liquid turning into vapor|water turning into vapor|water becoming a gas
condensation|vapor turning into liquid|water vapor becoming liquid
photosynthesis|plants converting sunlight into energy|plants making food from sunlight|plants making their own food
tidal clock|tide clock|tidal clocks|tide clocks|timepiece that tracks the tides
"""
_ALIASES = {}
for line in _GROUPS.strip().splitlines():
    names = line.split("|")
    for name in names:
        _ALIASES[name] = names[0].replace(" ", "_")
_PHRASE = re.compile(r"\b(?:"+"|".join(map(re.escape,sorted(_ALIASES,key=len,reverse=True)))+r")\b")
_STOP = set(("the a an about on for of to in and is are was were do does did what when how why who which "
             "me you my your our we i please explain compare describe tell show research look up can could would "
             "question discussion conversation earlier previous original topic regarding subject matter "
             "talk talking discussed chat chatting said say stuff thing things that this it its with from by "
             "work works working happen happens some any much help understand more like want know").split())
_META = re.compile(r"^(?:back to|return to|going back|getting back|what (?:did|were) (?:we|you|i)|"
                   r"remind me|earlier|(?:can|could) we (?:return|go back)|which one|let['’]?s revisit)\b", re.I)
_OPPOSITES = (("reduce","increase"), ("inflation","deflation"), ("support","oppose"),
              ("sell","acquire"), ("lend","borrow"), ("advantage","disadvantage"), ("install","uninstall"),
              ("price_floor","price_ceiling"), ("profit","revenue"), ("cost","revenue"), ("profit","cost"), ("evaporation","condensation"),
              ("speed_up","slow_down"), ("before","after"), ("import","export"))
_NEG = {"not","never","without","no","cannot"}


_DIRECTED = {"acquire", "hire", "pay", "sell", "lend", "borrow"}
_CANONICAL = set(_ALIASES.values())


def _reversed(left, right):
    # If two named participants straddle the same verb, their roles matter.
    for verb in _DIRECTED.intersection(left, right):
        i, j = left.index(verb), right.index(verb)
        if set(left[:i]).intersection(right[j+1:]) and set(left[i+1:]).intersection(right[:j]):
            return True
    return False


def _terms(text):
    text = re.sub(r"n['’]t\b", " not", text.casefold())
    text = re.sub(r"['’]s\b", " ", text)
    text = re.sub(r"(\d+)\.(\d+)", r"\1point\2", text)
    text = re.sub(r"(?<!\w)-(?=\d)", "negative ", text)
    text = " ".join(re.findall(r"[\w]+", text))
    text = re.sub(r"\b(\w+) (?:was|is|being) (acquired|bought|purchased|hired|paid|employed) by (\w+)\b",
                  r"\3 \2 \1", text)
    text = _PHRASE.sub(lambda m: _ALIASES[m[0]], text)
    return tuple(dict.fromkeys(w[:-1] if len(w)>4 and w.endswith("s") and
                 not w.endswith(("ss","is","us","ics")) and w not in _CANONICAL else w
                 for w in text.split() if w not in _STOP))


def _conflict(wanted, candidate):
    if ("negative" in wanted) != ("negative" in candidate):
        return True
    if bool(wanted & _NEG) != bool(candidate & _NEG):
        return True
    if not {w for w in wanted if w[0].isdigit() or w == "negative"} <= candidate:
        return True
    return any((a in wanted and b in candidate and a not in candidate) or
               (b in wanted and a in candidate and b not in candidate) for a,b in _OPPOSITES)


@dataclass
class Matches:
    rows: list
    tentative: bool = False


def find(topic, turns, similarity=None):
    from .routing import OFFLINE
    from .discourse import parse
    relation = parse(topic)
    query = _terms(topic)
    wanted = set(query)
    if not wanted - _NEG:
        return Matches([])
    exact, candidates, seen = [], [], set()
    for q, answer in reversed(turns):
        prompt = OFFLINE.sub("", q, count=1).strip()
        key = prompt.casefold().rstrip("?!.")
        if len(prompt)>600 or key in seen or _META.match(prompt):
            continue
        seen.add(key)
        if relation:
            candidate = parse(re.sub(r"(?i)^(?:premise|fact|source|correction): *", "", prompt))
            if candidate and candidate.actor != candidate.obj and candidate in (relation.reverse(),relation.opposite()):
                continue
        terms = _terms(prompt)
        keys = set(terms)
        if not keys or _conflict(wanted, keys) or _reversed(query, terms):
            continue
        if wanted <= keys or (len(query)==1 and any(query[0] in t.split("_") for t in terms if "_" in t)):
            exact.append((q,answer))
        elif len(candidates)<96 and len(terms)<=20:
            candidates.append((terms,(q,answer)))
    if exact or not candidates or len(query)>16:
        if len(exact)>1:
            # Preserve all eligible alternatives, weighting concept coverage and recency.
            weights = [len(wanted)/max(1,len(_terms(q))) + .08/(1+i)
                       for i,(q,_) in enumerate(exact)]
            exact = rerank(topic,exact,similarity,weights)
        return Matches(exact)
    # Partial vocabulary overlap and embedding neighbors may only suggest
    # choices. Neither may silently select an answer or trigger a web request.
    scores = [len(wanted.intersection(words))/len(wanted) for words,_ in candidates]
    if similarity:
        semantic = similarity(query, [words for words,_ in candidates])
        for i,score in enumerate(semantic):
            if score >= .38:
                scores[i] = max(scores[i], score)
    ranked = sorted(range(len(scores)),key=scores.__getitem__,reverse=True)
    selected = [i for i in ranked if scores[i]>=max(.38,scores[ranked[0]]-.12)][:6]
    rows = rerank(topic,[candidates[i][1] for i in selected],similarity,[scores[i] for i in selected])
    return Matches(rows[:4], bool(rows))


class WordSimilarity:
    """Use the installed IKE input table read-only. No forward pass, KV cache or retained chat."""
    def __init__(self, tokenizer, table):
        self.tokenizer, self.table = tokenizer, table

    def __call__(self, query, candidates):
        import torch
        from torch.nn.functional import normalize
        with torch.inference_mode():
            words = list(dict.fromkeys(w for group in [query,*candidates] for w in group))
            index = {w:i for i,w in enumerate(words)}
            ids, owners = [], []
            for i, word in enumerate(words):
                pieces = self.tokenizer.encode(" "+word.replace("_"," "), add_special_tokens=False)
                if 0<len(pieces)<=6:
                    ids.extend(pieces)
                    owners.extend([i]*len(pieces))
            if not ids:
                return [0.0]*len(candidates)
            table = self.table
            vectors = table.index_select(0,torch.tensor(ids, device=table.device)).float().cpu()
            pooled = torch.zeros(len(words),vectors.shape[1],dtype=torch.float32)
            pooled.index_add_(0,torch.tensor(owners), normalize(vectors))
            pooled = normalize(pooled)
            if not query:
                return [0.0]*len(candidates)
            # Match each content word against its closest counterpart in both directions.
            dots = pooled[[index[w] for w in query]] @ pooled.T
            scores = []
            for terms in candidates:
                if not terms:
                    scores.append(0.0)
                    continue
                block = dots[:,[index[w] for w in terms]]
                scores.append(float(.75*block.amax(1).mean()+.25*block.amax(0).mean()))
            return scores


class ContextualSimilarity(WordSimilarity):
    """Rerank a small shortlist using contextual states from the installed model."""
    def __init__(self, tokenizer, model):
        super().__init__(tokenizer, model.model.embed_tokens.weight)
        self.model = model

    def sentences(self, query, choices):
        import torch
        from torch.nn.functional import normalize
        # Right-padding is invisible to earlier positions under causal attention.
        batch = [self.tokenizer.encode(s, add_special_tokens=False) for s in [query,*choices]]
        if any(not ids or len(ids)>96 for ids in batch):
            return None
        width = max(map(len,batch))
        device = self.table.device
        with torch.inference_mode():
            ids = torch.tensor([row+[0]*(width-len(row)) for row in batch], device=device)
            lengths = torch.tensor(list(map(len,batch)), device=device)
            mask = (torch.arange(width,device=device)[None,:] < lengths[:,None]).unsqueeze(-1)
            x = self.model.model.embed_tokens(ids)
            cos,sin = self.model.rotary.get(0,width,device=device,dtype=x.dtype)
            # Never read or advance the chat KV cache. No vocabulary projection or decoding.
            for i,layer in enumerate(self.model.model.layers):
                if i>=6:
                    break
                x = layer(x,cos,sin,layer_idx=i,kv_cache=None)
            pooled = normalize((normalize(x.float(),dim=-1)*mask).sum(1))
            return (pooled[1:] @ pooled[0]).tolist()


def rerank(topic, rows, similarity, scores):
    """Context breaks ties only. Semantic rank is never treated as proof."""
    if not isinstance(similarity, ContextualSimilarity) or len(rows)<2:
        return rows
    n = min(6,len(rows))
    contextual = similarity.sentences(topic, [q for q,_ in rows[:n]])
    if contextual is None:
        return rows
    order = sorted(range(n), key=lambda i: .65*scores[i]+.35*contextual[i], reverse=True)
    return [rows[i] for i in order]+rows[n:]
