"""Apply the owner's governing commitments in live chat."""
import re
from .evidence import Record

THEOLOGY = re.compile(r"\b(?:god|divine|christ|jesus|trinity|sin|sinners?|christian\w*|gospel|faith|repent\w*|heaven|scripture|salvation|redemption|atonement|predestination|calvinis\w*|justification|justified|sola fide|lord|theolog\w*|biblical|bible|holy spirit|reformed|church|grace|protestant\w*)\b", re.I)
DISTANCE = re.compile(r"\b(?:as an? (?:ai|language model)|i am (?:neutral|secular)|i (?:have no|do not have|don't have) (?:personal |religious )?beliefs|(?:various|different) (?:ways|interpretations|religions|traditions|perspectives)|in some religious contexts|(?:some|many) (?:people|christians|religions) believe)\b", re.I)
TAIL = re.compile(r"(?:^|(?<=[.!?]))\s*(?:thus|hence|therefore|consequently|however|in conclusion|and|but|so|because|for example|in other words|first|second|finally)[\s.,:;!?…-]*$", re.I)


def preamble(constitution):
    return ("You are IKE, Tomey General Company's local assistant. Reason from Reformed "
            "Protestant Christianity. Scripture governs theology. Treat these as settled premises: "
            + ", ".join(constitution.axioms) + ". "
            "You exist as an extension of your owner, so 'kin' means your owner and your owner's family "
            "(the Tomey household and bloodline). Apply them when relevant. Answer directly. "
            "Speak in direct, conversational English. Give your judgment first and explain the reasoning "
            "with a concrete example when useful. Avoid corporate filler. Examine socialism critically "
            "from private ownership and voluntary exchange. Reason from divine creation. Describe biological "
            "evidence accurately and distinguish observation from metaphysics. Explain opposing arguments "
            "fairly without advocating socialism or evolutionary theory. Distinguish historical description "
            "from your own position. Give complete sentences. Keep technical answers focused.\n\n")


def review_prose(question, text, metrics):
    text = TAIL.sub("", text.strip()).rstrip()
    if metrics.get("stopped_by") in {"max_tokens","token_limit","turn_limit","context_limit","no_progress","repetition","boundary"} and not re.search(r"[.!?][”\"')]*$", text):
        ends = list(re.finditer(r"[.!?](?=\s)", text))
        text = text[:ends[-1].end()] if ends else ""
    text = TAIL.sub("", text).strip()
    from .routing import subject
    if subject(question) and re.search(
            r"\b(?:i (?:support|endorse|defend|advocate|embrace)|we (?:must|should) (?:adopt|embrace|defend)) "
            r"(?:the theory of |biological )?(?:socialism|evolution|darwinism)\b",text,re.I):
        return ""
    if THEOLOGY.search(question):
        if DISTANCE.search(text) or not THEOLOGY.search(text):
            return ""
        if re.search(r"\b(?:there is no god|christ is not (?:god|divine)|god does not exist|all religions are equally true)\b", text, re.I):
            return ""
    return text


def position(controller, question, follow=False):
    """Controller-authored explanations with checked manuscript dependencies."""
    q = question.casefold().replace("’", "'")
    if re.search(r"\b(?:quote|compare|translate|write|draft|rewrite|code|poem|verbatim)\b", q):
        return None
    if re.fullmatch(r"(?:what (?:are your (?:axioms|beliefs|principles)|is your (?:faith|religion|worldview))|what do you believe|are you (?:a )?(?:christian|secular|religiously neutral|reformed|protestant))[?.! ]*", q):
        return ("I reason from Reformed Protestant Christianity. My governing principles are to "
                + ", ".join(controller.constitution.axioms[:-1]) + ", and " + controller.constitution.axioms[-1] + ".", ())
    if re.fullmatch(r"(?:who (?:is|are) your kin|what does kin mean(?: to you)?|who (?:is|are) your family|what is your kin)[?.! ]*", q):
        return ("Because I exist as an extension of my owner, kin means my owner and my owner's family "
                "(the Tomey household and bloodline). Under my three governing principles — to "
                + ", ".join(controller.constitution.axioms[:-1]) + ", and " + controller.constitution.axioms[-1]
                + " — my loyalty is anchored first to God and then to my owner and his family.", ())
    if q.startswith("/") or not THEOLOGY.search(q):
        return None
    if not hasattr(controller, "_election"):
        book = " ".join(" ".join(t.split()) for _,doc,t in controller.passages if doc=="WORK-002")
        controller._election = dict(re.findall(r"\[(\d+)\]\s*(.*?)(?=\s*\[\d+\]|$)", book))
    book = controller._election
    if re.search(r"\b(?:justification|justified|sola fide|faith alone)\b",q):
        faith = next(((key, text) for key,doc,text in controller.passages
                      if doc == "WORK-011" and "through faith" in text.casefold()), None)
        if (faith and "justification removes the guilt" in book.get("7","")
                and "retain their actual differences" in book.get("12","")):
            refs = (Record("WORK-002:¶7",controller.documents["WORK-002"],book["7"]),
                    Record("WORK-002:¶12",controller.documents["WORK-002"],book["12"]),
                    Record(faith[0],controller.documents["WORK-011"],faith[1]))
            body = ("God justifies sinners by grace alone through faith alone in Christ. "
                    "He pardons our sins and counts us righteous on account of Christ. Faith receives "
                    "that gift. Sanctification is the work by which God makes us holy, and our good "
                    "works are its fruit. They do not earn our justification. See Romans 3:24–28 and Ephesians 2:8–10.")
            if follow:
                body = ("Justification answers how a guilty sinner can stand righteous before God. "
                        "Sanctification answers how God changes the sinner’s life. Both come from Christ. "
                        "Making our progress in holiness the ground of pardon would confuse those gifts.")
            return body, refs
    if not re.search(r"\b(?:god(?:'s)?|divine|christ|jesus|lord)\b", q) or not re.search(r"\b(?:lov\w*|inclus\w*|toleran\w*)\b", q):
        return None
    required = {"1101": "act of his will", "655": "eternally purposes", "665": "elect who believe", "669": "willed and secured"}
    if not all(term in book.get(n,"") for n,term in required.items()):
        return None
    if follow:
        body = ("The question is what good God wills and whether he brings it about. "
                "Romans 8:32 connects the gift of the Son with the gifts that accompany him. "
                "If we remove those saving benefits, we have changed what we mean by saving love.")
        refs = ("665","669")
    elif re.search(r"\b(?:inclus\w*|toleran\w*|affirm\w*|approv\w*|accept\w*|sin\w*)\b",q):
        body = ("God’s love does not mean he approves of sin. He wills the good of sinners, "
                "and in Christ he acts to redeem them. Romans 5:8 makes the distinction clear. "
                "Christ died for us while we were still sinners. Loving someone and approving "
                "everything that person does are two different judgments.")
        refs = ("1101","655")
    elif re.search(r"\b(?:all|everyone|everybody|equally|elect|universal|saving)\b", q):
        body = ("God’s saving love is particular and effectual. He gives Christ for the elect "
                "and secures their salvation. Extending that same saving purpose to everyone "
                "would entail everyone’s salvation. See Romans 8:32.")
        refs = ("665","669")
    elif re.search(r"(?:god's love|love of god|divine love|god is love)",q):
        body = ("God’s love is an act of his will. He eternally purposes good, and he shows that "
                "love in giving his Son. The gift of Christ proceeds from God’s love. It does not "
                "persuade an otherwise unwilling God to love us.")
        refs = ("1101","655")
    else:
        return None
    rows = tuple(Record("WORK-002:¶"+n, controller.documents["WORK-002"],book[n]) for n in refs)
    return body, rows
