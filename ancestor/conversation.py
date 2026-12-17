"""Short social turns and conversational handoffs, before retrieval or inference."""
import re

ADDRESS=r"(?:ike|buddy|bud|man|dude|bro|pal|my friend|little buddy)"
HELLO=re.compile(r"^(?:hi+|hey+|hello+|yo+|howdy|greetings|(?:good )?(?:morning|afternoon|evening))\b(?:[, ]+"+r"(?:there|"+ADDRESS+r")\b)?[\s,!.?:👋—-]*",re.I)
CHECK=re.compile(
    r"(?:(?:so|well|and) )?(?:how (?:(?:are|re|r) (?:you|u|ya)(?: (?:doing|doin|feeling|holding up|going))?"
    r"|(?:have you|you ve|you) been(?: doing)?|(?:you|ya) (?:doin|doing|feeling)"
    r"|(?:is|s|are) (?:it going|life|things(?: going)?|everything(?: going)?|your (?:day|morning|evening)(?: going)?))"
    r"|what (?:s|is) (?:up|new|going on)|whats up|sup|what are you up to|you (?:good|alright|okay)|are you (?:good|okay|alright))"
    r"(?: (?:today|tonight|this morning|this evening|lately|so far|right now))?")
THANKS=re.compile(r"(?:ok(?:ay)? |well |alright )?(?:thank(?:s| you)(?: so much| very much| a lot)?|much appreciated|i appreciate (?:it|that|you)|appreciate it)")
DONE=re.compile(r"(?:bye|goodbye|good night|goodnight|see you(?: later| tomorrow)?|talk to you later|take care|catch you later)")
RETURN=re.compile(r"(?:(?:i (?:am|m)|im|doing|pretty|so far so) ){0,4}(?:well|good|great|fine|okay|alright|not bad|fantastic|excellent|doing well|pretty good|hanging in there|can t complain|cant complain)")
ROUGH=re.compile(r"(?:(?:i m|im|i am|doing|pretty|a bit|very|really) ){0,4}(?:tired|exhausted|not great|rough|bad|stressed|having a rough day|not good|awful|terrible)")


def normalize(s):
    s=re.sub(r"[^\w]+"," ",s.casefold()).strip()
    s=re.sub("^"+ADDRESS+r"\s+","",s)
    return re.sub(r"(?:\s+"+ADDRESS+r")+$","",s).strip()


def conversation(text,turns=()):
    rest=text.strip()
    hello=HELLO.match(rest)
    if hello:
        rest=rest[hello.end():].strip()
    if hello and not rest:
        day=re.search("morning|afternoon|evening",hello[0],re.I)
        if day:
            return f"Good {day[0].lower()}. How are you doing?",""
        if turns:
            return "Hey, good to see you. What’s on your mind?",""
        return "Hi! I'm IKE. What's on your mind?",""
    # A social preface must never swallow a second, substantive request.
    for boundary in re.finditer(r"[?!.;,—]+\s*|\s+(?:and |but )?(?=(?:can you|could you|what is|please |explain |look up|why |calculate |/))",rest,re.I):
        start=normalize(rest[:boundary.start()])
        tail=rest[boundary.end():].strip()
        if tail and not re.fullmatch(ADDRESS,normalize(tail)) and (CHECK.fullmatch(start) or THANKS.fullmatch(start)):
            rest=tail
            break
    key=normalize(rest)
    if THANKS.fullmatch(key):
        return "Anytime.",""
    last=normalize(turns[-1][1]) if turns else ""
    if CHECK.fullmatch(key) or key in {"how about you","and you","what about you"} and "how are you" in last:
        if "how are you" in last:
            return "Still doing well, thanks. What’s on your mind?",""
        return "I’m doing pretty well, thanks. How are you?",""
    if "how are you" in last or "how s your day" in last:
        reply=re.sub(r" (?:thanks|thank you|how about you|and you|what about you)$","",key)
        if RETURN.fullmatch(reply):
            return "Glad to hear it. What are you working on today?",""
        if ROUGH.fullmatch(reply):
            return "Sounds like it’s been a long day. What’s going on?",""
    if key in {"who are you","what s your name","whats your name","what is your name"}:
        return "I’m IKE, Tomey General Company’s local assistant.",""
    if key in {"are you there","you there","are you awake","can you hear me","are you working","are you ready"}:
        return "I’m here. What’s up?",""
    if key in {"can you help me","can i ask you something","got a minute","can i ask a question"}:
        return "Of course. What’s on your mind?",""
    if key in {"what can you do","what do you do","how can you help me"}:
        return "I can talk through an argument, check sources, research a question, work through math, or help you write and debug code. What are we working on?",""
    if DONE.fullmatch(key):
        return "Good night. Get some rest." if "night" in key else "See you later.",""
    if turns and key in {"ok","okay","alright","got it","makes sense","fair enough","sounds good"}:
        return "Sounds good.",""
    return None,rest
