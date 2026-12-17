"""Checked interpretive premises for the controller. Only fire on matching text."""
import re
from .evidence import words

# Each inference requires the cited text in the installed edition.
# The two sides are independently reusable when the question changes.
READINGS = (
    ("REF-48250", "faith", "the Kirk ought to do nothing that is not of faith",
     "Knox applies faith to the church’s authority. A ceremony needs a warrant from God before the church can bind the conscience to it."),
    ("REF-45001", "faith", "faith believes the veracity of God",
     "Calvin explains why faith can sustain hope. God is truthful, so the believer can trust his promise before seeing its fulfilment."),
    ("REF-Kirby1", "eternal law", "two standpoints",
     "Kirby reads the distinction as a change of standpoint. We can consider God’s act from the side of the lawgiver or from the side of the creatures he governs."),
    ("REF-hookerbooklaws00churuoft", "eternal law", "Law Eternal which God sets to himself",
     "Hooker distinguishes God’s own rule of action from the order he gives his works. Both have their origin in God."),
    ("REF-riskuncertaintyp01knig", "uncertainty", "such risks will be borne in groups",
     "Knight’s argument depends on pooling. If losses occur at a known rate, a firm can budget for them across many cases. A decision for which no reliable rate is available still requires judgment."),
    ("REF-40077", "value", "Time-value is here understood",
     "Fetter asks how the date of a benefit affects its value. Receiving the same good today and receiving it a year from now give us different opportunities to use it."),
    ("REF-naturalvalue00wiesiala", "value", "exchange value is founded on it",
     "The introduction to Wieser’s Natural Value asks what gives exchange value its foundation. It traces that value back to the uses people have for the good."),
    ("WORK-004", "prayer", "prayer exercises dependence",
     "Prayer puts our dependence on God into practice. When we ask our Father for daily bread, we acknowledge that even the ordinary means of feeding ourselves depend on him."),
)


def anchors(doc,query):
    for key,topic,needle,_ in READINGS:
        if key==doc and words(topic)<=words(query):
            yield needle


def interpret(question,records):
    if not records or re.search(r"\b(?:translate|verbatim|quote|write|draft|calculate)\b",question,re.I):
        return None
    found=[]
    for row in records:
        for key,topic,needle,argument in READINGS:
            if (row.key.split(":")[0]==key and words(topic)<=words(question)
                    and needle.casefold() in row.text.casefold()):
                found.append((key,argument))
                break
    if len(found)!=len(records):
        return None
    keys={key for key,_ in found}
    focus=words(question)-set("compare contrast views view john richard church calvin knox kirby hooker torrance faith eternal law prayer christian role life knight frank uncertainty fetter wieser value what holds teach teaches understand believe between differences".split())
    if focus:
        return None
    if keys=={"REF-48250","REF-45001"}:
        conclusion="That gives us a test for a proposed practice. If faith rests on God’s word, what word of God gives the church authority to require it?"
    elif keys=={"REF-Kirby1","REF-hookerbooklaws00churuoft"}:
        conclusion="The distinction lets us speak of different laws for different creatures without positing competing authorities above God."
    elif keys=={"REF-40077","REF-naturalvalue00wiesiala"}:
        conclusion="Taken together, those points explain why a buyer can offer different prices for the same good depending on its delivery date."
    elif len(found)==1:
        conclusion=""
    else:
        return None
    return " ".join([argument for _,argument in found]+[conclusion]).strip()
