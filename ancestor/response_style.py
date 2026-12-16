"""Optional examples for base-model instruction following. No task-specific routing."""

BRIEF = (
    ("Which planet is known as the Red Planet?", "Mars"),
    ("Give only the number: 36 plus 27 equals", "63"),
    ("How many sides does a triangle have? Give only the number.", "3"),
    ("Solve for x and give only the number: 4x + 7 = 39", "8"),
    ("An artist carves a statue from oak. What did the artist create?", "statue"),
    ("Give only the number: 13 times 4 equals", "52"),
    ("Solve for x and give only the number: 2x + 9 = 21", "6"),
    ("Leo feeds six calves twice daily. How many daily feedings is that in total? Give only the number.", "12"),
    ("The florist ties roses into a bouquet. What did the florist make?", "bouquet"),
    ("Give only the number: 93 minus 46 equals", "47"),
    ("Solve for x and give only the number: 3x + 8 = 29", "7"),
    ("The artist mixed red and blue to get purple. What color did she get?", "purple"),
)

PLAIN = (
    ("Rewrite in plain English: 'We are in receipt of your correspondence.'",
     "We received your letter."),
    ("Explain how a rain gauge works in three short sentences.",
     "A rain gauge collects rain in a narrow tube. Marks on the side show how much fell. Empty it after each reading so you can measure the next storm."),
    ("Make this clear and direct: 'The initiation of repairs was postponed due to adverse meteorological conditions.'",
     "Bad weather delayed the repairs."),
)


EDITOR = (
    ("Rewrite in plain English: 'The council initiated an investigation into the incident.'",
     "The council investigated the incident."),
    ("Write a 3-sentence paragraph explaining how a compass works to a new hiker.",
     "A compass needle lines up with Earth's magnetic field. The marked end points toward magnetic north. Turn your map to match the needle before choosing a trail."),
    ("Rewrite this in direct language: 'As a consequence of the supplier failing to deliver the order on schedule, completion of the project was deferred.'",
     "The supplier delivered the order late, so the team finished the project late."),
    ("Explain why seedlings need light in a 3-sentence paragraph for a new gardener.",
     "Seedlings use sunlight to turn water and carbon dioxide into sugar. They need that sugar to grow strong stems and leaves. Give your seedlings plenty of light so they can grow upright."),
    ("Rewrite in plain English: 'The landlord did not undertake necessary repairs, resulting in damage to the premises.'",
     "The landlord failed to make repairs, so the building suffered damage."),
    ("Write a 3-sentence paragraph explaining how insulation works for a homeowner.",
     "Insulation slows the movement of heat through walls and ceilings. In winter, it keeps the warmth from your furnace inside longer. Your furnace runs less often, which lowers your heating bill."),
)


def prefix(mode, profile):
    if profile == "raw":
        return ""
    if profile not in {"brief", "plain", "editor"}:
        raise ValueError("Unknown IKE response profile")
    examples = ()
    if mode == "concise":
        examples = BRIEF
    elif mode == "direct":
        examples = {"plain": PLAIN, "editor": EDITOR}.get(profile, ())
    return "".join(f"{question}\n\n### Response:\n{answer}\n\n### Instruction:\n"
                   for question, answer in examples)


def stable_part(text, stops):
    """Hold only suffixes that can still become a stop marker on the next token."""
    for n in range(min(len(text), max(map(len, stops), default=0)), 0, -1):
        if any(stop.startswith(text[-n:]) for stop in stops):
            return text[:-n]
    return text


def requested_sentences(text):
    """Recognize explicit short prose length requests only."""
    import re
    found = re.search(r"\b([1-9])(?:[- ]sentence\b| sentences\b)", text, re.I)
    return int(found.group(1)) if found else None


def sentence_count(text):
    import re
    return len(re.findall(r'[.!?]+(?=\s|$)', text.strip()))
