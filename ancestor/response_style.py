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


def prefix(mode, profile):
    if profile == "raw":
        return ""
    if profile not in {"brief", "plain"}:
        raise ValueError("Unknown IKE response profile")
    examples = BRIEF if mode == "concise" else PLAIN if profile == "plain" and mode == "direct" else ()
    return "".join(f"{question}\n\n### Response:\n{answer}\n\n### Instruction:\n"
                   for question, answer in examples)


def stable_part(text, stops):
    """Hold only suffixes that can still become a stop marker on the next token."""
    for n in range(min(len(text), max(map(len, stops), default=0)), 0, -1):
        if any(stop.startswith(text[-n:]) for stop in stops):
            return text[:-n]
    return text
