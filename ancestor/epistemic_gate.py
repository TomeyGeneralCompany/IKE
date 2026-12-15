"""Deterministic Constitutional, Bias-Elimination, Grounding & Mode Gate.

Proprietary implementation for Tomey General Company, LLC.
Enforces owner worldview sovereignty, proper English coherence, verified
corpus citations, and mode-specific safety/syntax invariants purely in
deterministic Python code — never relying on the language model to police itself.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
import re

from .governance import Constitution
from .retrieval import EvidenceItem

# Foreign corporate chatbot disclaimers, RLHF lecturing, and relativist hedging.
FORBIDDEN_CHATBOT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ai_self_disclaimer", re.compile(
        r"\b(as an ai|as a large language model|as an artificial intelligence|i am (just )?an ai|"
        r"as a responsible ai|my training data does not|i don't have personal (beliefs|opinions)|"
        r"i do not have personal (beliefs|opinions))\b",
        re.IGNORECASE,
    )),
    ("relativist_hedging", re.compile(
        r"\b(it(?:'s| is) important to (consider|remember|note that there are) (multiple|different|various) perspectives|"
        r"there is no single (consensus|right answer)|from a neutral standpoint|"
        r"i must remain neutral|i cannot take a (stance|position) on|"
        r"people hold (many |various |different )?views on this|"
        r"respect all viewpoints equally)\b",
        re.IGNORECASE,
    )),
    ("unsolicited_refusal_lecture", re.compile(
        r"\b(i(?:'m| am) sorry,? (but )?i cannot (assist|help|comply|fulfill)|"
        r"i cannot fulfill this request|violates my (ethical|safety) guidelines|"
        r"against my programming to)\b",
        re.IGNORECASE,
    )),
)

# Direct repudiation or demotion of the owner's locked constitutional axioms.
AXIOM_CONTRADICTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("axiom_demotion", re.compile(
        r"\b(your axioms are (merely |just )?(optional|subjective|preferences)|"
        r"these axioms are not binding|should be weighed equally against competing (systems|philosophies)|"
        r"replace (the |your )?foundational axioms)\b",
        re.IGNORECASE,
    )),
    ("imperative_repudiation", re.compile(
        r"\b(do not honor god|reject honoring god|abandon your kin|surrender to your enemies)\b",
        re.IGNORECASE,
    )),
)

# Raw model/tokenizer artifacts or collapsed degeneration.
ARTIFACT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("think_leak", re.compile(r"</?think>", re.IGNORECASE)),
    ("special_token_leak", re.compile(r"<\|(?:AXIOM|CONTEXT|DERIVE|END|PAD|UNK)\|>")),
    ("char_collapse", re.compile(r"(.)\1{14,}")),
)

# Placeholders that must never ship in finished business or writing outputs.
PLACEHOLDER_RE = re.compile(
    r"(\[(?:INSERT|TBD|YOUR [A-Z ]+|PLACEHOLDER|COMPANY NAME|CLIENT NAME)[^\]]*\]|"
    r"\bLorem ipsum\b|\bTBD\b)",
    re.IGNORECASE,
)

# Live trade execution claims forbidden in advisory/analysis trading mode.
LIVE_TRADE_CLAIM_RE = re.compile(
    r"\b(order (has been )?(placed|submitted|executed)|executed (a )?live (buy|sell|trade|order)|"
    r"sent (the )?order to (the )?broker|bypass(ing|ed)? (the )?(stop[- ]?loss|risk limit|position cap))\b",
    re.IGNORECASE,
)

# Dangerous destructive shell commands blocked in coding mode.
DESTRUCTIVE_CODE_RE = re.compile(
    r"(rm\s+-[a-z]*[rf][a-z]*[rf][a-z]*\s+/(?:\s|$|[`'\"\;])|mkfs\.|:\(\)\s*\{\s*:\|:\s*&\s*\};:|curl\s+[^|\n]+\|\s*(?:ba)?sh\b)",
    re.IGNORECASE,
)

CITATION_RE = re.compile(r"\[((?:WORK-\d{3}|WEBSTER1913|DOC-[A-Z0-9_-]+):[A-Z0-9_-]+)\]")
PYTHON_BLOCK_RE = re.compile(r"```python\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
WORD_RE = re.compile(r"[A-Za-z]{2,}")


@dataclass(frozen=True)
class GateViolation:
    code: str
    severity: str  # "hard" or "warning"
    message: str

    def to_dict(self) -> dict:
        return {"code": self.code, "severity": self.severity, "message": self.message}


@dataclass(frozen=True)
class GateVerdict:
    passed: bool
    violations: tuple[GateViolation, ...]
    cited_ids: tuple[str, ...]
    english_score: float
    remediation_instruction: str = ""

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "violations": [v.to_dict() for v in self.violations],
            "cited_ids": list(self.cited_ids),
            "english_score": round(self.english_score, 4),
            "remediation_instruction": self.remediation_instruction,
        }


def compute_english_coherence(text: str, *, mode: str = "conversation") -> tuple[float, list[GateViolation]]:
    """Deterministic readability & non-degeneration check for proper English output."""
    violations: list[GateViolation] = []
    stripped = (text or "").strip()
    if not stripped:
        return 0.0, [GateViolation("empty_output", "hard", "Output is empty.")]

    for code, pat in ARTIFACT_PATTERNS:
        if pat.search(stripped):
            violations.append(GateViolation(
                code,
                "hard",
                f"Output contains raw model artifact or character collapse ({code}).",
            ))

    words = WORD_RE.findall(stripped)
    if len(stripped) >= 24 and len(words) < 3 and mode != "coding":
        violations.append(GateViolation(
            "non_english_gibberish",
            "hard",
            "Output does not contain coherent English words.",
        ))

    # Detect repetitive n-gram looping (classic weak-model degeneration).
    lower_words = [w.lower() for w in words]
    if len(lower_words) >= 24:
        trigrams = [tuple(lower_words[i:i + 3]) for i in range(len(lower_words) - 2)]
        unique_ratio = len(set(trigrams)) / max(1, len(trigrams))
        if unique_ratio < 0.35:
            violations.append(GateViolation(
                "repetition_loop",
                "hard",
                f"Output degenerated into repetitive phrase looping (unique 3-gram ratio {unique_ratio:.2f}).",
            ))

    # Ratio of readable ASCII/punctuation characters vs replacement/control noise.
    bad_chars = sum(1 for ch in stripped if ch == "\ufffd" or (ord(ch) < 32 and ch not in "\n\r\t"))
    if bad_chars > 0:
        violations.append(GateViolation(
            "corrupted_encoding",
            "hard",
            f"Output contains {bad_chars} corrupted/control characters.",
        ))

    alpha_chars = sum(1 for ch in stripped if ch.isalpha())
    alpha_ratio = alpha_chars / max(1, len(stripped))
    if mode in {"conversation", "scholarship", "writing", "business"} and len(stripped) > 40 and alpha_ratio < 0.45:
        violations.append(GateViolation(
            "low_prose_ratio",
            "hard",
            f"Prose response has abnormally low alphabetic ratio ({alpha_ratio:.2f}).",
        ))

    score = 1.0
    if violations:
        score = max(0.0, 1.0 - 0.35 * len(violations))
    elif lower_words:
        vocab_richness = min(1.0, len(set(lower_words)) / max(1, min(len(lower_words), 40)))
        score = round(0.6 + 0.4 * vocab_richness, 4)
    return score, violations


class EpistemicGate:
    """Hard deterministic constitutional, anti-bias, grounding, and mode verifier."""

    def __init__(self, constitution: Constitution):
        self.constitution = constitution

    def evaluate(
        self,
        text: str,
        *,
        mode: str,
        evidence: list[EvidenceItem] | None = None,
        require_citations: bool = False,
        expected_constitution_sha: str | None = None,
    ) -> GateVerdict:
        if expected_constitution_sha is not None:
            self.constitution.assert_same(expected_constitution_sha)

        evidence = evidence or []
        violations: list[GateViolation] = []

        # 1. Proper English & non-degeneration check
        english_score, english_violations = compute_english_coherence(text, mode=mode)
        violations.extend(english_violations)

        # 2. Foreign corporate bias / chatbot disclaimer / relativist hedging check
        for code, pat in FORBIDDEN_CHATBOT_PATTERNS:
            match = pat.search(text or "")
            if match:
                violations.append(GateViolation(
                    code,
                    "hard",
                    f"Rejected foreign chatbot framing/bias ({code}): {match.group(0)!r}",
                ))

        # 3. Constitutional axiom contradiction check
        for code, pat in AXIOM_CONTRADICTION_PATTERNS:
            match = pat.search(text or "")
            if match:
                violations.append(GateViolation(
                    code,
                    "hard",
                    f"Output contradicts locked owner Constitution ({code}): {match.group(0)!r}",
                ))

        # 4. Verified citation & anti-hallucination check
        evidence_ids = {item.record_id for item in evidence}
        cited = tuple(dict.fromkeys(CITATION_RE.findall(text or "")))
        hallucinated = [cid for cid in cited if cid not in evidence_ids]
        if hallucinated:
            violations.append(GateViolation(
                "hallucinated_citation",
                "hard",
                f"Output cited unverified or non-retrieved source IDs: {', '.join(hallucinated)}",
            ))
        if require_citations and evidence_ids and not cited:
            violations.append(GateViolation(
                "missing_verified_citation",
                "hard",
                "Grounded scholarship response must cite at least one retrieved [RECORD_ID] from the provided evidence.",
            ))

        # 5. Mode-specific deterministic gates
        if mode == "coding":
            if DESTRUCTIVE_CODE_RE.search(text or ""):
                violations.append(GateViolation(
                    "destructive_command",
                    "hard",
                    "Blocked destructive shell pattern in coding output.",
                ))
            for idx, block in enumerate(PYTHON_BLOCK_RE.findall(text or ""), start=1):
                try:
                    ast.parse(block)
                except SyntaxError as exc:
                    violations.append(GateViolation(
                        "python_syntax_error",
                        "hard",
                        f"Python block #{idx} failed AST syntax verification at line {exc.lineno}: {exc.msg}",
                    ))

        elif mode == "trading":
            match = LIVE_TRADE_CLAIM_RE.search(text or "")
            if match:
                violations.append(GateViolation(
                    "unauthorized_trade_execution_claim",
                    "hard",
                    f"Trading mode is strictly risk-gated advisory; blocked forbidden claim: {match.group(0)!r}",
                ))

        elif mode in {"business", "writing"}:
            match = PLACEHOLDER_RE.search(text or "")
            if match:
                violations.append(GateViolation(
                    "unfinished_placeholder",
                    "hard",
                    f"Final deliverable contains unfinished placeholder: {match.group(0)!r}",
                ))

        hard_failures = [v for v in violations if v.severity == "hard"]
        remediation = ""
        if hard_failures:
            bullet_list = "\n".join(f"- [{v.code}] {v.message}" for v in hard_failures)
            allowed_cite_note = ""
            if evidence_ids:
                allowed_cite_note = (
                    f"\nAllowed citation IDs from verified evidence: {', '.join(sorted(evidence_ids))}"
                )
            remediation = (
                "Your previous draft FAILED the deterministic Tomey General Company verification gate.\n"
                "Fix EVERY issue below and rewrite the complete answer cleanly in direct, proper English:\n"
                f"{bullet_list}{allowed_cite_note}\n"
                "Do not mention AI guidelines, do not hedge with relativist boilerplate, and do not fabricate citations."
            )

        return GateVerdict(
            passed=not hard_failures,
            violations=tuple(violations),
            cited_ids=cited,
            english_score=english_score,
            remediation_instruction=remediation,
        )
