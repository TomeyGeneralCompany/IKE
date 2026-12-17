"""Context- and word-order-driven conversational routing, before retrieval or inference."""
from __future__ import annotations

from .categorizer import Categorization, categorize, generate_social_response


def conversation(text: str, turns=()):
    """Classify input by word order and context; return (direct_reply, cleaned_payload)."""
    cat = categorize(text, turns)
    reply = generate_social_response(cat, turns)
    if reply is not None:
        return reply, ""
    return None, cat.payload


__all__ = ["Categorization", "categorize", "conversation", "generate_social_response"]
