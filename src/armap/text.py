"""Text rules that turn a canonical document into the SPECTER input string."""

from __future__ import annotations

import re

MIN_PARAGRAPH_CHARS = 20
MIN_PARAGRAPHS = 2
MAX_PARAGRAPHS = 5
WORD_BUDGET = 200

_BLANK_LINE = re.compile(r"\n\s*\n")


def _clean(value) -> str:
    """Return a stripped string, mapping None/NaN to ''."""
    if value is None:
        return ""
    if isinstance(value, float) and value != value:
        return ""
    return str(value).strip()


def paragraphs(text) -> list[str]:
    """Split plain text on blank lines and drop paragraphs under 20 characters."""
    parts = (p.strip() for p in _BLANK_LINE.split(_clean(text)))
    return [p for p in parts if len(p) >= MIN_PARAGRAPH_CHARS]


def forum_abstract(text) -> str:
    """Pseudo-abstract of a forum post (PAPER_SPEC section 2).

    Paragraphs are taken in order, at least 2 and at most 5, stopping once
    200 words have accumulated. Paragraphs are joined with a blank line.
    """
    chosen: list[str] = []
    words = 0
    for para in paragraphs(text):
        chosen.append(para)
        words += len(para.split())
        if len(chosen) >= MAX_PARAGRAPHS:
            break
        if len(chosen) >= MIN_PARAGRAPHS and words >= WORD_BUDGET:
            break
    return "\n\n".join(chosen)


def doc_abstract(abstract, text) -> str:
    """Author abstract when present, else the forum rule applied to the text."""
    given = _clean(abstract)
    return given if given else forum_abstract(text)


def specter_input(title, abstract, sep_token: str = "[SEP]") -> str:
    """SPECTER input string: title + sep_token + abstract."""
    return _clean(title) + sep_token + _clean(abstract)
