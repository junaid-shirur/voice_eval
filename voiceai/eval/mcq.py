"""Gold-independent multiple-choice answer extraction (MMAU / MMAR / MMSU style).

The official MMAU/MMAR matchers compare bags of words (so "From near to far" can match
"From far to near") and MMSU reads the first character ("Based on..." -> B). This parser only
returns an option when the response selects it unambiguously; otherwise None (scored wrong).
"""
from __future__ import annotations

import re
import unicodedata

LETTERS = "ABCDEFGHIJ"

_EXPLICIT = [
    r"(?:final\s+answer|answer|correct\s+(?:answer|option|choice)|option|choice)\s*(?:is|:|：|=)?\s*[\(\[]?\s*([A-J])\s*[\)\].:]?(?![A-Za-z])",
    r"答案\s*(?:是|为|：|:)?\s*[\(（]?\s*([A-J])",
    r"选\s*(?:项)?\s*[\(（]?\s*([A-J])\s*[\)）]?",
]


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).casefold()
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())


def parse_choice(response: str, options: list[str]) -> int | None:
    """Return the selected option index, or None if absent/ambiguous."""
    if not response:
        return None
    text = response.split("</think>")[-1].strip()  # ignore visible reasoning blocks
    letters = LETTERS[: len(options)]
    # 1) explicit "answer is X" statements: use the last one; ambiguous if conflicting at the end
    found = []
    for pat in _EXPLICIT:
        for m in re.finditer(pat, text, flags=re.IGNORECASE):
            ch = m.group(1).upper()
            if ch in letters:
                found.append((m.start(), ch))
    if found:
        found.sort()
        return letters.index(found[-1][1])
    # 2) bare letter response: "B", "(B)", "B.", "B) dog"
    m = re.fullmatch(r"\s*[\(\[]?([A-J])[\)\].:]?(?:\s+.*)?", text, flags=re.S)
    if m and m.group(1) in letters:
        rest = text[m.end(1):].strip(" ).]:.\n")
        if not rest or _norm(rest) == _norm(options[letters.index(m.group(1))]):
            return letters.index(m.group(1))
    # 3) exact, order-preserving option text match; must be unique
    nt = _norm(text)
    hits = [i for i, o in enumerate(options) if _norm(o) and re.search(rf"(?<!\w){re.escape(_norm(o))}(?!\w)", nt)]
    if len(hits) > 1:  # prefer a hit that is not a substring of another hit
        hits = [i for i in hits if not any(i != j and _norm(options[i]) in _norm(options[j]) for j in hits)]
    if len(hits) == 1:
        return hits[0]
    # 4) last line is a single letter
    last = text.strip().splitlines()[-1].strip() if text.strip() else ""
    m = re.fullmatch(r"[\(\[]?([A-J])[\)\].]?", last)
    if m and m.group(1) in letters:
        return letters.index(m.group(1))
    return None


def accuracy(responses: list[str], options: list[list[str]], gold: list[int]) -> dict:
    sel = [parse_choice(r, o) for r, o in zip(responses, options)]
    correct = sum(1 for s, g in zip(sel, gold) if s is not None and s == g)
    return {"accuracy": correct / max(1, len(gold)), "unparsed": sum(s is None for s in sel), "n": len(gold)}
