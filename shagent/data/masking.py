"""Strip label-naming words from free text (see TextMasking in the contract)."""

from __future__ import annotations

import re
from collections.abc import Iterable

import pandas as pd


def _singular(word: str) -> str:
    if re.search(r"(ches|shes|sses|xes)$", word):
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        return word[:-1]
    return word


def mask_terms(values: Iterable[str], extra: Iterable[str] = ()) -> list[str]:
    """Phrases to remove: each category name, its no-space/no-hyphen form, and its head noun.

    The head noun is the last word ("Casual Shoes" -> "shoes"), never inner words,
    so "Perfume and Body Mist" does not remove "and" or "body" from other titles.
    """
    terms: set[str] = set()
    for raw in [*values, *extra]:
        v = str(raw).lower().strip()
        if not v:
            continue
        words = v.split()
        for form in (v, v.replace(" ", ""), v.replace("-", ""), v.replace(" ", "-")):
            terms.add(form)
            terms.add(_singular(form))
        terms.add(words[-1])
        terms.add(_singular(words[-1]))
    terms.discard("")
    return sorted(terms, key=len, reverse=True)  # longest first: "casual shoes" before "shoes"


def build_pattern(terms: list[str]) -> re.Pattern:
    alt = "|".join(re.escape(t) for t in terms)
    # optional plural "s"/"es"; (?<![\w-]) / (?![\w-]) keep "t-shirt" from matching inside words
    return re.compile(rf"(?<![\w-])(?:{alt})(?:e?s)?(?![\w-])", flags=re.IGNORECASE)


def mask_text(text: pd.Series, pattern: re.Pattern) -> pd.Series:
    out = text.astype(str).str.replace(pattern, " ", regex=True)
    out = out.str.replace(r"\s*[-/&,]\s*$", "", regex=True)  # dangling separators at the end
    return out.str.replace(r"\s+", " ", regex=True).str.strip()
