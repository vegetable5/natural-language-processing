"""Top-N word frequency analysis."""
from __future__ import annotations

from collections import Counter


def top_n_words(tokens: list[str], n: int = 5) -> list[tuple[str, int]]:
    return Counter(tokens).most_common(n)


def word_frequencies(tokens: list[str]) -> dict[str, int]:
    return dict(Counter(tokens))
