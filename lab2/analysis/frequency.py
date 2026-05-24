"""Top-N keyword extraction (frequency + TF-IDF)."""
from __future__ import annotations

from collections import Counter
from typing import Iterable, Sequence

from config import TOP_N


def top_n(tokens: Iterable[str], n: int = TOP_N) -> list[tuple[str, int]]:
    return Counter(tokens).most_common(n)


def tfidf_keywords(docs_per_day: Sequence[Sequence[str]], n: int = TOP_N) -> list[tuple[str, float]]:
    from sklearn.feature_extraction.text import TfidfVectorizer

    corpus = [" ".join(tokens) for tokens in docs_per_day]
    corpus = [c for c in corpus if c]
    if not corpus:
        return []
    vec = TfidfVectorizer(token_pattern=r"\S+")
    matrix = vec.fit_transform(corpus)
    scores = matrix.sum(axis=0).A1
    vocab = vec.get_feature_names_out()
    pairs = sorted(zip(vocab, scores), key=lambda kv: kv[1], reverse=True)
    return pairs[:n]
