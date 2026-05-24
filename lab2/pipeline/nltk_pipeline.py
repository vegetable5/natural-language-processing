"""NLTK + pymorphy3 (uk) + snowballstemmer pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import nltk
import snowballstemmer
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.util import ngrams

from config import MIN_TOKEN_LEN, ROOT
from pipeline.common import filter_noise, is_meaningful, load_ua_stopwords, normalize


def _ensure_nltk_data() -> None:
    for resource in ("punkt", "punkt_tab"):
        try:
            nltk.data.find(f"tokenizers/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)


_STOPWORDS: set[str] | None = None
_MORPH = None
_STEMMER = None


def stopwords() -> set[str]:
    global _STOPWORDS
    if _STOPWORDS is None:
        _STOPWORDS = load_ua_stopwords(ROOT / "ua_stopwords.txt")
    return _STOPWORDS


def morph():
    global _MORPH
    if _MORPH is None:
        import pymorphy3

        _MORPH = pymorphy3.MorphAnalyzer(lang="uk")
    return _MORPH


def stemmer():
    global _STEMMER
    if _STEMMER is None:
        _STEMMER = snowballstemmer.stemmer("russian")
    return _STEMMER


def tokenize_words(text: str) -> list[str]:
    _ensure_nltk_data()
    return word_tokenize(text)


def tokenize_sentences(text: str) -> list[str]:
    _ensure_nltk_data()
    return sent_tokenize(text)


def tokenize_bigrams(tokens: list[str]) -> list[tuple[str, str]]:
    return list(ngrams(tokens, 2))


def remove_stopwords(tokens: Iterable[str]) -> list[str]:
    sw = stopwords()
    return [t for t in tokens if t.casefold() not in sw and is_meaningful(t)]


def lemmatize(tokens: Iterable[str]) -> list[str]:
    m = morph()
    out: list[str] = []
    for t in tokens:
        parsed = m.parse(t)
        out.append(parsed[0].normal_form if parsed else t)
    return out


def stem(tokens: Iterable[str]) -> list[str]:
    return stemmer().stemWords(list(tokens))


@dataclass
class StageBundle:
    filtered: str = ""
    normalized: str = ""
    tokens_words: list[str] = field(default_factory=list)
    tokens_sents: list[str] = field(default_factory=list)
    tokens_bigrams: list[tuple[str, str]] = field(default_factory=list)
    after_stopwords: list[str] = field(default_factory=list)
    lemmas: list[str] = field(default_factory=list)
    stems: list[str] = field(default_factory=list)


def run_pipeline(text: str) -> StageBundle:
    bundle = StageBundle()
    bundle.filtered = filter_noise(text)
    bundle.normalized = normalize(bundle.filtered)
    bundle.tokens_words = tokenize_words(bundle.normalized)
    bundle.tokens_sents = tokenize_sentences(bundle.filtered)
    bundle.tokens_bigrams = tokenize_bigrams(bundle.tokens_words)
    bundle.after_stopwords = remove_stopwords(bundle.tokens_words)
    bundle.after_stopwords = [t for t in bundle.after_stopwords if len(t) >= MIN_TOKEN_LEN]
    bundle.lemmas = lemmatize(bundle.after_stopwords)
    bundle.stems = stem(bundle.after_stopwords)
    return bundle
