"""spaCy (uk_core_news_sm) + snowballstemmer pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import snowballstemmer

from config import MIN_TOKEN_LEN
from pipeline.common import filter_noise, is_meaningful, normalize


_NLP = None
_STEMMER = None


def nlp():
    global _NLP
    if _NLP is None:
        import spacy

        try:
            _NLP = spacy.load("uk_core_news_sm")
        except OSError as exc:
            raise RuntimeError(
                "spaCy model 'uk_core_news_sm' is missing. "
                "Install with: python -m spacy download uk_core_news_sm"
            ) from exc
    return _NLP


def stemmer():
    global _STEMMER
    if _STEMMER is None:
        _STEMMER = snowballstemmer.stemmer("russian")
    return _STEMMER


def tokenize_words(doc) -> list[str]:
    return [t.text for t in doc]


def tokenize_sentences(doc) -> list[str]:
    return [s.text.strip() for s in doc.sents if s.text.strip()]


def tokenize_noun_chunks(doc) -> list[str]:
    try:
        return [c.text for c in doc.noun_chunks]
    except (NotImplementedError, ValueError):
        return [e.text for e in doc.ents]


def remove_stopwords(doc) -> list[str]:
    return [
        t.text
        for t in doc
        if not t.is_stop and not t.is_punct and not t.is_space and is_meaningful(t.text)
    ]


def lemmatize(doc) -> list[str]:
    return [
        t.lemma_
        for t in doc
        if not t.is_stop and not t.is_punct and not t.is_space and is_meaningful(t.lemma_)
    ]


def stem(tokens: Iterable[str]) -> list[str]:
    return stemmer().stemWords(list(tokens))


@dataclass
class StageBundle:
    filtered: str = ""
    normalized: str = ""
    tokens_words: list[str] = field(default_factory=list)
    tokens_sents: list[str] = field(default_factory=list)
    tokens_chunks: list[str] = field(default_factory=list)
    after_stopwords: list[str] = field(default_factory=list)
    lemmas: list[str] = field(default_factory=list)
    stems: list[str] = field(default_factory=list)


def run_pipeline(text: str) -> StageBundle:
    bundle = StageBundle()
    bundle.filtered = filter_noise(text)
    bundle.normalized = normalize(bundle.filtered)
    doc_full = nlp()(bundle.filtered)
    doc_norm = nlp()(bundle.normalized)
    bundle.tokens_words = tokenize_words(doc_norm)
    bundle.tokens_sents = tokenize_sentences(doc_full)
    bundle.tokens_chunks = tokenize_noun_chunks(doc_full)
    bundle.after_stopwords = remove_stopwords(doc_norm)
    bundle.after_stopwords = [t for t in bundle.after_stopwords if len(t) >= MIN_TOKEN_LEN]
    bundle.lemmas = [l for l in lemmatize(doc_norm) if len(l) >= MIN_TOKEN_LEN]
    bundle.stems = stem(bundle.after_stopwords)
    return bundle
