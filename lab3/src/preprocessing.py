"""NLP pipeline: clean -> tokenize -> stopwords -> lemmatize -> POS-filter."""

from __future__ import annotations

import re
import sys
from functools import lru_cache
from pathlib import Path

import nltk
import spacy

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")


PROJECT_ROOT = Path(__file__).resolve().parent.parent

KEEP_POS = {"NOUN", "ADJ", "VERB", "PROPN"}

_NLTK_READY = False


def _ensure_nltk() -> None:
    global _NLTK_READY
    if _NLTK_READY:
        return
    for pkg in ("punkt", "punkt_tab", "stopwords"):
        nltk.download(pkg, quiet=True)
    _NLTK_READY = True


@lru_cache(maxsize=2)
def get_nlp(lang: str) -> spacy.language.Language:
    model = {"en": "en_core_web_sm", "uk": "uk_core_news_sm"}[lang]
    return spacy.load(model, disable=["ner", "parser"])


def load_ua_stopwords(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {w.strip().lower() for w in path.read_text(encoding="utf-8").splitlines() if w.strip()}


@lru_cache(maxsize=2)
def get_stopwords(lang: str) -> frozenset[str]:
    if lang == "en":
        _ensure_nltk()
        from nltk.corpus import stopwords
        return frozenset(stopwords.words("english"))
    if lang == "uk":
        return frozenset(load_ua_stopwords(PROJECT_ROOT / "ua_stopwords.txt"))
    raise ValueError(f"Unsupported lang: {lang}")


def clean_text(text: str) -> str:
    text = text.replace("\n", " ").replace("\r", " ")
    text = re.sub(r"[\d]+", " ", text)
    text = re.sub(r"[^\w\s']", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


def preprocess(text: str, lang: str, *, pos_filter: bool = True) -> list[str]:
    cleaned = clean_text(text)
    if not cleaned:
        return []
    nlp = get_nlp(lang)
    stop = get_stopwords(lang)
    doc = nlp(cleaned)
    out: list[str] = []
    for token in doc:
        if token.is_space or token.is_punct:
            continue
        lemma = token.lemma_.lower().strip()
        if not lemma or len(lemma) < 2:
            continue
        if lemma in stop or token.text.lower() in stop:
            continue
        if pos_filter and token.pos_ not in KEEP_POS:
            continue
        out.append(lemma)
    return out


def load_corpus(lang: str) -> dict[str, list[tuple[str, str]]]:
    base = PROJECT_ROOT / "data" / f"corpus_{lang}"
    if not base.exists():
        raise FileNotFoundError(f"{base} — run wiki_scraper.py first")
    out: dict[str, list[tuple[str, str]]] = {}
    for topic_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        files = []
        for fpath in sorted(topic_dir.glob("*.txt")):
            files.append((fpath.stem, fpath.read_text(encoding="utf-8")))
        out[topic_dir.name] = files
    return out


def preprocess_corpus(
    corpus: dict[str, list[tuple[str, str]]],
    lang: str,
    *,
    pos_filter: bool = True,
) -> dict[str, list[list[str]]]:
    out: dict[str, list[list[str]]] = {}
    for topic, docs in corpus.items():
        out[topic] = [preprocess(text, lang, pos_filter=pos_filter) for _, text in docs]
    return out


if __name__ == "__main__":
    samples = {
        "uk": "Транзистор є основним елементом сучасних інтегральних мікросхем і підсилювачів.",
        "en": "The transistor is a fundamental component of modern integrated circuits and amplifiers.",
    }
    for lang, text in samples.items():
        print(f"\n[{lang}]")
        print(f"  input:  {text}")
        print(f"  tokens: {preprocess(text, lang)}")
