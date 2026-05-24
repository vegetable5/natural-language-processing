"""Text cleaning, tokenization and stop-word removal for Ukrainian/Russian content."""
from __future__ import annotations

import re
from pathlib import Path


MIN_TOKEN_LEN = 3
WORD_RE = re.compile(r"[А-Яа-яЇїІіЄєҐґA-Za-z'’]{2,}")


def load_ua_stopwords(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {w.strip().lower() for w in path.read_text(encoding="utf-8").splitlines() if w.strip()}


def clean_text(raw: str) -> str:
    text = re.sub(r"<[^>]+>", " ", raw)
    text = re.sub(r"\d+[:.]?\d*", " ", text)
    text = text.replace("\n", " ").replace("\t", " ").replace("\xa0", " ").lower()
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    return WORD_RE.findall(text)


def remove_stopwords(tokens: list[str], stopwords: set[str]) -> list[str]:
    return [t for t in tokens if t not in stopwords and len(t) >= MIN_TOKEN_LEN]


def filter_pipeline(raw: str, stopwords: set[str]) -> list[str]:
    return remove_stopwords(tokenize(clean_text(raw)), stopwords)
