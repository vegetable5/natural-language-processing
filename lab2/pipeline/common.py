"""Shared text filtration & normalization helpers."""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

from config import DATA, MIN_TOKEN_LEN


_NOISE_PATTERNS = [
    re.compile(r"<[^>]+>"),
    re.compile(r"https?://\S+"),
    re.compile(r"\b[\w.+-]+@[\w.-]+\.\w+\b"),
    re.compile(r"[\d]+"),
]

_PUNCT_TABLE = str.maketrans(
    "",
    "",
    r""".,?!«»"'`’():;–—-…/\\|*&^%$#@~+=[]{}<>""",
)


def load_ua_stopwords(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {w.strip().lower() for w in path.read_text(encoding="utf-8").splitlines() if w.strip()}


def filter_noise(text: str) -> str:
    text = text.replace("\xa0", " ").replace("​", " ")
    text = text.replace("\n", " ").replace("\r", " ").replace("\t", " ")
    for pat in _NOISE_PATTERNS:
        text = pat.sub(" ", text)
    text = text.translate(_PUNCT_TABLE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return text.casefold().strip()


def is_meaningful(token: str, min_len: int = MIN_TOKEN_LEN) -> bool:
    if len(token) < min_len:
        return False
    return any(ch.isalpha() for ch in token)


def load_raw_corpus(source: str) -> list[dict]:
    raw_dir = DATA / "raw" / source
    items: list[dict] = []
    for path in sorted(raw_dir.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for it in payload.get("items", []):
            items.append(it)
    return items


def save_text(stage: str, source: str, week: str, content: str, extra: str | None = None) -> Path:
    out_dir = DATA / stage / source
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{extra}" if extra else ""
    path = out_dir / f"{week}{suffix}.txt"
    path.write_text(content, encoding="utf-8")
    return path


def save_lines(stage: str, source: str, week: str, lines: list[str], extra: str | None = None) -> Path:
    return save_text(stage, source, week, "\n".join(lines), extra=extra)


def save_json(stage: str, source: str, week: str, payload, extra: str | None = None) -> Path:
    out_dir = DATA / stage / source
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{extra}" if extra else ""
    path = out_dir / f"{week}{suffix}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
