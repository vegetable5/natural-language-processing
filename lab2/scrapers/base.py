from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Iterable

import requests

from config import REQUEST_DELAY_SEC, REQUEST_TIMEOUT, USER_AGENT


@dataclass
class NewsItem:
    title: str
    lead: str
    date: str
    url: str
    source: str

    @property
    def text(self) -> str:
        if self.lead and self.lead != self.title:
            return f"{self.title}. {self.lead}"
        return self.title


@dataclass
class DayResult:
    source: str
    date: str
    url: str
    items: list[NewsItem] = field(default_factory=list)
    error: str | None = None

    def to_json(self) -> str:
        return json.dumps(
            {
                "source": self.source,
                "date": self.date,
                "url": self.url,
                "error": self.error,
                "items": [asdict(i) for i in self.items],
            },
            ensure_ascii=False,
            indent=2,
        )


def http_get(url: str) -> requests.Response:
    headers = {"User-Agent": USER_AGENT, "Accept-Language": "uk,en;q=0.7"}
    return requests.get(url, headers=headers, timeout=REQUEST_TIMEOUT)


def polite_sleep() -> None:
    time.sleep(REQUEST_DELAY_SEC)


def save_day(out_dir: Path, day: DayResult) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{day.date}.json"
    path.write_text(day.to_json(), encoding="utf-8")
    return path


def iter_dates(dates: Iterable[date]) -> Iterable[date]:
    yield from dates
