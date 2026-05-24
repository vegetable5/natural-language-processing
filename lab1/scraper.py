"""News scraping (Ukrainian sources) with optional fallback to bundled examples."""
from __future__ import annotations

from pathlib import Path

import requests
from bs4 import BeautifulSoup


HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36"
    )
}

RBC_URL = "https://www.rbc.ua"
PRAVDA_URL = "https://www.pravda.com.ua/news/"

FALLBACK_DIR = Path(__file__).resolve().parent.parent / "Lab_work_1" / "parsing"


def _fetch(url: str) -> str | None:
    try:
        response = requests.get(url, headers=HEADERS, timeout=10)
        if response.status_code == 200:
            return response.text
        print(f"  [skip]   HTTP {response.status_code} {url}")
    except requests.RequestException as exc:
        print(f"  [skip]   request failed {url}: {exc}")
    return None


def _load_fallback(filename: str) -> str:
    path = FALLBACK_DIR / filename
    if path.exists():
        print(f"  [cache]  fallback {path.name}")
        return path.read_text(encoding="utf-8")
    return ""


def _extract(html: str, class_name: str) -> list[str]:
    soup = BeautifulSoup(html, "lxml")
    return [
        b.get_text(separator=" ", strip=True)
        for b in soup.find_all("div", class_=class_name)
        if b.get_text(strip=True)
    ]


def scrape_rbc(output_path: Path) -> list[str]:
    html = _fetch(RBC_URL)
    headlines = _extract(html, "newsline") if html else []
    if not headlines:
        # test_1.txt was scraped from rbc.ua — Ukrainian content, safe fallback
        raw = _load_fallback("test_1.txt")
        headlines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    output_path.write_text("\n".join(headlines), encoding="utf-8")
    print(f"  [ok]     rbc.ua: {len(headlines)} items")
    return headlines


def scrape_pravda(output_path: Path) -> list[str]:
    html = _fetch(PRAVDA_URL)
    headlines = _extract(html, "article_news_list") if html else []
    output_path.write_text("\n".join(headlines), encoding="utf-8")
    print(f"  [ok]     pravda.com.ua: {len(headlines)} items")
    return headlines
