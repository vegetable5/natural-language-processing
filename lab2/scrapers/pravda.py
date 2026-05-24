"""Scraper for https://www.pravda.com.ua archive pages by date."""
from __future__ import annotations

from datetime import date
from pathlib import Path

from bs4 import BeautifulSoup

from config import DATA, PRAVDA_ARCHIVE_URL
from scrapers.base import DayResult, NewsItem, http_get, polite_sleep, save_day


SOURCE = "pravda"


def _archive_url(d: date) -> str:
    return PRAVDA_ARCHIVE_URL.format(ddmmYYYY=d.strftime("%d%m%Y"))


def _parse_day(html: str, d: date, url: str) -> DayResult:
    soup = BeautifulSoup(html, "lxml")
    items: list[NewsItem] = []
    seen: set[str] = set()

    for block in soup.select("div.article"):
        title_el = block.find(["h3", "h2", "a"])
        title = title_el.get_text(" ", strip=True) if title_el else block.get_text(" ", strip=True)
        if not title or len(title) < 12:
            continue
        link_el = block.find("a", href=True)
        href = link_el["href"] if link_el else ""
        if href.startswith("/"):
            href = "https://www.pravda.com.ua" + href

        all_text = block.get_text(" ", strip=True)
        lead = all_text[len(title):].strip(" .,;:-—") if all_text.startswith(title) else ""

        key = title.strip()
        if key in seen:
            continue
        seen.add(key)

        items.append(
            NewsItem(
                title=title,
                lead=lead,
                date=d.isoformat(),
                url=href,
                source=SOURCE,
            )
        )
    return DayResult(source=SOURCE, date=d.isoformat(), url=url, items=items)


def scrape_day(d: date) -> DayResult:
    url = _archive_url(d)
    try:
        resp = http_get(url)
    except Exception as exc:
        return DayResult(source=SOURCE, date=d.isoformat(), url=url, error=f"request failed: {exc}")
    if resp.status_code != 200:
        return DayResult(
            source=SOURCE,
            date=d.isoformat(),
            url=url,
            error=f"HTTP {resp.status_code}",
        )
    return _parse_day(resp.text, d, url)


def scrape_period(dates: list[date]) -> list[Path]:
    out_dir: Path = DATA / "raw" / SOURCE
    written: list[Path] = []
    for d in dates:
        day = scrape_day(d)
        written.append(save_day(out_dir, day))
        if day.error:
            print(f"  [skip]   pravda {d.isoformat()}: {day.error}")
        else:
            print(f"  [ok]     pravda {d.isoformat()}: items={len(day.items)}")
        polite_sleep()
    return written
