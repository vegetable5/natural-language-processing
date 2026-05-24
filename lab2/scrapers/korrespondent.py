"""Scraper for https://ua.korrespondent.net/all/YYYY/MONTH/DD/ archives."""
from __future__ import annotations

from datetime import date
from pathlib import Path

from bs4 import BeautifulSoup

from config import DATA, KORRESPONDENT_ARCHIVE_URL, KORRESPONDENT_MONTH
from scrapers.base import DayResult, NewsItem, http_get, polite_sleep, save_day


SOURCE = "korrespondent"


def _archive_url(d: date) -> str:
    return KORRESPONDENT_ARCHIVE_URL.format(
        YYYY=d.year,
        month_name=KORRESPONDENT_MONTH[d.month],
        DD=f"{d.day:02d}",
    )


def _parse_day(html: str, d: date, url: str) -> DayResult:
    soup = BeautifulSoup(html, "lxml")
    items: list[NewsItem] = []
    seen: set[str] = set()

    for block in soup.select("div.article"):
        link_el = block.find("a", href=True)
        title_el = block.find(["h2", "h3"]) or link_el
        title = title_el.get_text(" ", strip=True) if title_el else ""
        if not title or len(title) < 8:
            full = block.get_text(" ", strip=True)
            title = full[:140].strip()
        href = link_el["href"] if link_el else ""
        if href.startswith("/"):
            href = "https://ua.korrespondent.net" + href

        all_text = block.get_text(" ", strip=True)
        lead = all_text[len(title):].strip(" .,;:-—") if all_text.startswith(title) else ""

        key = title.strip()
        if not key or key in seen:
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
            print(f"  [skip]   korrespondent {d.isoformat()}: {day.error}")
        else:
            print(f"  [ok]     korrespondent {d.isoformat()}: items={len(day.items)}")
        polite_sleep()
    return written
