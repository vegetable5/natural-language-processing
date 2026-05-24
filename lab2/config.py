from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

PERIOD_END = date(2026, 5, 13)
PERIOD_START = PERIOD_END - timedelta(days=13)

WEEK1_END = PERIOD_START + timedelta(days=6)
WEEK2_START = WEEK1_END + timedelta(days=1)


def all_dates() -> list[date]:
    return [PERIOD_START + timedelta(days=i) for i in range(14)]


def week_of(d: date) -> str:
    return "week1" if d <= WEEK1_END else "week2"


SOURCES = ("pravda", "korrespondent")

PRAVDA_ARCHIVE_URL = "https://www.pravda.com.ua/archives/date_{ddmmYYYY}/"
KORRESPONDENT_ARCHIVE_URL = "https://ua.korrespondent.net/all/{YYYY}/{month_name}/{DD}/"

KORRESPONDENT_MONTH = {
    1: "jan", 2: "feb", 3: "mar", 4: "apr", 5: "may", 6: "jun",
    7: "jul", 8: "aug", 9: "sep", 10: "oct", 11: "nov", 12: "dec",
}

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36"
)
REQUEST_TIMEOUT = 15
REQUEST_DELAY_SEC = 0.7

TOP_N = 10
MIN_TOKEN_LEN = 3
