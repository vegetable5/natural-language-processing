"""Wikipedia scraper: 3 topics x 2 languages -> cached text files."""
from __future__ import annotations

import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

try:
    import wikipediaapi
except ImportError as e:
    raise SystemExit("Install: pip install wikipedia-api") from e


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

USER_AGENT = "NLP-Lab3-Topic-Classifier/1.0 (educational; contact: student@kpi.ua)"

SEEDS = {
    "uk": {
        "radio_electronics": [
            "Радіоелектроніка", "Транзистор", "Інтегральна мікросхема",
            "Підсилювач", "Антена", "Резистор", "Конденсатор", "Діод",
        ],
        "programming": [
            "Програмування", "Алгоритм", "Python",
            "Об'єктно-орієнтоване програмування", "Компілятор",
            "Структура даних", "Функціональне програмування", "Мова програмування",
        ],
        "mechanical_engineering": [
            "Машинобудування", "Двигун внутрішнього згоряння", "Підшипник",
            "Трибологія", "Зубчасте колесо", "Турбіна",
            "Гідравлічний привод", "Метал",
        ],
    },
    "en": {
        "radio_electronics": [
            "Radio electronics", "Transistor", "Integrated circuit",
            "Amplifier", "Antenna (radio)", "Resistor", "Capacitor", "Diode",
        ],
        "programming": [
            "Computer programming", "Algorithm", "Python (programming language)",
            "Object-oriented programming", "Compiler", "Data structure",
            "Functional programming", "Programming language",
        ],
        "mechanical_engineering": [
            "Mechanical engineering", "Internal combustion engine",
            "Bearing (mechanical)", "Tribology", "Gear", "Turbine",
            "Hydraulic drive system", "Metal",
        ],
    },
}


def _safe_filename(title: str) -> str:
    bad = '<>:"/\\|?*'
    return "".join("_" if c in bad else c for c in title).strip(" .") + ".txt"


def fetch_article(wiki: "wikipediaapi.Wikipedia", title: str) -> str | None:
    page = wiki.page(title)
    if not page.exists():
        print(f"  [missed] {title}")
        return None
    text = page.text
    if len(text) < 500:
        print(f"  [skip]   {title} (too short: {len(text)} chars)")
        return None
    return text


def scrape_lang(lang: str, sleep_sec: float = 0.6, force: bool = False) -> None:
    wiki = wikipediaapi.Wikipedia(user_agent=USER_AGENT, language=lang)
    for topic, titles in SEEDS[lang].items():
        topic_dir = DATA_DIR / f"corpus_{lang}" / topic
        topic_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[{lang}/{topic}] {len(titles)} articles -> {topic_dir}")
        for title in titles:
            fpath = topic_dir / _safe_filename(title)
            if fpath.exists() and not force:
                print(f"  [cache]  {fpath.name}")
                continue
            text = fetch_article(wiki, title)
            if text is None:
                continue
            fpath.write_text(text, encoding="utf-8")
            print(f"  [ok]     {fpath.name} ({len(text)} chars)")
            time.sleep(sleep_sec)


def main() -> None:
    for lang in ("uk", "en"):
        scrape_lang(lang)
    print("\n[done]")


if __name__ == "__main__":
    main()
