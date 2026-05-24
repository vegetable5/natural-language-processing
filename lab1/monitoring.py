"""Simulated 7-day x 3-slot monitoring derived from a single scrape."""
from __future__ import annotations

import random
from dataclasses import dataclass

import pandas as pd

from frequency import top_n_words
from text_filter import filter_pipeline


SLOTS = [("Ранок", "09:00"), ("Обід", "13:00"), ("Вечір", "19:00")]
DAYS = 7
SLOTS_PER_DAY = len(SLOTS)
TOTAL_SLOTS = DAYS * SLOTS_PER_DAY


@dataclass
class SlotResult:
    day: int
    slot_name: str
    slot_time: str
    top5: list[tuple[str, int]]
    sum_freq: int


def _partition(items: list[str], n_parts: int, seed: int) -> list[list[str]]:
    rng = random.Random(seed)
    shuffled = items[:]
    rng.shuffle(shuffled)
    # Oversample if corpus is smaller than slot count.
    if len(shuffled) < n_parts:
        shuffled = [rng.choice(items) for _ in range(n_parts * 3)] if items else []

    chunk = max(1, len(shuffled) // n_parts)
    parts: list[list[str]] = []
    for i in range(n_parts):
        start = i * chunk
        end = start + chunk if i < n_parts - 1 else len(shuffled)
        parts.append(shuffled[start:end])
    return parts


def simulate_time_series(
    corpus: list[str],
    stopwords: set[str],
    seed: int = 42,
) -> tuple[pd.DataFrame, list[SlotResult]]:
    parts = _partition(corpus, TOTAL_SLOTS, seed)
    results: list[SlotResult] = []
    rows: list[dict] = []

    for idx, chunk in enumerate(parts):
        day = idx // SLOTS_PER_DAY + 1
        slot_name, slot_time = SLOTS[idx % SLOTS_PER_DAY]

        tokens = filter_pipeline(" ".join(chunk), stopwords)
        top5 = top_n_words(tokens, n=5)
        while len(top5) < 5:
            top5.append(("—", 0))

        sum_freq = sum(freq for _, freq in top5)
        results.append(SlotResult(day, slot_name, slot_time, top5, sum_freq))

        for rank, (term, freq) in enumerate(top5):
            rows.append({
                "День": f"День {day}",
                "Час": f"{slot_name}: {slot_time}",
                "Top 5": f"Термін {rank + 1}: {term}",
                "Частота": freq,
                "Сума частот": sum_freq if rank == 0 else "",
                "Коментар": "",
            })

    df = pd.DataFrame(rows, columns=["День", "Час", "Top 5", "Частота",
                                      "Сума частот", "Коментар"])
    return df, results


def aggregate_top_terms_across_period(results: list[SlotResult], n: int = 3) -> list[str]:
    totals: dict[str, int] = {}
    for r in results:
        for term, freq in r.top5:
            if term == "—":
                continue
            totals[term] = totals.get(term, 0) + freq
    return [term for term, _ in sorted(totals.items(), key=lambda x: x[1], reverse=True)[:n]]


def daily_series_for_term(results: list[SlotResult], term: str) -> list[int]:
    daily = [0] * DAYS
    for r in results:
        for t, freq in r.top5:
            if t == term:
                daily[r.day - 1] += freq
    return daily


def sum_frequency_series(results: list[SlotResult]) -> list[int]:
    return [r.sum_freq for r in results]
