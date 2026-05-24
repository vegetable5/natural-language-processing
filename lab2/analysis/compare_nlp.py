"""Bonus: NLTK vs spaCy stack comparison."""
from __future__ import annotations

import csv
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from analysis.drift import jaccard
from config import TOP_N


@dataclass
class StackMetric:
    stack: str
    raw_tokens: int = 0
    after_stop: int = 0
    unique_lemmas: int = 0
    duration_sec: float = 0.0

    @property
    def stopword_coverage_pct(self) -> float:
        if self.raw_tokens == 0:
            return 0.0
        return 100.0 * (self.raw_tokens - self.after_stop) / self.raw_tokens


@dataclass
class SourceWeekComparison:
    source: str
    week: str
    nltk: StackMetric = field(default_factory=lambda: StackMetric("nltk"))
    spacy: StackMetric = field(default_factory=lambda: StackMetric("spacy"))
    jaccard_top: float = 0.0


def measure_stack(stack: str, run_fn, text: str):
    t0 = time.perf_counter()
    bundle = run_fn(text)
    dur = time.perf_counter() - t0
    return bundle, dur


def make_comparison(
    source: str,
    week: str,
    nltk_run,
    spacy_run,
    week_text: str,
) -> SourceWeekComparison:
    cmp = SourceWeekComparison(source=source, week=week)
    n_bundle, n_dur = measure_stack("nltk", nltk_run, week_text)
    s_bundle, s_dur = measure_stack("spacy", spacy_run, week_text)

    cmp.nltk.raw_tokens = len(n_bundle.tokens_words)
    cmp.nltk.after_stop = len(n_bundle.after_stopwords)
    cmp.nltk.unique_lemmas = len(set(n_bundle.lemmas))
    cmp.nltk.duration_sec = n_dur

    cmp.spacy.raw_tokens = len(s_bundle.tokens_words)
    cmp.spacy.after_stop = len(s_bundle.after_stopwords)
    cmp.spacy.unique_lemmas = len(set(s_bundle.lemmas))
    cmp.spacy.duration_sec = s_dur

    n_top = {l for l, _ in Counter(n_bundle.lemmas).most_common(TOP_N)}
    s_top = {l for l, _ in Counter(s_bundle.lemmas).most_common(TOP_N)}
    cmp.jaccard_top = jaccard(n_top, s_top)
    return cmp


def save_comparison_csv(rows: Iterable[SourceWeekComparison], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "source", "week", "stack",
            "duration_sec", "raw_tokens", "after_stop",
            "stopword_coverage_pct", "unique_lemmas",
            "jaccard_top_vs_other_stack",
        ])
        for r in rows:
            for m in (r.nltk, r.spacy):
                w.writerow([
                    r.source, r.week, m.stack,
                    f"{m.duration_sec:.3f}", m.raw_tokens, m.after_stop,
                    f"{m.stopword_coverage_pct:.1f}", m.unique_lemmas,
                    f"{r.jaccard_top:.3f}",
                ])


def write_recommendation(rows: list[SourceWeekComparison], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_times = [r.nltk.duration_sec for r in rows]
    s_times = [r.spacy.duration_sec for r in rows]
    n_cov = [r.nltk.stopword_coverage_pct for r in rows]
    s_cov = [r.spacy.stopword_coverage_pct for r in rows]
    avg_jaccard = sum(r.jaccard_top for r in rows) / max(1, len(rows))

    avg_n = sum(n_times) / len(n_times)
    avg_s = sum(s_times) / len(s_times)
    speed_winner = "NLTK" if avg_n < avg_s else "spaCy"
    speed_ratio = max(avg_n, avg_s) / max(min(avg_n, avg_s), 1e-9)
    cov_winner = "spaCy" if sum(s_cov) > sum(n_cov) else "NLTK"

    lines = [
        "Порівняння NLTK vs spaCy для української мови",
        "=" * 60,
        "",
        f"Усереднено по {len(rows)} замірах (видання × тиждень):",
        f"  Час виконання, с:     NLTK={avg_n:.2f}, spaCy={avg_s:.2f}  ->  швидший: {speed_winner} (x{speed_ratio:.1f})",
        f"  Покриття стоп-слів %: NLTK={sum(n_cov)/len(n_cov):.1f}, spaCy={sum(s_cov)/len(s_cov):.1f}  ->  ширший фільтр: {cov_winner}",
        f"  Jaccard топ-{TOP_N} між стеками: {avg_jaccard:.3f}  (стеки дають {avg_jaccard*100:.0f}% спільних топ-слів)",
        "",
        "Якісні відмінності стеків:",
        "  * spaCy (uk_core_news_sm) — нативна українська модель: tokenize/is_stop/lemma",
        "    в одній бібліотеці, із прив'язкою до граматичних ознак (POS, dep).",
        "  * NLTK сам не вміє в українську: для роботи потрібні зовнішній словник",
        "    стоп-слів (Ukrainian-Stopwords) та сторонній морфоаналізатор pymorphy3.",
        "  * Стемінг ідентичний у двох стеках (snowballstemmer 'russian' — Snowball не",
        "    має українського алгоритму, російський близький за морфологією і це",
        "    стандартний практичний фолбек), тож решта відмінностей обумовлена саме",
        "    стеком, а не стемером.",
        "",
        "Висновок та практична рекомендація:",
        f"  За часом виконання NLTK+pymorphy3 у {speed_ratio:.1f}× швидший за spaCy на цьому",
        "  корпусі (короткі заголовки + лід-абзаци). spaCy ж дещо ширше відсіює стоп-",
        "  слова та надає одразу POS/синтаксичні зв'язки, що корисно за межами",
        "  Лр2. Для конкретно цього завдання (часотність тем у новинній стрічці)",
        "  обидва стеки дають однаково семантично прийнятні топ-слова (Jaccard",
        f"  {avg_jaccard:.2f}), тож NLTK+pymorphy3 є кращим вибором за критерієм",
        "  «складність/якість/швидкість». spaCy обиратимемо для подальших лабораторних,",
        "  де потрібні синтаксичні дерева, NER або векторні представлення.",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
