"""End-to-end orchestrator for Lab 2 (variant 7-8)."""
from __future__ import annotations

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

from collections import defaultdict
from datetime import date

from analysis.compare_nlp import (
    make_comparison,
    save_comparison_csv,
    write_recommendation,
)
from analysis.drift import compute_drift, save_drift_csv, save_drift_text, save_top_csv
from analysis.frequency import top_n
from config import DATA, SOURCES, TOP_N, all_dates, week_of
from pipeline.common import load_raw_corpus, save_lines, save_text
from pipeline import nltk_pipeline, spacy_pipeline
from scrapers import korrespondent, pravda
from visualize.plots import plot_source


def step_scrape() -> None:
    print("\n=== Step 1: scraping 14 days of archives ===")
    dates = all_dates()
    pravda.scrape_period(dates)
    korrespondent.scrape_period(dates)


def _group_text_by_week(source: str) -> dict[str, list[str]]:
    raw = load_raw_corpus(source)
    weeks: dict[str, list[str]] = defaultdict(list)
    for it in raw:
        try:
            d = date.fromisoformat(it["date"])
        except (KeyError, ValueError):
            continue
        weeks[week_of(d)].append(f"{it.get('title', '')}. {it.get('lead', '')}".strip())
    return weeks


def _persist_bundle(stack: str, source: str, week: str, bundle) -> None:
    save_text("filtered", source, week, bundle.filtered, extra=stack)
    save_text("normalized", source, week, bundle.normalized, extra=stack)
    save_lines("tokens", f"{stack}/{source}", week, bundle.tokens_words, extra="words")
    save_lines("tokens", f"{stack}/{source}", week, bundle.tokens_sents, extra="sentences")
    third_key, third_value = _third_tokenization(stack, bundle)
    save_lines("tokens", f"{stack}/{source}", week, third_value, extra=third_key)
    save_lines("stopw_removed", f"{stack}/{source}", week, bundle.after_stopwords)
    save_lines("lemmas", f"{stack}/{source}", week, bundle.lemmas)
    save_lines("stems", f"{stack}/{source}", week, bundle.stems)


def _third_tokenization(stack: str, bundle) -> tuple[str, list[str]]:
    if stack == "nltk":
        return "bigrams", [" ".join(b) for b in bundle.tokens_bigrams]
    return "noun_chunks", bundle.tokens_chunks


def step_pipelines() -> dict[str, dict[str, dict[str, object]]]:
    print("\n=== Step 2: NLP pipelines (NLTK + spaCy) ===")
    bundles: dict[str, dict[str, dict[str, object]]] = {"nltk": {}, "spacy": {}}
    for source in SOURCES:
        weekly_text = {w: " ".join(items) for w, items in _group_text_by_week(source).items()}
        for stack, runner in [("nltk", nltk_pipeline.run_pipeline), ("spacy", spacy_pipeline.run_pipeline)]:
            bundles[stack].setdefault(source, {})
            for week, week_text in weekly_text.items():
                print(f"  [ok]     {stack} {source}/{week}: {len(week_text)} chars")
                bundle = runner(week_text)
                bundles[stack][source][week] = bundle
                _persist_bundle(stack, source, week, bundle)
    return bundles


def step_top_and_drift(bundles) -> None:
    print("\n=== Step 3: top-10 + week1 vs week2 drift ===")
    all_reports = []
    for stack in ("nltk", "spacy"):
        for source in SOURCES:
            per_week = bundles[stack].get(source, {})
            if "week1" not in per_week or "week2" not in per_week:
                print(f"  [skip]   {stack}/{source}: missing week")
                continue
            w1_lemmas = per_week["week1"].lemmas
            w2_lemmas = per_week["week2"].lemmas
            save_top_csv(source, stack, "week1", top_n(w1_lemmas, TOP_N))
            save_top_csv(source, stack, "week2", top_n(w2_lemmas, TOP_N))
            report = compute_drift(source, stack, w1_lemmas, w2_lemmas)
            save_drift_csv(report, DATA / "reports" / f"drift_{source}_{stack}.csv")
            all_reports.append(report)
    save_drift_text(all_reports, DATA / "reports" / "drift_summary.txt")


def step_visualize(bundles) -> None:
    print("\n=== Step 4: visualization (word clouds + bar charts) ===")
    for stack in ("nltk", "spacy"):
        for source in SOURCES:
            per_week = bundles[stack].get(source, {})
            w1 = set(w for w, _ in top_n(per_week.get("week1").lemmas, TOP_N)) if "week1" in per_week else set()
            w2 = set(w for w, _ in top_n(per_week.get("week2").lemmas, TOP_N)) if "week2" in per_week else set()
            emerged = w2 - w1
            for week in ("week1", "week2"):
                if week not in per_week:
                    continue
                highlight = emerged if week == "week2" else set()
                plot_source(source, stack, week, per_week[week].lemmas, highlight=highlight)


def step_compare(bundles) -> None:
    print("\n=== Step 5: bonus — NLTK vs spaCy comparison ===")
    rows = []
    for source in SOURCES:
        weekly_text = {w: " ".join(items) for w, items in _group_text_by_week(source).items()}
        for week, text in weekly_text.items():
            cmp = make_comparison(
                source,
                week,
                nltk_pipeline.run_pipeline,
                spacy_pipeline.run_pipeline,
                text,
            )
            rows.append(cmp)
            print(
                f"  [ok]     {source}/{week}: NLTK {cmp.nltk.duration_sec:.2f}s | "
                f"spaCy {cmp.spacy.duration_sec:.2f}s | jaccard={cmp.jaccard_top:.2f}"
            )
    save_comparison_csv(rows, DATA / "reports" / "compare_nlp.csv")
    write_recommendation(rows, DATA / "reports" / "compare_nlp_summary.txt")


def main() -> int:
    skip_scrape = "--skip-scrape" in sys.argv
    if not skip_scrape:
        step_scrape()
    else:
        print("\n=== Step 1: skipping scrape (--skip-scrape) ===")
    bundles = step_pipelines()
    step_top_and_drift(bundles)
    step_visualize(bundles)
    step_compare(bundles)
    print("\n[done] reports in data/reports/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
