"""NLP Lab 1: scrape -> filter -> monitor -> trend -> forecast. Level II + bonus ***."""
from __future__ import annotations

import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

from monitoring import (
    aggregate_top_terms_across_period,
    daily_series_for_term,
    simulate_time_series,
    sum_frequency_series,
)
from frequency import word_frequencies
from scraper import scrape_pravda, scrape_rbc
from text_filter import filter_pipeline, load_ua_stopwords
from trend_forecast import analyze_series
from visualization import (
    plot_line_chart,
    plot_top3_trends,
    plot_trend_forecast,
    plot_wordcloud,
)


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
STOPWORDS_PATH = BASE_DIR / "ua_stopwords.txt"


def run():
    OUTPUT_DIR.mkdir(exist_ok=True)
    stopwords = load_ua_stopwords(STOPWORDS_PATH)
    print(f"[init] stopwords loaded: {len(stopwords)}")

    # Level I: scrape + filter + save
    print("\n=== Level I: scrape + filter ===")
    rbc = scrape_rbc(OUTPUT_DIR / "raw_rbc.txt")
    pravda = scrape_pravda(OUTPUT_DIR / "raw_pravda.txt")

    filtered = {
        "rbc.ua": filter_pipeline(" ".join(rbc), stopwords),
        "pravda.com.ua": filter_pipeline(" ".join(pravda), stopwords),
    }
    (OUTPUT_DIR / "filtered_news.json").write_text(
        json.dumps(filtered, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print(f"  [ok]     tokens: rbc={len(filtered['rbc.ua'])} "
          f"pravda={len(filtered['pravda.com.ua'])}")

    # Level II: monitoring -> CSV + viz + trend/forecast
    print("\n=== Level II: monitoring simulation ===")
    corpus = rbc + pravda
    df, slot_results = simulate_time_series(corpus, stopwords)
    df.to_csv(OUTPUT_DIR / "monitoring.csv", index=False, encoding="utf-8-sig")
    print(f"  [ok]     monitoring table: {len(df)} rows")

    all_tokens = [term for r in slot_results for term, freq in r.top5
                   if term != "—" for _ in range(freq)]
    plot_wordcloud(word_frequencies(all_tokens), OUTPUT_DIR / "wordcloud.png",
                    title="Top-5 терміни за весь період моніторингу")

    sum_series = sum_frequency_series(slot_results)
    x_labels = [f"Д{r.day} {r.slot_name}" for r in slot_results]
    plot_line_chart(x_labels, sum_series, OUTPUT_DIR / "line_chart_sum.png",
                     title="Сума частот top-5 термінів по 21 слоту моніторингу")

    sum_result = analyze_series(sum_series, steps_ahead=21, label="sum_freq")
    plot_trend_forecast(sum_series, sum_result.trend, sum_result.forecast,
                         OUTPUT_DIR / "trend_forecast_sum.png",
                         title="Тренд і прогноз суми частот на тиждень",
                         r2=sum_result.r2)

    # Bonus ***: top-3 terms across the period, daily trend + forecast each
    print("\n=== Bonus***: top-3 terms across period ===")
    top3 = aggregate_top_terms_across_period(slot_results, n=3)
    print(f"  [ok]     top3: {top3}")

    top3_data = {}
    for term in top3:
        daily = daily_series_for_term(slot_results, term)
        result = analyze_series(daily, steps_ahead=7, label=f"'{term}'")
        top3_data[term] = {
            "observed": daily,
            "trend": result.trend,
            "forecast": result.forecast,
            "r2": result.r2,
        }
    plot_top3_trends(top3_data, OUTPUT_DIR / "top3_trends.png")

    print("\n[done] all outputs in:", OUTPUT_DIR)


if __name__ == "__main__":
    run()
