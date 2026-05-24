# NLP Lab 1 — Ukrainian News Monitoring & Trend Forecasting

**Course:** Analysis and Processing of Natural Language (KPI / Sigma Software)
**Level:** II + bonus *** (max 12 points)

## What it does

1. Scrapes Ukrainian news headlines from **rbc.ua** and **pravda.com.ua**.
2. Cleans and tokenizes text; removes stopwords.
3. Simulates a **7-day × 3-slot** monitoring schedule (21 time points) by partitioning the corpus with a fixed seed for reproducibility.
4. Computes **top-5 terms** per slot and saves the result to `output/monitoring.csv`.
5. Fits a **least-squares polynomial trend** (degree 2) to the sum-of-frequencies series and forecasts one week ahead.
6. **(Bonus ***)** Finds the top-3 terms across the whole period and produces individual trend + forecast plots for each.

## Sources

| Site | Language | CSS selector |
|------|----------|--------------|
| rbc.ua | Ukrainian | `div.newsline` |
| pravda.com.ua | Ukrainian | `div.article_news_list` |

## Requirements

```
pip install -r requirements.txt
```

Python 3.9+. All dependencies are listed in `requirements.txt`.

## Run

```
cd solution
python main.py
```

All output is written to `output/`.

## Output files

| File | Description |
|------|-------------|
| `output/raw_rbc.txt` | Raw scraped headlines from rbc.ua |
| `output/raw_pravda.txt` | Raw scraped headlines from pravda.com.ua |
| `output/filtered_news.json` | Filtered token lists per source |
| `output/monitoring.csv` | Monitoring table — 21 slots × 5 terms (105 rows) |
| `output/wordcloud.png` | Word cloud of top terms over the full period |
| `output/line_chart_sum.png` | Sum-of-frequencies across 21 monitoring slots |
| `output/trend_forecast_sum.png` | LSM trend + one-week forecast for the sum series |
| `output/top3_trends.png` | Daily trend + forecast for each of the top-3 terms |

## Project structure

```
solution/
├── main.py            # Pipeline entry point
├── scraper.py         # Web scrapers (rbc.ua, pravda.com.ua)
├── text_filter.py     # Cleaning, tokenization, stopword removal
├── frequency.py       # Top-N word frequency analysis
├── monitoring.py      # 7-day x 3-slot simulation
├── trend_forecast.py  # LSM trend fitting and extrapolation
├── visualization.py   # Plots: word cloud, line chart, trend/forecast
├── ua_stopwords.txt   # Ukrainian/Russian stopword list (915 words)
├── requirements.txt
└── output/            # Generated artifacts (created on first run)
```
