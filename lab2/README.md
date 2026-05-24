# NLP Lab 2 — News Topic Drift Analysis

Scrapes two Ukrainian news sources (Pravda + Korrespondent) over a 14-day period and measures how the top keywords shift between week 1 and week 2. The full NLP pipeline (noise filtering → normalization → tokenization → stopword removal → lemmatization → stemming) is run in two parallel stacks — **NLTK + pymorphy3** and **spaCy uk_core_news_sm** — with a comparative analysis of speed and quality.

## Requirements

```bash
pip install -r requirements.txt
python -m spacy download uk_core_news_sm
```

## Run

```bash
python main.py                 # scrape + full pipeline
python main.py --skip-scrape   # reuse existing data/raw/
```

## Project layout

```
config.py          – dates, URLs, constants
main.py            – orchestrator (steps 1-5)
ua_stopwords.txt   – Ukrainian stopword list (915 unique entries)
scrapers/          – Pravda and Korrespondent archive scrapers
pipeline/          – common filters, NLTK pipeline, spaCy pipeline
analysis/          – frequency, drift (Jaccard), stack comparison
visualize/         – word clouds and bar charts
data/              – raw JSON, intermediate artifacts, reports
```

## Outputs (`data/reports/`)

| File | Description |
|---|---|
| `top10_{source}_{stack}_{week}.csv` | Top-10 lemmas per source / week / stack |
| `drift_{source}_{stack}.csv` | Jaccard score + emerged / faded / persistent topics |
| `drift_summary.txt` | Human-readable topic-drift summary |
| `compare_nlp.csv` + `compare_nlp_summary.txt` | NLTK vs spaCy speed and coverage comparison |
| `wordcloud_*.png`, `top10_*.png` | Visualizations (Cyrillic, new topics highlighted in red) |
