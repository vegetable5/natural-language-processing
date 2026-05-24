# NLP Lab 3 — Topic Classifier

Classifies Ukrainian and English text into three topics:
**radio_electronics**, **programming**, **mechanical_engineering**, or **unknown**.

Two vectorization methods: TF-IDF (scikit-learn) and Word2Vec (gensim),
with a spaCy POS-filter (NOUN / ADJ / VERB / PROPN) before vectorization.

## Setup

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m spacy download uk_core_news_sm
```

## Usage

```bash
# Download corpus from Wikipedia (once, ~30 s)
python src/wiki_scraper.py

# Interactive classification + batch test
python src/main.py --lang uk --method tfidf
python src/main.py --batch --lang en --method w2v

# Full experiments A/B/C + 14 figures -> reports/figures/
python src/experiments.py
```

Flags: `--lang {uk|en}`, `--method {tfidf|w2v}`, `--no-pos` (disable POS-filter), `--batch` (no interactive prompt).

## Results

| Method   | Language | Accuracy |
|----------|----------|----------|
| TF-IDF   | uk       | 100 %    |
| TF-IDF   | en       | 100 %    |
| Word2Vec | uk       |  80 %    |
| Word2Vec | en       | 93.3 %   |

## Structure

```
src/              6 source modules
data/             Wikipedia corpus (48 articles, 3 topics x 2 languages)
tests/            labelled test phrases (JSON)
reports/figures/  14 experiment plots (PNG)
ua_stopwords.txt  Ukrainian stopword list (1309 words)
requirements.txt  dependencies
```
