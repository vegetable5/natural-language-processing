"""Experiments + plots for report sections 3.1, 3.2, 3.3.

A: cosine variants (doc<->doc, halves, phrase<->full, doc<->centroid).
B: POS-tag distribution per topic + accuracy with/without POS-filter.
C: accuracy matrix for tfidf/w2v x pos/no-pos + Word2Vec PCA-2D scatter.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import spacy
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from classifier import TopicClassifier, UNKNOWN
from preprocessing import clean_text, load_corpus, preprocess_corpus
from vectorizers import cosine


PROJECT_ROOT = SRC_DIR.parent
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TESTS_DIR = PROJECT_ROOT / "tests"


def experiment_a(lang: str) -> None:
    print(f"\n=== Exp. A (cosine variants) — lang={lang} ===")
    corpus = load_corpus(lang)
    tokens_by_topic = preprocess_corpus(corpus, lang)
    clf = TopicClassifier(method="tfidf", lang=lang, threshold=0.0).fit(tokens_by_topic)
    tfidf = clf.tfidf
    assert tfidf is not None

    topics = list(corpus.keys())
    ref_tokens = {t: tokens_by_topic[t][0] for t in topics}

    def vec(tokens):
        return tfidf.transform(tokens)

    pairs = []
    for t in topics:
        v = vec(ref_tokens[t])
        pairs.append((f"{t}: self<->self", cosine(v, v)))
    for t in topics:
        toks = ref_tokens[t]
        mid = len(toks) // 2
        pairs.append((f"{t}: half1<->half2", cosine(vec(toks[:mid]), vec(toks[mid:]))))
    for t in topics:
        toks = ref_tokens[t]
        pairs.append((f"{t}: phrase(20)<->full", cosine(vec(toks[:20]), vec(toks))))
    for t_src in topics:
        v_src = vec(ref_tokens[t_src])
        for t_tgt in topics:
            pairs.append((f"{t_src[:8]}_doc <-> {t_tgt[:8]}_centroid",
                          cosine(v_src, clf.centroids[t_tgt])))

    print(f"{'pair':<55} {'cosine':>8}")
    for name, val in pairs:
        print(f"{name:<55} {val:8.3f}")

    H = np.zeros((len(topics), len(topics)))
    for i, t_src in enumerate(topics):
        v = vec(ref_tokens[t_src])
        for j, t_tgt in enumerate(topics):
            H[i, j] = cosine(v, clf.centroids[t_tgt])

    docs_labels = [f"doc[{t[:6]}]" for t in topics]
    cent_labels = [f"cent[{t[:6]}]" for t in topics]
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(H, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(topics)), cent_labels, rotation=20)
    ax.set_yticks(range(len(topics)), docs_labels)
    for i in range(len(topics)):
        for j in range(len(topics)):
            ax.text(j, i, f"{H[i,j]:.2f}", ha="center", va="center",
                    color="white" if H[i, j] < H.max() * 0.6 else "black")
    fig.colorbar(im, ax=ax, label="cosine similarity")
    ax.set_title(f"Exp. A: cosine(doc, centroid), TF-IDF, {lang.upper()}")
    fig.tight_layout()
    out = FIG_DIR / f"A_cosine_heatmap_{lang}.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"  [ok]     saved {out.name}")


def experiment_b(lang: str) -> None:
    print(f"\n=== Exp. B (POS analysis) — lang={lang} ===")
    corpus = load_corpus(lang)
    nlp = spacy.load({"en": "en_core_web_sm", "uk": "uk_core_news_sm"}[lang],
                     disable=["ner", "parser"])

    pos_counts: dict[str, Counter] = {}
    for topic, docs in corpus.items():
        c: Counter = Counter()
        for _, text in docs:
            doc = nlp(clean_text(text))
            for tok in doc:
                if not tok.is_space:
                    c[tok.pos_] += 1
        pos_counts[topic] = c

    all_tags = sorted({tag for c in pos_counts.values() for tag in c.keys()},
                      key=lambda t: -sum(pos_counts[topic][t] for topic in pos_counts))
    top_tags = all_tags[:12]

    print(f"{'tag':<8} | " + " | ".join(f"{t[:14]:>14}" for t in pos_counts))
    for tag in top_tags:
        row = " | ".join(f"{pos_counts[t][tag]:>14}" for t in pos_counts)
        print(f"{tag:<8} | {row}")

    topics = list(pos_counts.keys())
    x = np.arange(len(top_tags))
    width = 0.8 / len(topics)
    fig, ax = plt.subplots(figsize=(11, 5))
    for i, t in enumerate(topics):
        total = sum(pos_counts[t].values()) or 1
        heights = [pos_counts[t][tag] / total for tag in top_tags]
        ax.bar(x + i * width, heights, width, label=t)
    ax.set_xticks(x + width * (len(topics) - 1) / 2, top_tags, rotation=30)
    ax.set_ylabel("share of all topic tokens")
    ax.set_title(f"Exp. B: POS-tag distribution per topic, {lang.upper()}")
    ax.legend()
    fig.tight_layout()
    out = FIG_DIR / f"B_pos_distribution_{lang}.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"  [ok]     saved {out.name}")

    samples = json.loads((TESTS_DIR / f"samples_{lang}.json").read_text(encoding="utf-8"))
    for pos_filter in (True, False):
        tokens_by_topic = preprocess_corpus(corpus, lang, pos_filter=pos_filter)
        clf = TopicClassifier(method="tfidf", lang=lang, threshold=0.10,
                              pos_filter=pos_filter).fit(tokens_by_topic)
        correct = sum(clf.predict(s["text"]).label == s["expected"] for s in samples)
        print(f"  TF-IDF, pos_filter={pos_filter}: "
              f"acc = {correct}/{len(samples)} = {correct/len(samples):.1%}")


def experiment_c(lang: str) -> None:
    print(f"\n=== Exp. C (full comparison) — lang={lang} ===")
    corpus = load_corpus(lang)
    samples = json.loads((TESTS_DIR / f"samples_{lang}.json").read_text(encoding="utf-8"))
    topic_order = sorted(corpus.keys()) + [UNKNOWN]

    for method in ("tfidf", "w2v"):
        for pos_filter in (True, False):
            tokens_by_topic = preprocess_corpus(corpus, lang, pos_filter=pos_filter)
            threshold = 0.10 if method == "tfidf" else 0.55
            clf = TopicClassifier(method=method, lang=lang, threshold=threshold,
                                  pos_filter=pos_filter).fit(tokens_by_topic)
            preds, exps = [], []
            for s in samples:
                preds.append(clf.predict(s["text"]).label)
                exps.append(s["expected"])
            correct = sum(p == e for p, e in zip(preds, exps))
            acc = correct / len(samples)
            print(f"  {method.upper():<6} pos_filter={pos_filter!s:<5} "
                  f"acc = {correct}/{len(samples)} = {acc:.1%}")

            cm = confusion_matrix(exps, preds, labels=topic_order)
            fig, ax = plt.subplots(figsize=(6, 5))
            im = ax.imshow(cm, cmap="Blues")
            ax.set_xticks(range(len(topic_order)),
                          [t[:10] for t in topic_order], rotation=20)
            ax.set_yticks(range(len(topic_order)), [t[:10] for t in topic_order])
            for i in range(len(topic_order)):
                for j in range(len(topic_order)):
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                            color="white" if cm[i, j] > cm.max() * 0.6 else "black")
            ax.set_xlabel("predicted")
            ax.set_ylabel("expected")
            pos_tag = "pos" if pos_filter else "all"
            ax.set_title(f"Confusion: {method.upper()} / {pos_tag} / {lang.upper()} "
                         f"(acc={acc:.1%})")
            fig.colorbar(im, ax=ax)
            fig.tight_layout()
            out = FIG_DIR / f"C_confusion_{method}_{pos_tag}_{lang}.png"
            fig.savefig(out, dpi=120)
            plt.close(fig)
            print(f"  [ok]     saved {out.name}")

    tokens_by_topic = preprocess_corpus(corpus, lang, pos_filter=True)
    clf_w2v = TopicClassifier(method="w2v", lang=lang).fit(tokens_by_topic)
    assert clf_w2v.w2v is not None
    doc_vectors = clf_w2v.w2v.doc_vectors
    labels = clf_w2v.w2v.labels
    pca = PCA(n_components=2)
    reduced = pca.fit_transform(doc_vectors)
    fig, ax = plt.subplots(figsize=(8, 6))
    for topic in sorted(set(labels)):
        mask = np.array([l == topic for l in labels])
        ax.scatter(reduced[mask, 0], reduced[mask, 1], label=topic, s=80, alpha=0.8)
    for topic, cent in clf_w2v.centroids.items():
        c2 = pca.transform(cent.reshape(1, -1))[0]
        ax.scatter(c2[0], c2[1], marker="X", s=240, edgecolor="black", linewidth=1.5,
                   label=f"centroid({topic})")
    ax.legend(loc="best", fontsize=8)
    ax.set_title(f"Exp. C: PCA-2D of Word2Vec doc-vectors, {lang.upper()}")
    fig.tight_layout()
    out = FIG_DIR / f"C_w2v_pca_{lang}.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"  [ok]     saved {out.name}")


def main() -> None:
    for lang in ("uk", "en"):
        experiment_a(lang)
        experiment_b(lang)
        experiment_c(lang)
    print(f"\n[done] all figures in: {FIG_DIR}")


if __name__ == "__main__":
    main()
