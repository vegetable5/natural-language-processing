"""CLI: interactive classification + batch test against tests/samples_*.json."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
if hasattr(sys.stdin, "reconfigure"):
    sys.stdin.reconfigure(encoding="utf-8")

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from classifier import TopicClassifier, UNKNOWN
from preprocessing import load_corpus, preprocess_corpus


PROJECT_ROOT = SRC_DIR.parent
TESTS_DIR = PROJECT_ROOT / "tests"


def build_classifier(lang: str, method: str, pos_filter: bool = True) -> TopicClassifier:
    print(f"[init] loading corpus: lang={lang}")
    corpus = load_corpus(lang)
    print(f"[init] preprocessing (pos_filter={pos_filter})")
    tokens_by_topic = preprocess_corpus(corpus, lang, pos_filter=pos_filter)
    print(f"[init] training {method.upper()}")
    threshold = 0.10 if method == "tfidf" else 0.55
    clf = TopicClassifier(method=method, lang=lang, threshold=threshold,
                          pos_filter=pos_filter).fit(tokens_by_topic)
    print("[init] ready.")
    return clf


def interactive(clf: TopicClassifier) -> None:
    print("\n=== Interactive ===")
    print("Type a phrase, Enter to classify; empty line to exit.")
    while True:
        try:
            text = input("\n> ").strip()
        except EOFError:
            break
        if not text:
            break
        p = clf.predict(text)
        scores = ", ".join(f"{k}={v:.3f}" for k, v in p.scores.items())
        marker = " (UNKNOWN)" if p.label == UNKNOWN else ""
        print(f"   predicted:  {p.label}{marker}")
        print(f"   best_score: {p.best_score:.3f}")
        print(f"   scores:     {scores}")


def batch_test(clf: TopicClassifier, lang: str) -> tuple[int, int]:
    samples_path = TESTS_DIR / f"samples_{lang}.json"
    samples = json.loads(samples_path.read_text(encoding="utf-8"))
    correct = 0
    print(f"\n=== Batch test ({len(samples)} samples from {samples_path.name}) ===")
    for i, sample in enumerate(samples, 1):
        text = sample["text"]
        expected = sample["expected"]
        p = clf.predict(text)
        ok = (p.label == expected)
        correct += int(ok)
        mark = "OK " if ok else "BAD"
        print(f"{i:>2}. [{mark}] expected={expected:<25} got={p.label:<25} "
              f"(best={p.best_score:.3f}, raw={p.raw_best_label})")
        if not ok:
            scores_repr = ", ".join(f"{k}={v:.3f}" for k, v in p.scores.items())
            print(f"      text:   {text}")
            print(f"      scores: {scores_repr}")
    acc = correct / len(samples)
    print(f"\nAccuracy: {correct}/{len(samples)} = {acc:.1%}")
    return correct, len(samples)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["uk", "en"], default="uk")
    ap.add_argument("--method", choices=["tfidf", "w2v"], default="tfidf")
    ap.add_argument("--no-pos", action="store_true", help="disable POS-filter")
    ap.add_argument("--batch", action="store_true", help="run batch test only")
    args = ap.parse_args()

    clf = build_classifier(args.lang, args.method, pos_filter=not args.no_pos)
    if args.batch:
        batch_test(clf, args.lang)
    else:
        batch_test(clf, args.lang)
        interactive(clf)


if __name__ == "__main__":
    main()
