"""TopicClassifier: centroid-based cosine classifier with unknown threshold."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from preprocessing import preprocess
from vectorizers import (
    TfidfBundle,
    W2VBundle,
    build_tfidf,
    build_word2vec,
    cosine,
)


UNKNOWN = "unknown"


@dataclass
class Prediction:
    label: str
    scores: dict[str, float]
    best_score: float
    raw_best_label: str


@dataclass
class TopicClassifier:
    method: str
    lang: str
    threshold: float = 0.10
    pos_filter: bool = True

    topics: list[str] = field(default_factory=list)
    centroids: dict[str, np.ndarray] = field(default_factory=dict)
    tfidf: TfidfBundle | None = None
    w2v: W2VBundle | None = None

    def fit(self, corpus_by_topic: dict[str, list[list[str]]]) -> "TopicClassifier":
        self.topics = list(corpus_by_topic.keys())
        if self.method == "tfidf":
            self.tfidf = build_tfidf(corpus_by_topic)
            self._compute_centroids_from_matrix(self.tfidf.matrix, self.tfidf.labels)
        elif self.method == "w2v":
            self.w2v = build_word2vec(corpus_by_topic, min_count=2)
            self._compute_centroids_from_matrix(self.w2v.doc_vectors, self.w2v.labels)
        else:
            raise ValueError(f"Unknown method: {self.method}")
        return self

    def _compute_centroids_from_matrix(
        self, matrix: np.ndarray, labels: list[str]
    ) -> None:
        labels_arr = np.array(labels)
        for topic in self.topics:
            rows = matrix[labels_arr == topic]
            if len(rows) == 0:
                self.centroids[topic] = np.zeros(matrix.shape[1], dtype=np.float32)
                continue
            self.centroids[topic] = rows.mean(axis=0)

    def _vectorize(self, text: str) -> np.ndarray:
        tokens = preprocess(text, self.lang, pos_filter=self.pos_filter)
        if self.method == "tfidf":
            assert self.tfidf is not None
            return self.tfidf.transform(tokens)
        assert self.w2v is not None
        return self.w2v.transform(tokens)

    def predict(self, text: str) -> Prediction:
        vec = self._vectorize(text)
        scores = {topic: cosine(vec, c) for topic, c in self.centroids.items()}
        best_label = max(scores, key=scores.get)
        best_score = scores[best_label]
        label = best_label if best_score >= self.threshold else UNKNOWN
        return Prediction(
            label=label,
            scores=scores,
            best_score=best_score,
            raw_best_label=best_label,
        )
