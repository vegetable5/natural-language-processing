"""TF-IDF (sklearn) and Word2Vec (gensim) vectorizers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass
class TfidfBundle:
    vectorizer: TfidfVectorizer
    matrix: np.ndarray
    labels: list[str]

    def transform(self, tokens: list[str]) -> np.ndarray:
        return self.vectorizer.transform([" ".join(tokens)]).toarray()[0]


@dataclass
class W2VBundle:
    model: Word2Vec
    doc_vectors: np.ndarray
    labels: list[str]

    def transform(self, tokens: list[str]) -> np.ndarray:
        return doc_to_w2v_vector(tokens, self.model)


def build_tfidf(corpus_by_topic: dict[str, list[list[str]]]) -> TfidfBundle:
    docs_joined: list[str] = []
    labels: list[str] = []
    for topic, docs in corpus_by_topic.items():
        for tokens in docs:
            docs_joined.append(" ".join(tokens))
            labels.append(topic)
    docs_joined = [d if d.strip() else "_empty_" for d in docs_joined]
    vec = TfidfVectorizer(
        lowercase=False,
        token_pattern=r"(?u)\b\w+\b",
        min_df=2,
        max_df=0.95,
        ngram_range=(1, 2),
    )
    matrix = vec.fit_transform(docs_joined).toarray()
    return TfidfBundle(vectorizer=vec, matrix=matrix, labels=labels)


def build_word2vec(
    corpus_by_topic: dict[str, list[list[str]]],
    *,
    vector_size: int = 100,
    window: int = 5,
    min_count: int = 2,
    sg: int = 0,
    epochs: int = 30,
) -> W2VBundle:
    all_tokenized: list[list[str]] = []
    labels: list[str] = []
    for topic, docs in corpus_by_topic.items():
        for tokens in docs:
            if not tokens:
                continue
            all_tokenized.append(tokens)
            labels.append(topic)
    model = Word2Vec(
        sentences=all_tokenized,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        sg=sg,
        epochs=epochs,
        workers=2,
        seed=42,
    )
    doc_vectors = np.array(
        [doc_to_w2v_vector(tokens, model) for tokens in all_tokenized],
        dtype=np.float32,
    )
    return W2VBundle(model=model, doc_vectors=doc_vectors, labels=labels)


def doc_to_w2v_vector(tokens: list[str], model: Word2Vec) -> np.ndarray:
    dim = model.vector_size
    vecs = [model.wv[t] for t in tokens if t in model.wv]
    if not vecs:
        return np.zeros(dim, dtype=np.float32)
    return np.mean(vecs, axis=0).astype(np.float32)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


if __name__ == "__main__":
    demo = {
        "topic_a": [["cat", "dog", "pet"], ["dog", "cat", "animal"]],
        "topic_b": [["car", "engine", "wheel"], ["engine", "fuel", "wheel"]],
    }
    tf = build_tfidf(demo)
    print(f"TF-IDF matrix: {tf.matrix.shape}, vocab: {list(tf.vectorizer.get_feature_names_out())}")
    w2v = build_word2vec(demo, min_count=1, vector_size=50, epochs=20)
    print(f"W2V doc-vectors: {w2v.doc_vectors.shape}")
