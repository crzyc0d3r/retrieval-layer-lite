"""Query side of the retrieval layer: hybrid search with source attribution.

A query is normalized/expanded, scored two ways -- dense cosine similarity
against the hashed embeddings and lexical BM25 -- and the two rankings are
fused with Reciprocal Rank Fusion. Results always carry their source and
document id so callers can attribute answers.
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

from indexer import embed, load_store

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase, split, and light-stem (strip plural 's').

    The suffix stripping acts as a cheap query/document expansion so that
    'pipelines' matches 'pipeline' without a synonym service.
    """
    tokens = _TOKEN_RE.findall(text.lower())
    return [t[:-1] if len(t) > 3 and t.endswith("s") else t for t in tokens]


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = docs
        self.doc_len = [len(d) for d in docs]
        self.avg_len = (sum(self.doc_len) / len(docs)) if docs else 0.0
        self.tf = [Counter(d) for d in docs]
        df: Counter = Counter()
        for d in docs:
            df.update(set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def score(self, query_tokens: list[str]) -> np.ndarray:
        scores = np.zeros(len(self.docs))
        for i, tf in enumerate(self.tf):
            denom_norm = self.k1 * (1 - self.b + self.b * self.doc_len[i] / max(self.avg_len, 1e-9))
            s = 0.0
            for t in query_tokens:
                if t in tf:
                    f = tf[t]
                    s += self.idf.get(t, 0.0) * f * (self.k1 + 1) / (f + denom_norm)
            scores[i] = s
        return scores


def _rrf(ranks: np.ndarray, k: int = 60) -> np.ndarray:
    return 1.0 / (k + ranks + 1)


class SearchEngine:
    """Loads the synced store and answers hybrid queries."""

    def __init__(self):
        self.chunks, self.vectors = load_store()
        self.bm25 = BM25([tokenize(c["text"]) for c in self.chunks])

    def search(self, query: str, k: int = 5) -> list[dict]:
        if not self.chunks:
            return []

        dense = self.vectors @ embed([query])[0]          # cosine (l2-normed)
        lexical = self.bm25.score(tokenize(query))

        dense_ranks = np.argsort(np.argsort(-dense))
        lexical_ranks = np.argsort(np.argsort(-lexical))
        fused = _rrf(dense_ranks) + _rrf(lexical_ranks)

        order = np.argsort(-fused)[:k]
        results = []
        for i in order:
            c = self.chunks[int(i)]
            results.append({
                "chunk_id": c["id"],
                "source": c["source"],
                "document": c["title"],
                "version": c["version"],
                "text": c["text"],
                "score": round(float(fused[i]), 5),
                "dense_score": round(float(dense[i]), 4),
                "bm25_score": round(float(lexical[i]), 4),
            })
        return results
