"""Hybrid search: meaning-based (embeddings) plus keyword-based (BM25), mixed together."""
import math
import re
from collections import Counter

import numpy as np


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class BM25:
    """A small BM25 keyword scorer, so we don't need another dependency."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tokens = [tokenize(d) for d in docs]
        self.avg_len = sum(len(t) for t in self.tokens) / max(len(self.tokens), 1) or 1.0
        df = Counter(w for t in self.tokens for w in set(t))
        n = len(docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.tokens))
        for i, toks in enumerate(self.tokens):
            tf = Counter(toks)
            for w in tokenize(query):
                if w in tf:
                    f = tf[w]
                    norm = f + self.k1 * (1 - self.b + self.b * len(toks) / self.avg_len)
                    out[i] += self.idf[w] * f * (self.k1 + 1) / norm
        return out


class HybridRetriever:
    def __init__(self, chunks: list[str], embedder, vector_weight: float = 0.7):
        self.chunks = chunks
        self.embedder = embedder
        self.vector_weight = vector_weight
        self.vectors = embedder.embed(chunks)  # one row per chunk, already unit length
        self.bm25 = BM25(chunks)

    def search(self, query: str, k: int = 5) -> list[str]:
        """Merge the semantic ranking and the keyword ranking (reciprocal rank fusion)."""
        if not self.chunks:
            return []
        q = self.embedder.embed([query])[0]
        semantic = self.vectors @ q    # cosine similarity (we normalized the words)
        keyword = self.bm25.scores(query)
        fused = np.zeros(len(self.chunks))
        for weight, scores in ((self.vector_weight, semantic), (1 - self.vector_weight, keyword)):
            if scores.max() <= 0 and scores is keyword:
                continue  # no keyword matched at all, ignore the keyword side
            order = np.argsort(-scores)
            for rank, idx in enumerate(order):
                fused[idx] += weight / (60 + rank)
        best = np.argsort(-fused)[:k]
        return [self.chunks[i] for i in best]
