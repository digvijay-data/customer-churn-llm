"""Okapi BM25 keyword search over the indexed chunks (no extra dependency).

Vector search is good at meaning ("How do I keep customers?" ~ "retention actions");
BM25 is good at exact terms ("Brier", "TotalCharges", "0.34"). The hybrid retriever
blends both scores.
"""

import math
from collections import Counter

from src.text import tokens


class BM25:
    def __init__(self, texts: list[str], titles: list[str] | None = None,
                 k1: float = 1.5, b: float = 0.75, title_boost: float = 1.0):
        self.k1, self.b, self.title_boost = k1, b, title_boost
        self.docs = [Counter(tokens(t)) for t in texts]
        # A word in the section title ("Tenure", "Deployment") is strong evidence of the topic
        self.titles = [set(tokens(t)) for t in (titles or [""] * len(texts))]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = sum(self.lengths) / max(len(self.docs), 1)
        df = Counter(term for d, t in zip(self.docs, self.titles, strict=True) for term in set(d) | t)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        q = set(tokens(query))
        out = []
        for doc, length, title in zip(self.docs, self.lengths, self.titles, strict=True):
            s = self.title_boost * sum(self.idf.get(t, 0.0) for t in q & title)
            norm = self.k1 * (1 - self.b + self.b * length / self.avg_len)
            for t in q:
                tf = doc.get(t)
                if tf:
                    s += self.idf[t] * tf * (self.k1 + 1) / (tf + norm)
            out.append(s)
        return out

    def top(self, query: str, k: int) -> list[tuple[int, float]]:
        """(chunk position, score) of the best k chunks that share at least one term."""
        ranked = sorted(enumerate(self.scores(query)), key=lambda x: x[1], reverse=True)
        return [(i, s) for i, s in ranked[:k] if s > 0]

