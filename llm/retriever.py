"""Small BM25 retriever over the knowledge chunks (no embeddings, no network, deterministic)."""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import List, Sequence, Tuple

from .knowledge import Chunk

_TOK = re.compile(r"[a-z0-9_]+")


def tokens(s: str) -> List[str]:
    return _TOK.findall(s.lower())


class BM25:
    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75):
        if not chunks:
            raise ValueError("no chunks to index")
        self.chunks, self.k1, self.b = list(chunks), k1, b
        self.docs = [Counter(tokens(c.title + " " + c.text)) for c in self.chunks]
        self.len = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.len) / len(self.len)
        df = Counter(t for d in self.docs for t in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def score(self, query: str) -> List[float]:
        q = tokens(query)
        out = []
        for d, L in zip(self.docs, self.len):
            s = 0.0
            for t in q:
                f = d.get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * L / self.avg))
            out.append(s)
        return out

    def top(self, query: str, k: int = 3) -> List[Tuple[Chunk, float]]:
        sc = self.score(query)
        order = sorted(range(len(sc)), key=lambda i: (-sc[i], i))
        return [(self.chunks[i], sc[i]) for i in order[:k] if sc[i] > 0]
