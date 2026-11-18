"""On-device memory store: SQLite rows + exact cosine search over float32 embeddings, BM25, and RRF.

A car holds hundreds to a few thousand memories, so exact search is both exact and fast (one matrix-vector
product); there is no ANN index and no server.
"""

from __future__ import annotations

import math
import re
import sqlite3
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

Encoder = Callable[[Sequence[str]], np.ndarray]  # texts -> (n, d) L2-normalised float32

_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
STOPWORDS = frozenset(
    "a an and the of to in on at for my i me we our you your what which when where who how did do does was "
    "is are be it that this with by from over back around".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.casefold()) if t not in STOPWORDS]


class BM25:
    """Okapi BM25 (k1=1.5, b=0.75) with the Lucene idf, log(1 + (N - df + 0.5) / (df + 0.5))."""

    def __init__(self, docs: Sequence[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(tokenize(d)) for d in docs]
        self.len = np.array([sum(c.values()) for c in self.tf], float)
        self.avg = float(self.len.mean()) if len(docs) else 0.0
        df = Counter(t for c in self.tf for t in c)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(len(self.tf))
        norm = self.k1 * (1 - self.b + self.b * self.len / self.avg)
        for t in set(tokenize(query)):
            if t not in self.idf:
                continue
            f = np.array([c.get(t, 0) for c in self.tf], float)
            s += self.idf[t] * f * (self.k1 + 1) / (f + norm)
        return s


def rrf(rankings: Sequence[Sequence[int]], k: int = 60) -> list[int]:
    """Reciprocal rank fusion of several rankings (lists of doc indices, best first)."""
    score: dict[int, float] = {}
    for r in rankings:
        for rank, d in enumerate(r):
            score[d] = score.get(d, 0.0) + 1.0 / (k + rank + 1)
    return sorted(score, key=lambda d: -score[d])


class MemoryStore:
    """SQLite-backed store for one car. Embeddings live in a BLOB column and in an in-memory matrix."""

    def __init__(self, path: str | Path = ":memory:", encoder: Encoder | None = None):
        self.db = sqlite3.connect(str(path))
        self.db.execute("CREATE TABLE IF NOT EXISTS memory (id TEXT PRIMARY KEY, category TEXT, key TEXT, "
                        "text TEXT NOT NULL, emb BLOB)")
        self.encoder = encoder

    # CRUD (these are what the memory_* tool calls execute)
    def write(self, mid: str, text: str, category: str = "", key: str = "") -> None:
        emb = self.encoder([text])[0].astype(np.float32).tobytes() if self.encoder else None
        self.db.execute("INSERT INTO memory VALUES (?, ?, ?, ?, ?)", (mid, category, key, text, emb))

    def update(self, mid: str, text: str) -> bool:
        emb = self.encoder([text])[0].astype(np.float32).tobytes() if self.encoder else None
        return self.db.execute("UPDATE memory SET text = ?, emb = ? WHERE id = ?", (text, emb, mid)).rowcount == 1

    def delete(self, mid: str) -> bool:
        return self.db.execute("DELETE FROM memory WHERE id = ?", (mid,)).rowcount == 1

    def all(self) -> list[tuple[str, str]]:
        return self.db.execute("SELECT id, text FROM memory ORDER BY rowid").fetchall()

    def bulk_load(self, ids: Sequence[str], texts: Sequence[str], embs: np.ndarray | None) -> None:
        rows = [(i, "", "", t, None if embs is None else embs[j].astype(np.float32).tobytes())
                for j, (i, t) in enumerate(zip(ids, texts, strict=True))]
        self.db.executemany("INSERT INTO memory VALUES (?, ?, ?, ?, ?)", rows)

    def _matrix(self) -> tuple[list[str], list[str], np.ndarray | None]:
        rows = self.db.execute("SELECT id, text, emb FROM memory ORDER BY rowid").fetchall()
        ids, texts = [r[0] for r in rows], [r[1] for r in rows]
        if rows and all(r[2] is not None for r in rows):
            return ids, texts, np.stack([np.frombuffer(r[2], np.float32) for r in rows])
        return ids, texts, None

    def search(self, query: str, k: int = 5, mode: str = "dense", query_vec: np.ndarray | None = None
               ) -> list[str]:
        ids, texts, mat = self._matrix()
        if not ids:
            return []
        rankings = []
        if mode in ("dense", "hybrid"):
            q = query_vec if query_vec is not None else self.encoder([query])[0]
            rankings.append(list(np.argsort(-(mat @ q), kind="stable")))
        if mode in ("bm25", "hybrid"):
            rankings.append(list(np.argsort(-BM25(texts).scores(query), kind="stable")))
        order = rankings[0] if len(rankings) == 1 else rrf(rankings)
        return [ids[i] for i in order[:k]]
