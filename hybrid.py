"""BM25 keyword search and reciprocal rank fusion with the dense (nomic) search.

No extra dependencies: BM25 is a few lines of numpy over the chunks already in
index/meta.json, so nothing needs re-ingesting.
"""
import re
from collections import Counter

import numpy as np

import rag

# Small stop list: drop words that match everything, keep numbers and codes
# ("area 7", "type 1", "123") because those are what dense search misses.
STOP = set("""a an and are as at be by can do does for from has have how i if in
is it its may must of on or that the their there these this to was what when
where which who will with you your""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+(?:[.'][a-z0-9]+)*", text.lower())
            if t not in STOP]


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.len = np.array([sum(d.values()) for d in self.docs], dtype=np.float32)
        self.avg = float(self.len.mean()) or 1.0
        df = Counter(term for d in self.docs for term in d)
        n = len(self.docs)
        self.idf = {t: float(np.log(1 + (n - f + 0.5) / (f + 0.5))) for t, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.docs), dtype=np.float32)
        norm = self.k1 * (1 - self.b + self.b * self.len / self.avg)
        for term in set(tokenize(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            tf = np.array([d.get(term, 0) for d in self.docs], dtype=np.float32)
            out += idf * tf * (self.k1 + 1) / (tf + norm)
        return out


_cache: dict = {}


def load() -> tuple[list[dict], np.ndarray, BM25]:
    """Load the index once per process and build BM25 alongside it."""
    key = (rag.INDEX / "meta.json").stat().st_mtime
    if _cache.get("key") != key:
        chunks, vectors = rag.load_index()
        # Search text plus section title, so heading words count as keywords.
        bm25 = BM25([f"{c.get('section', '')}\n{c['text']}" for c in chunks])
        _cache.update(key=key, data=(chunks, vectors, bm25))
    return _cache["data"]


def search(query: str, top_k: int = 5, mode: str = "hybrid",
           pool: int = 50, rrf_k: int = 60) -> list[dict]:
    """mode: 'hybrid' (RRF of dense + BM25), 'dense', or 'keyword'.

    Every passage carries 'score' = dense cosine similarity, so the refusal
    threshold in ask.py keeps its meaning, plus 'bm25' and 'rrf'.
    """
    chunks, vectors, bm25 = load()
    dense = vectors @ rag.embed([query], "search_query")[0]
    kw = bm25.scores(query)

    if mode == "dense":
        order = dense.argsort()[::-1]
        fused = np.zeros_like(dense)
    else:
        # Reciprocal rank fusion over each list's top `pool` hits.
        fused = np.zeros_like(dense)
        lists = [kw] if mode == "keyword" else [dense, kw]
        for s in lists:
            ranked = s.argsort()[::-1][:pool]
            if s is kw:
                ranked = ranked[kw[ranked] > 0]  # no keyword overlap, no vote
            fused[ranked] += 1.0 / (rrf_k + np.arange(1, len(ranked) + 1))
        order = fused.argsort()[::-1]

    return [{
        "doc": chunks[i].get("doc", "regulations"),
        "page": chunks[i]["page"],
        "section": chunks[i].get("section", ""),
        "text": chunks[i]["text"],
        "score": round(float(dense[i]), 4),
        "bm25": round(float(kw[i]), 3),
        "rrf": round(float(fused[i]), 5),
    } for i in order[:max(1, min(top_k, 20))]]
