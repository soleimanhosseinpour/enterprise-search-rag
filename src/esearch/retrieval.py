"""Keyword (BM25), semantic (dense) and hybrid retrieval, plus reranking."""
from __future__ import annotations

import json
from pathlib import Path

from .embeddings import Embedder
from .types import Chunk, ScoredChunk
from .vectorstore import VectorStore


class ChunkStore:
    """chunk_id -> Chunk, persisted as JSONL."""

    def __init__(self, chunks: list[Chunk] | None = None):
        self.chunks: list[Chunk] = chunks or []
        self.by_id = {c.chunk_id: c for c in self.chunks}

    def save(self, path: Path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(c.__dict__) + "\n" for c in self.chunks)

    @classmethod
    def load(cls, path: Path) -> ChunkStore:
        with open(path, encoding="utf-8") as f:
            return cls([Chunk(**json.loads(line)) for line in f])


class BM25Retriever:
    """Keyword search with the `bm25s` library (sparse-matrix BM25, very fast)."""

    def __init__(self, store: ChunkStore, index=None):
        import bm25s

        self.store = store
        self._bm25s = bm25s
        if index is None:
            index = bm25s.BM25()
            index.index(bm25s.tokenize([c.text for c in store.chunks], stopwords="en",
                                       show_progress=False), show_progress=False)
        self.index = index

    def save(self, path: Path) -> None:
        self.index.save(str(path))

    @classmethod
    def load(cls, store: ChunkStore, path: Path) -> BM25Retriever:
        import bm25s

        return cls(store, bm25s.BM25.load(str(path)))

    def search(self, query: str, k: int) -> list[ScoredChunk]:
        k = min(k, len(self.store.chunks))
        tokens = self._bm25s.tokenize([query], stopwords="en", show_progress=False)
        if not tokens.vocab:
            return []
        idx, scores = self.index.retrieve(tokens, k=k, show_progress=False)
        return [ScoredChunk(self.store.chunks[int(i)], float(s), "bm25")
                for i, s in zip(idx[0], scores[0]) if s > 0]


class DenseRetriever:
    def __init__(self, store: ChunkStore, embedder: Embedder, vectors: VectorStore):
        self.store, self.embedder, self.vectors = store, embedder, vectors

    def search(self, query: str, k: int) -> list[ScoredChunk]:
        hits = self.vectors.search(self.embedder.embed_query(query), k)
        return [ScoredChunk(self.store.by_id[cid], s, "dense") for cid, s in hits
                if cid in self.store.by_id]


def reciprocal_rank_fusion(result_lists: list[list[ScoredChunk]], k: int = 60,
                           weights: list[float] | None = None) -> list[ScoredChunk]:
    """RRF: score(d) = sum_i w_i / (k + rank_i(d)). Robust to different score scales."""
    weights = weights or [1.0] * len(result_lists)
    fused: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    for w, results in zip(weights, result_lists):
        for rank, sc in enumerate(results, start=1):
            fused[sc.chunk.chunk_id] = fused.get(sc.chunk.chunk_id, 0.0) + w / (k + rank)
            chunks[sc.chunk.chunk_id] = sc.chunk
    ordered = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
    return [ScoredChunk(chunks[cid], s, "hybrid") for cid, s in ordered]


class HybridRetriever:
    def __init__(self, bm25: BM25Retriever | None, dense: DenseRetriever | None,
                 mode: str = "hybrid", candidates: int = 50):
        self.bm25, self.dense, self.mode, self.candidates = bm25, dense, mode, candidates

    def search(self, query: str, k: int) -> list[ScoredChunk]:
        if self.mode == "bm25":
            return self.bm25.search(query, k)
        if self.mode == "dense":
            return self.dense.search(query, k)
        lists = [self.bm25.search(query, self.candidates), self.dense.search(query, self.candidates)]
        return reciprocal_rank_fusion(lists)[:k]


class Reranker:
    def rerank(self, query: str, hits: list[ScoredChunk], k: int) -> list[ScoredChunk]:
        return hits[:k]


class CrossEncoderReranker(Reranker):
    """Cross-encoder reads (query, chunk) together, so it judges relevance far
    better than bi-encoder similarity; too slow for the whole corpus, so it
    only reorders the top candidates."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
                 device: str | None = None):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, device=device, max_length=512)

    def rerank(self, query: str, hits: list[ScoredChunk], k: int) -> list[ScoredChunk]:
        if not hits:
            return []
        scores = self.model.predict([(query, h.chunk.text) for h in hits], batch_size=32)
        ranked = sorted(zip(hits, scores), key=lambda x: float(x[1]), reverse=True)
        return [ScoredChunk(h.chunk, float(s), "rerank") for h, s in ranked[:k]]
