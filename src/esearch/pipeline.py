"""End-to-end pipeline: ingest -> index -> retrieve -> rerank -> cited answer."""
from __future__ import annotations

import json
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from .chunking import chunk_document
from .embeddings import Embedder, load_embedder
from .generate import generate_answer
from .llm import LLM
from .retrieval import (
    BM25Retriever,
    ChunkStore,
    CrossEncoderReranker,
    DenseRetriever,
    HybridRetriever,
    Reranker,
)
from .types import Answer, Document
from .vectorstore import NumpyStore, QdrantStore, VectorStore


@dataclass
class IndexConfig:
    chunking: str = "structure"
    chunk_size: int = 200
    embed_model: str = "BAAI/bge-small-en-v1.5"
    vector_store: str = "numpy"  # numpy | qdrant (embedded) | http://host:6333


def build_index(docs: Iterable[Document], out_dir: str | Path, cfg: IndexConfig,
                embedder: Embedder | None = None, dense: bool = True) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    chunks = [c for d in docs for c in chunk_document(d, cfg.chunking, cfg.chunk_size)]
    store = ChunkStore(chunks)
    store.save(out / "chunks.jsonl")
    t0 = time.time()
    BM25Retriever(store).save(out / "bm25")
    meta = {**cfg.__dict__, "n_chunks": len(chunks), "n_docs": len({c.doc_id for c in chunks}),
            "bm25_index_seconds": round(time.time() - t0, 1), "dense": dense}
    if dense:
        embedder = embedder or load_embedder(cfg.embed_model)
        vs = _vector_store(cfg, out, embedder.dim)
        t0 = time.time()
        for i in range(0, len(chunks), 4096):
            batch = chunks[i : i + 4096]
            vs.add([c.chunk_id for c in batch], embedder.embed_documents([c.text for c in batch]))
            done = min(i + 4096, len(chunks))
            print(f"embedded {done}/{len(chunks)} chunks ({done / (time.time() - t0):.0f}/s)", flush=True)
        vs.save()
        meta["embed_seconds"] = round(time.time() - t0, 1)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return out


def _vector_store(cfg: IndexConfig, out: Path, dim: int | None = None) -> VectorStore:
    if cfg.vector_store == "numpy":
        return NumpyStore(out / "vectors")
    location = cfg.vector_store if cfg.vector_store.startswith("http") else str(out / "qdrant")
    return QdrantStore(location, collection=out.name, dim=dim)


class RAGPipeline:
    def __init__(self, retriever: HybridRetriever, llm: LLM | None, reranker: Reranker | None = None,
                 candidates: int = 30, top_k: int = 8):
        self.retriever = retriever
        self.reranker = reranker or Reranker()
        self.llm = llm
        self.candidates, self.top_k = candidates, top_k

    @classmethod
    def from_index(cls, index_dir: str | Path, llm: LLM | None, mode: str = "hybrid",
                   rerank: str | None = "cross-encoder/ms-marco-MiniLM-L-6-v2",
                   embedder: Embedder | None = None, **kw) -> RAGPipeline:
        index_dir = Path(index_dir)
        meta = json.loads((index_dir / "meta.json").read_text())
        cfg = IndexConfig(**{k: meta[k] for k in IndexConfig.__dataclass_fields__})
        store = ChunkStore.load(index_dir / "chunks.jsonl")
        bm25 = BM25Retriever.load(store, index_dir / "bm25") if mode != "dense" else None
        dense = None
        if mode != "bm25":
            embedder = embedder or load_embedder(cfg.embed_model)
            dense = DenseRetriever(store, embedder, _vector_store(cfg, index_dir))
        reranker = CrossEncoderReranker(rerank) if rerank else None
        return cls(HybridRetriever(bm25, dense, mode), llm, reranker, **kw)

    def retrieve(self, question: str):
        timings = {}
        t0 = time.perf_counter()
        hits = self.retriever.search(question, self.candidates)
        timings["retrieve_ms"] = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        hits = self.reranker.rerank(question, hits, self.top_k)
        timings["rerank_ms"] = (time.perf_counter() - t0) * 1000
        return hits, timings

    def answer(self, question: str) -> Answer:
        t_start = time.perf_counter()
        hits, timings = self.retrieve(question)
        if self.llm is None:  # retrieval-only mode
            text, cited, valid, abstained = "", [], True, False
        else:
            t0 = time.perf_counter()
            text, cited, valid, abstained = generate_answer(self.llm, question, hits)
            timings["generate_ms"] = (time.perf_counter() - t0) * 1000
        timings["total_ms"] = (time.perf_counter() - t_start) * 1000
        return Answer(question, text, cited, hits, timings, valid, abstained)
