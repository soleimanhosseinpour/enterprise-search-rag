"""Embedding models.

`SentenceTransformerEmbedder` is the real one (default: BAAI/bge-small-en-v1.5,
384-d, fast on CPU). `HashingEmbedder` is a dependency-free stand-in used by the
unit tests so CI never downloads a model.
"""
from __future__ import annotations

import hashlib
import itertools
import re

import numpy as np

TOKEN = re.compile(r"[a-z0-9_]+")


class Embedder:
    dim: int

    def embed_documents(self, texts: list[str]) -> np.ndarray:  # (n, dim), L2-normalised
        raise NotImplementedError

    def embed_query(self, text: str) -> np.ndarray:  # (dim,)
        return self.embed_documents([text])[0]


class SentenceTransformerEmbedder(Embedder):
    # bge models expect this instruction on queries (not on passages)
    BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", device: str | None = None,
                 batch_size: int = 64, max_seq_length: int = 256):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)
        # chunks are ~200 words; 256 tokens covers most of them and halves CPU cost vs 512
        self.model.max_seq_length = max_seq_length
        self.dim = self.model.get_sentence_embedding_dimension()
        self.batch_size = batch_size

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                 show_progress_bar=False, convert_to_numpy=True
                                 ).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        prefix = self.BGE_QUERY_PREFIX if "bge" in self.model_name.lower() else ""
        return self.embed_documents([prefix + text])[0]


class HashingEmbedder(Embedder):
    """Feature-hashed bag of words + bigrams. Not semantic; only for tests."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        toks = TOKEN.findall(text.lower())
        for t in toks + [a + "_" + b for a, b in itertools.pairwise(toks)]:
            h = int(hashlib.md5(t.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)


def load_embedder(name: str) -> Embedder:
    if name == "hashing":
        return HashingEmbedder()
    return SentenceTransformerEmbedder(name)
