"""Vector stores.

* NumpyStore  – exact cosine search over a memory-mapped matrix. Zero setup,
                fast enough for a few hundred thousand chunks.
* QdrantStore – Qdrant vector database (embedded on-disk mode or a server URL,
                e.g. the one started by docker-compose). Use for deployment.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class VectorStore:
    def add(self, ids: list[str], vectors: np.ndarray) -> None:
        raise NotImplementedError

    def search(self, query: np.ndarray, k: int) -> list[tuple[str, float]]:
        raise NotImplementedError

    def save(self) -> None:
        pass


class NumpyStore(VectorStore):
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.ids: list[str] = []
        self.matrix: np.ndarray | None = None
        if self.path and (self.path / "vectors.npy").exists():
            self.matrix = np.load(self.path / "vectors.npy", mmap_mode="r")
            self.ids = json.loads((self.path / "ids.json").read_text())

    def add(self, ids: list[str], vectors: np.ndarray) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        self.matrix = vectors if self.matrix is None else np.vstack([self.matrix, vectors])
        self.ids.extend(ids)

    def search(self, query: np.ndarray, k: int) -> list[tuple[str, float]]:
        if self.matrix is None or not len(self.ids):
            return []
        scores = self.matrix @ query.astype(np.float32)
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(self.ids[i], float(scores[i])) for i in top]

    def save(self) -> None:
        if self.path is None or self.matrix is None:
            return
        self.path.mkdir(parents=True, exist_ok=True)
        np.save(self.path / "vectors.npy", np.asarray(self.matrix))
        (self.path / "ids.json").write_text(json.dumps(self.ids))


class QdrantStore(VectorStore):
    def __init__(self, location: str, collection: str = "chunks", dim: int | None = None):
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, VectorParams

        self.client = (QdrantClient(url=location) if location.startswith("http")
                       else QdrantClient(path=location))
        self.collection = collection
        if dim and not self.client.collection_exists(collection):
            self.client.create_collection(collection, vectors_config=VectorParams(
                size=dim, distance=Distance.COSINE))

    def add(self, ids: list[str], vectors: np.ndarray) -> None:
        import uuid

        from qdrant_client.models import PointStruct

        points = [PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, cid)), vector=v.tolist(),
                              payload={"chunk_id": cid}) for cid, v in zip(ids, vectors)]
        for i in range(0, len(points), 512):
            self.client.upsert(self.collection, points=points[i : i + 512])

    def search(self, query: np.ndarray, k: int) -> list[tuple[str, float]]:
        res = self.client.query_points(self.collection, query=query.tolist(), limit=k)
        return [(p.payload["chunk_id"], float(p.score)) for p in res.points]
