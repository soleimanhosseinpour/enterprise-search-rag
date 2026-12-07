from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Document:
    doc_id: str
    source: str  # slack, gmail, jira, confluence, ...
    title: str
    text: str
    path: str = ""


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    source: str
    title: str
    text: str
    position: int = 0


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    stage: str = ""  # "bm25", "dense", "hybrid", "rerank"


@dataclass
class Answer:
    question: str
    text: str
    cited_doc_ids: list[str]
    contexts: list[ScoredChunk]
    timings_ms: dict[str, float] = field(default_factory=dict)
    citation_valid: bool = True
    abstained: bool = False

    @property
    def retrieved_doc_ids(self) -> list[str]:
        seen: list[str] = []
        for sc in self.contexts:
            if sc.chunk.doc_id not in seen:
                seen.append(sc.chunk.doc_id)
        return seen
