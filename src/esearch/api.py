"""FastAPI service.  Run:  uvicorn esearch.api:app --port 8000

Env vars: INDEX_DIR (required), RETRIEVAL_MODE (hybrid|bm25|dense),
RERANKER (model name or "none"), GEMINI_API_KEY, GEMINI_MODEL.
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from .llm import GeminiLLM
from .pipeline import RAGPipeline

STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    rerank = os.environ.get("RERANKER", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    STATE["pipeline"] = RAGPipeline.from_index(
        os.environ["INDEX_DIR"],
        llm=GeminiLLM() if os.environ.get("GEMINI_API_KEY") else None,
        mode=os.environ.get("RETRIEVAL_MODE", "hybrid"),
        rerank=None if rerank == "none" else rerank,
    )
    yield


app = FastAPI(title="Enterprise Search", version="0.1.0", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str


class Source(BaseModel):
    doc_id: str
    source: str
    title: str
    snippet: str


class AskResponse(BaseModel):
    answer: str
    citations: list[str]
    citation_valid: bool
    abstained: bool
    sources: list[Source]
    timings_ms: dict[str, float]


@app.get("/health")
def health():
    return {"ok": "pipeline" in STATE}


@app.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest):
    if not req.question.strip():
        raise HTTPException(400, "empty question")
    ans = await run_in_threadpool(STATE["pipeline"].answer, req.question)
    return AskResponse(
        answer=ans.text, citations=ans.cited_doc_ids, citation_valid=ans.citation_valid,
        abstained=ans.abstained, timings_ms=ans.timings_ms,
        sources=[Source(doc_id=h.chunk.doc_id, source=h.chunk.source, title=h.chunk.title,
                        snippet=h.chunk.text[:300]) for h in ans.contexts],
    )
