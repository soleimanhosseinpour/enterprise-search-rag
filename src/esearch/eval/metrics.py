"""Retrieval and latency metrics.

Context Recall     – share of the gold documents that appear in the retrieved
                     context (doc-level; the benchmark labels documents).
Context Precision  – rank-aware precision (RAGAS definition): mean of
                     precision@i over the positions i that hold a relevant
                     chunk. High only if relevant chunks are both present and
                     near the top.
Hit@k / MRR        – did any gold doc appear, and how high.
P50/P95/P99        – latency percentiles; tails show the slow-user experience.
"""
from __future__ import annotations

import numpy as np


def context_recall(retrieved_doc_ids: list[str], gold: list[str]) -> float | None:
    if not gold:
        return None
    return len(set(retrieved_doc_ids) & set(gold)) / len(set(gold))


def context_precision(chunk_doc_ids: list[str], gold: list[str]) -> float | None:
    """chunk_doc_ids: doc id of each retrieved chunk, in rank order."""
    if not gold:
        return None
    gold_set = set(gold)
    rel = [d in gold_set for d in chunk_doc_ids]
    if not any(rel):
        return 0.0
    precisions = [sum(rel[: i + 1]) / (i + 1) for i, r in enumerate(rel) if r]
    return float(np.mean(precisions))


def hit_at_k(retrieved_doc_ids: list[str], gold: list[str]) -> float | None:
    if not gold:
        return None
    return float(bool(set(retrieved_doc_ids) & set(gold)))


def mrr(retrieved_doc_ids: list[str], gold: list[str]) -> float | None:
    if not gold:
        return None
    for i, d in enumerate(retrieved_doc_ids, start=1):
        if d in set(gold):
            return 1.0 / i
    return 0.0


def percentiles(values_ms: list[float]) -> dict[str, float]:
    if not values_ms:
        return {}
    a = np.asarray(values_ms)
    return {"p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)),
            "p99_ms": float(np.percentile(a, 99)), "mean_ms": float(a.mean())}


def mean(values) -> float | None:
    vals = [v for v in values if v is not None]
    return float(np.mean(vals)) if vals else None
