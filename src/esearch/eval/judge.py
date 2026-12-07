"""LLM-as-a-judge for answer quality.

Factuality (groundedness): split the answer into claims and check each one
against the retrieved context. Score = supported claims / all claims. This
catches the model adding things that are not in the documents.

Correctness: check each benchmark `answer_fact` against the answer.
Score = facts covered / all facts.
"""
from __future__ import annotations

import json

from ..llm import LLM

FACTUALITY_PROMPT = """You are a strict fact checker.
Context (the only allowed evidence):
{context}

Answer to check:
{answer}

Split the answer into atomic factual claims. For each claim decide if the
context explicitly supports it. Return JSON:
{{"claims": [{{"claim": "...", "supported": true|false}}]}}"""

CORRECTNESS_PROMPT = """Question: {question}
System answer: {answer}

For each reference fact, decide whether the system answer states it (same
meaning, wording may differ). Return JSON:
{{"facts": [{{"fact": "...", "covered": true|false}}]}}

Reference facts:
{facts}"""


def factuality(llm: LLM, answer: str, context: str) -> dict:
    data = llm.complete_json(FACTUALITY_PROMPT.format(context=context, answer=answer))
    claims = data.get("claims", [])
    if not claims:
        return {"factuality": None, "n_claims": 0, "unsupported": []}
    sup = [c for c in claims if c.get("supported")]
    return {"factuality": len(sup) / len(claims), "n_claims": len(claims),
            "unsupported": [c.get("claim") for c in claims if not c.get("supported")]}


def correctness(llm: LLM, question: str, answer: str, facts: list[str]) -> dict:
    if not facts:
        return {"correctness": None}
    data = llm.complete_json(CORRECTNESS_PROMPT.format(
        question=question, answer=answer, facts=json.dumps(facts, indent=1)))
    judged = data.get("facts", [])
    if not judged:
        return {"correctness": None}
    return {"correctness": sum(bool(f.get("covered")) for f in judged) / len(judged)}
