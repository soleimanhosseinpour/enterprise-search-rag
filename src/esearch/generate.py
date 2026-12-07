"""Answer generation with enforced citations.

The model sees numbered context blocks and must return JSON where every
sentence carries at least one [n] marker pointing at a block. We then
*validate* the output in code:

1. every sentence has a citation,
2. every cited number exists in the context.

If validation fails we retry once with the error message. If it still fails,
uncited sentences are dropped and the answer is flagged `citation_valid=False`,
so an unsupported claim never reaches the user without being marked.
"""
from __future__ import annotations

import re

from .llm import LLM
from .types import ScoredChunk

SYSTEM = (
    "You answer employee questions using ONLY the company documents provided. "
    "Every sentence in your answer must end with one or more citations like [1] or [2][3] "
    "that point to the context blocks that support it. Never use outside knowledge. "
    "If the documents do not contain the answer, set answerable to false. "
    "If documents conflict, say so and cite both sides, preferring the most recent."
)

PROMPT = """Context blocks:
{context}

Question: {question}

Return JSON: {{"answerable": true|false, "answer": "sentences, each ending with [n] citations"}}"""

CITE = re.compile(r"\[(\d+)\]")
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
ABSTAIN_TEXT = "I couldn't find this in the company documents."


def format_context(hits: list[ScoredChunk], max_words: int = 220) -> str:
    blocks = []
    for i, h in enumerate(hits, start=1):
        words = h.chunk.text.split()
        body = " ".join(words[:max_words]) + (" ..." if len(words) > max_words else "")
        blocks.append(f"[{i}] (doc {h.chunk.doc_id}, {h.chunk.source})\n{body}")
    return "\n\n".join(blocks)


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in SENT_SPLIT.split(text.strip()) if s.strip()]


def validate_citations(answer: str, n_blocks: int) -> list[str]:
    errors = []
    for s in split_sentences(answer):
        nums = [int(n) for n in CITE.findall(s)]
        if not nums:
            errors.append(f"Sentence has no citation: {s[:80]!r}")
        for n in nums:
            if not 1 <= n <= n_blocks:
                errors.append(f"Citation [{n}] does not exist (only 1..{n_blocks}).")
    return errors


def generate_answer(llm: LLM, question: str, hits: list[ScoredChunk], max_retries: int = 1):
    """Returns (answer_text, cited_doc_ids, citation_valid, abstained)."""
    if not hits:
        return ABSTAIN_TEXT, [], True, True
    prompt = PROMPT.format(context=format_context(hits), question=question)
    data: dict = {}
    errors: list[str] = []
    for _ in range(max_retries + 1):
        try:
            data = llm.complete_json(prompt, system=SYSTEM)
        except ValueError:
            data, errors = {}, ["Output was not valid JSON."]
        else:
            if not data.get("answerable", True):
                return ABSTAIN_TEXT, [], True, True
            errors = validate_citations(str(data.get("answer", "")), len(hits))
            if not errors:
                break
        prompt += "\n\nYour previous answer was rejected:\n- " + "\n- ".join(errors) + "\nFix it."

    answer = str(data.get("answer", ""))
    valid = not errors
    if not valid:  # keep only sentences with valid citations
        kept = [s for s in split_sentences(answer)
                if CITE.findall(s) and all(1 <= int(n) <= len(hits) for n in CITE.findall(s))]
        answer = " ".join(kept) or ABSTAIN_TEXT
    cited: list[str] = []
    for n in CITE.findall(answer):
        i = int(n)
        if 1 <= i <= len(hits) and hits[i - 1].chunk.doc_id not in cited:
            cited.append(hits[i - 1].chunk.doc_id)
    # rewrite [n] markers to stable document ids for the end user
    answer = CITE.sub(lambda m: f"[{hits[int(m.group(1)) - 1].chunk.doc_id}]"
                      if 1 <= int(m.group(1)) <= len(hits) else "", answer)
    return answer, cited, valid, answer == ABSTAIN_TEXT
