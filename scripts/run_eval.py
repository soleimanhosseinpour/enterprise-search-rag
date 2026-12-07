"""Evaluate one configuration on EnterpriseRAG-Bench questions.

  python scripts/run_eval.py --bench-root ../EnterpriseRAG-Bench --index indexes/structure-50k \
      --mode hybrid --rerank cross-encoder/ms-marco-MiniLM-L-6-v2 --generate --judge --limit 100

Writes results/<name>.json (per-question rows + summary) and prints a summary.
Retrieval metrics need no API key; --generate/--judge use Gemini.
"""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from esearch.eval import judge
from esearch.eval.metrics import context_precision, context_recall, hit_at_k, mean, mrr, percentiles
from esearch.generate import format_context
from esearch.llm import GeminiLLM
from esearch.loader import BenchmarkData
from esearch.pipeline import RAGPipeline

p = argparse.ArgumentParser()
p.add_argument("--bench-root", required=True)
p.add_argument("--index", required=True)
p.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="hybrid")
p.add_argument("--rerank", default="none", help="cross-encoder model name or 'none'")
p.add_argument("--candidates", type=int, default=30)
p.add_argument("--top-k", type=int, default=8)
p.add_argument("--limit", type=int, default=0)
p.add_argument("--types", default="", help="comma-separated question_type filter")
p.add_argument("--generate", action="store_true")
p.add_argument("--judge", action="store_true")
p.add_argument("--name", default="")
a = p.parse_args()

data = BenchmarkData(a.bench_root)
qs = data.questions()
if a.types:
    qs = [q for q in qs if q["question_type"] in a.types.split(",")]
if a.limit:
    qs = qs[: a.limit]

llm = GeminiLLM() if (a.generate or a.judge) else None
pipe = RAGPipeline.from_index(a.index, llm=llm if a.generate else None, mode=a.mode,
                              rerank=None if a.rerank == "none" else a.rerank,
                              candidates=a.candidates, top_k=a.top_k)
rows = []
for i, q in enumerate(qs, 1):
    ans = pipe.answer(q["question"])
    gold = q.get("expected_doc_ids", [])
    row = {
        "question_id": q["question_id"], "type": q["question_type"],
        "recall": context_recall(ans.retrieved_doc_ids, gold),
        "precision": context_precision([h.chunk.doc_id for h in ans.contexts], gold),
        "hit": hit_at_k(ans.retrieved_doc_ids, gold), "mrr": mrr(ans.retrieved_doc_ids, gold),
        "answer": ans.text, "cited": ans.cited_doc_ids, "citation_valid": ans.citation_valid,
        "abstained": ans.abstained, "retrieved": ans.retrieved_doc_ids, **ans.timings_ms,
    }
    if a.judge and a.generate and not ans.abstained:
        row.update(judge.factuality(llm, ans.text, format_context(ans.contexts)))
        row.update(judge.correctness(llm, q["question"], ans.text, q.get("answer_facts", [])))
    if q["question_type"] == "info_not_found":
        row["correct_abstention"] = ans.abstained if a.generate else None
    rows.append(row)
    if i % 25 == 0:
        print(f"{i}/{len(qs)}  recall={mean(r['recall'] for r in rows):.3f}")
    if a.generate:
        time.sleep(0.2)  # be gentle with API rate limits

by_type = defaultdict(list)
for r in rows:
    by_type[r["type"]].append(r)
summary = {
    "config": vars(a), "n": len(rows),
    "context_recall": mean(r["recall"] for r in rows),
    "context_precision": mean(r["precision"] for r in rows),
    "hit_rate": mean(r["hit"] for r in rows), "mrr": mean(r["mrr"] for r in rows),
    "factuality": mean(r.get("factuality") for r in rows),
    "correctness": mean(r.get("correctness") for r in rows),
    "citation_valid_rate": mean(float(r["citation_valid"]) for r in rows) if a.generate else None,
    "abstention_accuracy": mean(r.get("correct_abstention") for r in rows),
    "latency_total": percentiles([r["total_ms"] for r in rows]),
    "latency_retrieve": percentiles([r["retrieve_ms"] for r in rows]),
    "recall_by_type": {t: mean(r["recall"] for r in rs) for t, rs in sorted(by_type.items())},
}
name = a.name or f"{Path(a.index).name}-{a.mode}-{'rerank' if a.rerank != 'none' else 'norerank'}"
Path("results").mkdir(exist_ok=True)
Path(f"results/{name}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
print(json.dumps(summary, indent=2))
